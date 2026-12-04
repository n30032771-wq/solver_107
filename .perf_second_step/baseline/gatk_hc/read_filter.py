"""
HC-exact MAPQ + MRPAS read filtering via GATK DumpHaplotypeCallerReads.

Uses the same Java path as HaplotypeCaller 4.5.0.0:

  IUPAC pre-transform
    → makeStandardHCReadFilters (--minimum-mapping-quality)
    → PositionalDownsampler(max-reads-per-alignment-start)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Union

import pysam

from .paths import default_java_options, gatk_dump_wrapper

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def filter_reads_by_mapq_and_mrpas(
    bam_path: PathLike,
    bam_bai_path: Optional[PathLike],
    min_mapping_quality: int,
    max_reads_per_alignment_start: int,
    *,
    intervals: Optional[Sequence[str]] = None,
    java_options: Optional[str] = None,
    output_bam: Optional[PathLike] = None,
    materialize_reads: bool = True,
) -> List[pysam.AlignedSegment]:
    """
    Return reads that survive GATK HC MAPQ filters + PositionalDownsampler (MRPAS).

    Parameters
    ----------
    bam_path :
        Input BAM/CRAM (coordinate-sorted, indexed).
    bam_bai_path :
        Optional explicit index path (validated if provided; GATK uses sidecar).
    min_mapping_quality :
        Passed as ``--minimum-mapping-quality`` (overrides HC MappingQualityReadFilter).
    max_reads_per_alignment_start :
        Passed as ``--max-reads-per-alignment-start`` (0 disables downsampling).
    intervals :
        Optional ``-L`` intervals (e.g. ``chr12:1-1000``).
    output_bam :
        If set, copy the filtered BAM (+ index) here so later steps can reuse it
        without rewriting from in-memory reads.
    materialize_reads :
        If False, skip loading reads into memory (requires ``output_bam``). Useful
        so activity profiling can run without holding ~2M reads in RAM.
    """
    bam = Path(bam_path)
    if not bam.is_file():
        raise FileNotFoundError(f"BAM not found: {bam}")
    if bam_bai_path is not None:
        bai = Path(bam_bai_path)
        if not bai.is_file():
            raise FileNotFoundError(f"BAM index not found: {bai}")
    if not materialize_reads and output_bam is None:
        raise ValueError("materialize_reads=False requires output_bam")

    with tempfile.TemporaryDirectory(prefix="gatk_hc_mapq_mrpas_") as tmp:
        out_bam = Path(tmp) / "filtered.bam"
        cmd = [
            str(gatk_dump_wrapper()),
            "--java-options",
            java_options or default_java_options(),
            "DumpHaplotypeCallerReads",
            "--mode",
            "FILTER",
            "-I",
            str(bam),
            "-O",
            str(out_bam),
            "--minimum-mapping-quality",
            str(int(min_mapping_quality)),
            "--max-reads-per-alignment-start",
            str(int(max_reads_per_alignment_start)),
        ]
        if intervals:
            for iv in intervals:
                cmd.extend(["-L", iv])

        logger.info("Running: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "DumpHaplotypeCallerReads FILTER failed "
                f"(exit {proc.returncode}).\n"
                f"Command: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )
        if not out_bam.is_file():
            raise RuntimeError(f"Expected filtered BAM missing: {out_bam}")

        if output_bam is not None:
            dest = Path(output_bam)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_bam, dest)
            src_bai = Path(str(out_bam) + ".bai")
            if not src_bai.is_file():
                src_bai = out_bam.with_suffix(out_bam.suffix + ".bai")
            if src_bai.is_file():
                shutil.copy2(src_bai, Path(str(dest) + ".bai"))
            else:
                pysam.index(str(dest))

        if not materialize_reads:
            return []

        with pysam.AlignmentFile(str(out_bam), "rb") as af:
            # Materialize copies that outlive the temp AlignmentFile/header.
            return _detached_reads(af)


def clip_reads_by_soft_clipped_bases(
    reads: Sequence[pysam.AlignedSegment],
    dont_use_soft_clipped_bases: bool,
    *,
    java_options: Optional[str] = None,
) -> List[pysam.AlignedSegment]:
    """
    Exact GATK ``ReadClipper.hardClipSoftClippedBases()`` when
    ``dont_use_soft_clipped_bases`` is True; otherwise returns ``reads`` unchanged.

    Implemented via ``DumpHaplotypeCallerReads --mode CLIP`` with default HC
    read filters disabled so the input list is not re-filtered.
    Fully clipped / empty reads are dropped (same as HC finalizeRegion).
    """
    if not dont_use_soft_clipped_bases:
        return list(reads)
    if not reads:
        return []

    with tempfile.TemporaryDirectory(prefix="gatk_hc_clip_") as tmp:
        tmp_path = Path(tmp)
        in_bam = tmp_path / "in.bam"
        out_bam = tmp_path / "clipped.bam"
        _write_reads_bam(reads, in_bam)

        cmd = [
            str(gatk_dump_wrapper()),
            "--java-options",
            java_options or default_java_options(),
            "DumpHaplotypeCallerReads",
            "--mode",
            "CLIP",
            "-I",
            str(in_bam),
            "-O",
            str(out_bam),
            "--dont-use-soft-clipped-bases",
            "true",
            "--disable-tool-default-read-filters",
            "true",
        ]
        logger.info("Running: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "DumpHaplotypeCallerReads CLIP failed "
                f"(exit {proc.returncode}).\n"
                f"Command: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\n"
                f"STDERR:\n{proc.stderr}"
            )
        if not out_bam.is_file():
            raise RuntimeError(f"Expected clipped BAM missing: {out_bam}")

        with pysam.AlignmentFile(str(out_bam), "rb") as af:
            clipped = _detached_reads(af)

    # Drop empty/unmapped fully-clipped reads (unusable downstream).
    out: List[pysam.AlignedSegment] = []
    for r in clipped:
        if r.is_unmapped or r.query_sequence is None or len(r.query_sequence) == 0:
            continue
        if r.cigartuples is None or r.query_length == 0:
            continue
        out.append(r)
    return out


def _write_reads_bam(reads: Sequence[pysam.AlignedSegment], out_bam: Path) -> None:
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")
    with pysam.AlignmentFile(str(out_bam), "wb", header=header) as out:
        for r in reads:
            out.write(r)
    pysam.index(str(out_bam))


def _detached_reads(af: pysam.AlignmentFile) -> List[pysam.AlignedSegment]:
    """Copy reads so they remain usable after the BAM handle closes."""
    header = af.header
    out: List[pysam.AlignedSegment] = []
    for r in af.fetch(until_eof=True):
        # to_dict/from_dict keeps fields; reattach header for downstream use
        nr = pysam.AlignedSegment.from_dict(r.to_dict(), header)
        out.append(nr)
    return out
