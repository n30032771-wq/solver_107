"""
HC-exact MAPQ + MRPAS read filtering via GATK DumpHaplotypeCallerReads.

Uses the same Java path as HaplotypeCaller 4.5.0.0:

  IUPAC pre-transform
    → makeStandardHCReadFilters (--minimum-mapping-quality)
    → PositionalDownsampler(max-reads-per-alignment-start)
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Union

import pysam

from .gc_pause import gc_paused
from .paths import default_java_options, gatk_dump_wrapper, gatk_subprocess_env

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
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=gatk_subprocess_env()
        )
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
            # Same filesystem in practice, so this is a rename, not a 200 MB copy.
            shutil.move(str(out_bam), str(dest))
            src_bai = Path(str(out_bam) + ".bai")
            if src_bai.is_file():
                shutil.move(str(src_bai), str(dest) + ".bai")
            else:
                pysam.index("-@", str(_bgzf_threads()), str(dest))
            out_bam = dest

        if not materialize_reads:
            return []

        with pysam.AlignmentFile(str(out_bam), "rb", threads=_bgzf_threads()) as af:
            # Materialize copies that outlive the temp AlignmentFile/header.
            return _detached_reads(af)


class ClipBamJob:
    """
    A running ``DumpHaplotypeCallerReads --mode CLIP`` process.

    Started with :func:`start_clip_bam`. It is a plain child process, with no
    Python thread behind it, so the caller is free to do other work (including
    forking a worker pool) until it asks for the result with :meth:`wait`.
    """

    def __init__(self, cmd: List[str], out_bam: Path, log_prefix: Path) -> None:
        self.cmd = cmd
        self.out_bam = out_bam
        self._logs = (
            Path(str(log_prefix) + ".stdout"),
            Path(str(log_prefix) + ".stderr"),
        )
        self._done = False
        # Log to files, not pipes: nothing reads a pipe while the caller is
        # busy elsewhere, and a full pipe would stall the JVM.
        with open(self._logs[0], "wb") as out, open(self._logs[1], "wb") as err:
            self._proc = subprocess.Popen(
                cmd, stdout=out, stderr=err, env=gatk_subprocess_env()
            )

    def wait(self) -> Path:
        """Block until GATK exits; return the clipped BAM or raise like ``subprocess.run`` did."""
        returncode = self._proc.wait()
        if self._done:
            return self.out_bam
        stdout, stderr = (
            log.read_text(errors="replace") if log.is_file() else "" for log in self._logs
        )
        for log in self._logs:
            log.unlink(missing_ok=True)
        if returncode != 0:
            raise RuntimeError(
                "DumpHaplotypeCallerReads CLIP failed "
                f"(exit {returncode}).\n"
                f"Command: {' '.join(self.cmd)}\n"
                f"STDOUT:\n{stdout}\n"
                f"STDERR:\n{stderr}"
            )
        if not self.out_bam.is_file():
            raise RuntimeError(f"Expected clipped BAM missing: {self.out_bam}")
        self._done = True
        return self.out_bam

    def cancel(self) -> None:
        """Stop GATK if it is still running (used when the pipeline aborts)."""
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
        for log in self._logs:
            log.unlink(missing_ok=True)


def start_clip_bam(
    input_bam: PathLike,
    output_bam: PathLike,
    *,
    java_options: Optional[str] = None,
) -> ClipBamJob:
    """
    Start GATK ``ReadClipper.hardClipSoftClippedBases()`` over ``input_bam``.

    Returns at once; ``output_bam`` (+ index) is complete after
    ``ClipBamJob.wait()``. Default HC read filters are disabled so the input is
    not re-filtered. Needs nothing but the input BAM, so it can run while
    Python is busy with the same reads.
    """
    in_bam = Path(input_bam)
    if not in_bam.is_file():
        raise FileNotFoundError(f"BAM not found: {in_bam}")
    out_bam = Path(output_bam)
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    _remove_bam(out_bam)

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
    return ClipBamJob(cmd, out_bam, out_bam.with_name(out_bam.name + ".clip"))


def load_clipped_reads(clip: Union[ClipBamJob, PathLike]) -> List[pysam.AlignedSegment]:
    """
    Reads of a clipped BAM (waiting for its ``ClipBamJob`` first if given one).

    Fully clipped / empty reads are dropped (same as HC finalizeRegion). The BAM
    is left in place only when it holds exactly the returned reads; if any read
    was dropped it is removed, so ``Path(bam).is_file()`` tells the caller
    whether GATK can be pointed at it instead of at a rewrite of the list.
    """
    out_bam = clip.wait() if isinstance(clip, ClipBamJob) else Path(clip)
    with pysam.AlignmentFile(str(out_bam), "rb", threads=_bgzf_threads()) as af:
        clipped = _detached_reads(af)

    # Drop empty/unmapped fully-clipped reads (unusable downstream).
    # A read has no sequence exactly when its stored length is 0, so asking for
    # the length drops the same reads as building 2M sequence strings did.
    out: List[pysam.AlignedSegment] = []
    for r in clipped:
        if r.is_unmapped or r.query_length == 0 or r.cigartuples is None:
            continue
        out.append(r)

    if len(out) != len(clipped):
        # The BAM holds reads the caller does not have.
        _remove_bam(out_bam)
    elif not _bam_index_path(out_bam).is_file():
        pysam.index("-@", str(_bgzf_threads()), str(out_bam))
    return out


def clip_reads_by_soft_clipped_bases(
    reads: Sequence[pysam.AlignedSegment],
    dont_use_soft_clipped_bases: bool,
    *,
    java_options: Optional[str] = None,
    input_bam: Optional[PathLike] = None,
    output_bam: Optional[PathLike] = None,
) -> List[pysam.AlignedSegment]:
    """
    Exact GATK ``ReadClipper.hardClipSoftClippedBases()`` when
    ``dont_use_soft_clipped_bases`` is True; otherwise returns ``reads`` unchanged.

    Implemented via ``DumpHaplotypeCallerReads --mode CLIP`` with default HC
    read filters disabled so the input list is not re-filtered.
    Fully clipped / empty reads are dropped (same as HC finalizeRegion).

    ``input_bam``: indexed BAM that already holds exactly ``reads``, in order
    (e.g. the filtered BAM they were loaded from). GATK then reads it directly
    instead of ``reads`` being written back out to a new BAM first. Ignored,
    with a rewrite, if its record count does not match ``len(reads)``.

    ``output_bam``: keep the clipped BAM (+ ``.bai``) here so the next stage
    can hand it to GATK as is. The file is left in place only when it holds
    exactly the returned reads; if any read was dropped it is removed, so
    ``Path(output_bam).is_file()`` tells the caller whether it can be reused.

    This is ``start_clip_bam`` + ``load_clipped_reads`` run back to back; call
    those two directly to do other work while GATK runs.
    """
    if not dont_use_soft_clipped_bases:
        return list(reads)
    if not reads:
        return []

    with tempfile.TemporaryDirectory(prefix="gatk_hc_clip_") as tmp:
        tmp_path = Path(tmp)
        out_bam = Path(output_bam) if output_bam is not None else tmp_path / "clipped.bam"
        in_bam = _reusable_input_bam(input_bam, len(reads))
        if in_bam is None:
            in_bam = tmp_path / "in.bam"
            _write_reads_bam(reads, in_bam)
        return load_clipped_reads(
            start_clip_bam(in_bam, out_bam, java_options=java_options)
        )


def _bgzf_threads() -> int:
    """htslib (de)compression threads: these only change speed, not content."""
    return max(1, min(8, os.cpu_count() or 1))


def _bam_index_path(bam: Path) -> Path:
    """Existing ``x.bam.bai`` / ``x.bai`` sidecar, else the default ``x.bam.bai``."""
    for side in (Path(str(bam) + ".bai"), bam.with_suffix(".bai")):
        if side.is_file():
            return side
    return Path(str(bam) + ".bai")


def _remove_bam(bam: Path) -> None:
    for path in (bam, Path(str(bam) + ".bai"), bam.with_suffix(".bai")):
        path.unlink(missing_ok=True)


def _reusable_input_bam(input_bam: Optional[PathLike], n_reads: int) -> Optional[Path]:
    """``input_bam`` if it is indexed and holds exactly ``n_reads`` records."""
    if input_bam is None:
        return None
    bam = Path(input_bam)
    if not bam.is_file() or not _bam_index_path(bam).is_file():
        return None
    try:
        with pysam.AlignmentFile(str(bam), "rb") as af:
            n_in_bam = int(af.mapped) + int(af.unmapped) + int(af.nocoordinate)
    except (OSError, ValueError):
        return None
    if n_in_bam != int(n_reads):
        logger.warning(
            "input_bam %s holds %d reads but %d were passed; rewriting",
            bam,
            n_in_bam,
            n_reads,
        )
        return None
    return bam


def _write_reads_bam(reads: Sequence[pysam.AlignedSegment], out_bam: Path) -> None:
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")
    threads = _bgzf_threads()
    with pysam.AlignmentFile(str(out_bam), "wb", header=header, threads=threads) as out:
        for r in reads:
            out.write(r)
    pysam.index("-@", str(threads), str(out_bam))


def _detached_reads(af: pysam.AlignmentFile) -> List[pysam.AlignedSegment]:
    """Reads that remain usable after the BAM handle closes."""
    # Each record the iterator hands out is already its own copy (pysam
    # ``bam_dup1``s it) and keeps the header alive itself, so nothing here
    # depends on ``af`` staying open. The old ``from_dict(to_dict())`` detour
    # re-parsed every read from SAM text to arrive at the same fields.
    with gc_paused():
        return list(af.fetch(until_eof=True))
