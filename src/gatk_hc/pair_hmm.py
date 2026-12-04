"""
HC-exact PairHMM read×haplotype log10 likelihoods via DumpPairHMMLikelihoods.

Matches GATK 4.5.0.0 ``HaplotypeCallerEngine.callRegion`` through PairHMM:
inject untrimmed haplotypes → finalizeRegion → AssemblyRegionTrimmer.trim →
trimTo → filterNonPassingReads → computeReadLikelihoods(filterPoorly=true).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pysam

from .assembly_regions import AssemblyRegionResult
from .haplotypes import AssembledHaplotype, HaplotypeAssemblyResult
from .paths import default_java_options, gatk_dump_wrapper, gatk_subprocess_env
from .tempfiles import mkdtemp

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# AssemblyBasedCallerUtils.REFERENCE_PADDING_FOR_ASSEMBLY
_REFERENCE_PADDING_FOR_ASSEMBLY = 500


@dataclass
class TrimmedHaplotype:
    """Post-trim haplotype from DumpPairHMMLikelihoods ``--haplotypes-output``."""

    bases: str
    cigar: str
    score: float
    is_ref: bool
    ref_contig: str
    ref_start: int  # 1-based inclusive genome loc after trim
    ref_end: int
    align_start_hapwrt_ref: int


def from_AssembledHaplotype_to_TrimmedHaplotype(
    haplotypes: Sequence[AssembledHaplotype],
    region: AssemblyRegionResult,
    *,
    contig_length: int,
    reference_padding: int = _REFERENCE_PADDING_FOR_ASSEMBLY,
) -> List[TrimmedHaplotype]:
    """
    Attach HC EventMap reference frame to assembled haplotypes.

    Matches ``DumpReadThreadingGraphEdges --events-output`` / untrimmed
    ``AssemblyResultSet`` haplotypes: ``ref_loc`` is
    ``getPaddedReferenceLoc`` (padded span ± ``REFERENCE_PADDING_FOR_ASSEMBLY``)
    and ``align_start_hapwrt_ref`` is
    ``padded_span.start - padded_reference_loc.start``.

    This does **not** run ``AssemblyRegionTrimmer`` (that needs events first).
    Bases/CIGAR are left as assembled; only the genome/ref frame is filled so
    ``_events_from_trimmed_haplotypes`` can build EventMaps.
    """
    pad = max(0, int(reference_padding))
    contig_len = max(1, int(contig_length))
    pad_start = max(1, int(region.padded_start) - pad)
    pad_end = min(contig_len, int(region.padded_end) + pad)
    if pad_end < pad_start:
        pad_end = pad_start
    align_start = int(region.padded_start) - pad_start
    if align_start < 0:
        raise ValueError(
            f"Bad align_start={align_start} for {region.padded_interval()} "
            f"vs padded ref {region.chrom}:{pad_start}-{pad_end}"
        )

    out: List[TrimmedHaplotype] = []
    for h in haplotypes:
        out.append(
            TrimmedHaplotype(
                bases=h.bases,
                cigar=h.cigar,
                score=float(h.score),
                is_ref=bool(h.is_ref),
                ref_contig=str(region.chrom),
                ref_start=pad_start,
                ref_end=pad_end,
                align_start_hapwrt_ref=align_start,
            )
        )
    return out


@dataclass
class PairHMMRegionResult:
    """PairHMM matrix for one assembly region (after trim + poorly-modeled filtering)."""

    region_index: int
    read_names: List[str]
    n_haplotypes: int
    # dense log10 likelihoods: shape (n_reads_kept, n_haplotypes); empty if none
    log10_lik: List[List[float]] = field(default_factory=list)
    n_rows_tsv: int = 0
    # Post-trim haplotypes aligned to log10_lik columns (hap_index order).
    haplotypes: List[TrimmedHaplotype] = field(default_factory=list)
    # 1-based inclusive alignment span per read row (aligned with log10_lik / read_names).
    read_starts: List[int] = field(default_factory=list)
    read_ends: List[int] = field(default_factory=list)


@dataclass
class PairHMMResult:
    """Per-region PairHMM scores aligned with ``haplotype_assembly`` region indices."""

    regions: List[PairHMMRegionResult]
    likelihoods_tsv: Optional[Path] = None
    haplotypes_tsv: Optional[Path] = None
    input_bam: Optional[Path] = None
    reference_path: Optional[Path] = None
    work_dir: Optional[Path] = None

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def n_nonempty(self) -> int:
        return sum(1 for r in self.regions if r.log10_lik)

    @property
    def n_likelihood_rows(self) -> int:
        return sum(r.n_rows_tsv for r in self.regions)


def calculate_pair_hmm_RH_per_region(
    haplotype_assembly: HaplotypeAssemblyResult,
    reads: Sequence[pysam.AlignedSegment],
    reference_path: PathLike,
    region: dict,
    min_mapping_quality_score: int,
    pair_hmm_gap_continuation_penalty: int,
    pcr_indel_model: str,
    *,
    phred_scaled_global_read_mismapping_rate: int = 45,
    base_quality_score_threshold: int = 18,
    mapping_quality_threshold_for_genotyping: int = 20,
    region_chunk_size: int = 2000,
    num_workers: Optional[int] = None,
    java_options: Optional[str] = None,
) -> PairHMMResult:
    """
    Compute HC PairHMM read×haplotype log10 likelihoods per assembly region.

    Uses ``haplotype_assembly.haplotypes_tsv`` / ``events_tsv``. Post-assembly
    path mirrors HC callRegion (trim + filterNonPassingReads + PairHMM).

    ``min_mapping_quality_score`` is the upstream HC ``--minimum-mapping-quality``
    (already applied to ``reads``). PairHMM uses HC
    ``--mapping-quality-threshold-for-genotyping`` (default 20).

    ``bam_path``: optional indexed BAM. When set, skips rewriting kept reads to a
    temp BAM (major win vs stock HC's single BAM open). If the BAM still has soft
    clips, pass ``dont_use_soft_clipped_bases=True`` so Java matches HC clipping.
    """
    del min_mapping_quality_score  # upstream filter only; genotyping threshold is separate

    n = len(haplotype_assembly.haplotypes_per_region)

    active_regions = haplotype_assembly.active_regions
    if not active_regions:
        # Reconstruct from events if older assembly results lack the field.
        active_regions = _regions_from_events(haplotype_assembly.events_tsv)
    if active_regions and len(active_regions) != n:
        raise ValueError(
            "active_regions length mismatch with haplotype_assembly "
            f"({len(active_regions)} vs {n})"
        )

    ref = Path(reference_path)
    if not ref.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref}")

    work_dir = mkdtemp(prefix="gatk_hc_pairhmm_")

    chrom = str(region["chr"])
    full_interval = f"{chrom}:{int(region['start'])}-{int(region['end'])}"
    jopts = java_options or default_java_options("2g")
    if "-XX:ActiveProcessorCount" not in jopts:
        jopts = f"{jopts} -XX:ActiveProcessorCount=1"
    workers = _resolve_workers(num_workers, jopts)

    kept_global: List[int] = []
    for i in range(n):
        if not haplotype_assembly.haplotypes_per_region[i]:
            continue
        if not haplotype_assembly.read_ids_per_region[i]:
            continue
        kept_global.append(i)

    empty_results: List[PairHMMRegionResult] = [
        PairHMMRegionResult(region_index=i, read_names=[], n_haplotypes=0)
        for i in range(n)
    ]
    if not kept_global:
        return PairHMMResult(regions=empty_results, work_dir=work_dir)

    
    # Shared BAM of all reads that participate in any kept region (written once).
    kept_read_ids = sorted(
        {
            int(j)
            for gi in kept_global
            for j in haplotype_assembly.read_ids_per_region[gi]
        }
    )
    in_bam = work_dir / "reads.bam"
    _write_reads_bam([reads[i] for i in kept_read_ids], in_bam)
    # Written reads are expected already hard-clipped in Python.
    soft_clip_flag = "false"

    chunks = _plan_region_chunks(len(kept_global), max(1, int(region_chunk_size)), workers)
    # _plan returns index ranges into 0..len(kept); map to global region ids.
    chunks = [[kept_global[i] for i in chunk] for chunk in chunks]

    merged_lik = work_dir / "likelihoods_all.tsv"
    merged_haps = work_dir / "trimmed_haplotypes_all.tsv"
    lik_body: List[str] = []
    hap_body: List[str] = []
    parsed: Dict[int, PairHMMRegionResult] = {}

    def _run(
        global_ids: List[int],
    ) -> Tuple[Optional[str], Dict[int, PairHMMRegionResult], List[str], List[str]]:
        if not global_ids:
            return None, {}, [], []
        subset_regions = [active_regions[i] for i in global_ids]
        tag = f"{global_ids[0]}_{len(global_ids)}"
        regions_path = work_dir / f"regions_{tag}.tsv"
        haps_path = work_dir / f"haps_{tag}.tsv"
        events_path = work_dir / f"events_{tag}.tsv"
        out_tsv = work_dir / f"lik_{tag}.tsv"
        trim_haps_tsv = work_dir / f"trim_haps_{tag}.tsv"

        _write_regions_file(subset_regions, regions_path)
        _rewrite_tsv_for_kept_regions(
            haplotype_assembly.haplotypes_tsv, haps_path, global_ids, n_cols=8
        )
        _rewrite_tsv_for_kept_regions(
            haplotype_assembly.events_tsv, events_path, global_ids, n_cols=10
        )
        # Critical: restrict -L to this chunk's padded span (avoid full-BAM rescans).
        chunk_l = _chunk_interval(subset_regions, full_interval)

        cmd = [
            str(gatk_dump_wrapper()),
            "--java-options",
            jopts,
            "DumpPairHMMLikelihoods",
            "-R",
            str(ref),
            "-I",
            str(in_bam),
            "-L",
            chunk_l,
            "-O",
            str(out_tsv),
            "--haplotypes-output",
            str(trim_haps_tsv),
            "--regions-file",
            str(regions_path),
            "--haplotypes-file",
            str(haps_path),
            "--events-file",
            str(events_path),
            "--pair-hmm-gap-continuation-penalty",
            str(int(pair_hmm_gap_continuation_penalty)),
            "--pcr-indel-model",
            str(pcr_indel_model),
            "--phred-scaled-global-read-mismapping-rate",
            str(int(phred_scaled_global_read_mismapping_rate)),
            "--base-quality-score-threshold",
            str(int(base_quality_score_threshold)),
            "--dont-use-soft-clipped-bases",
            soft_clip_flag,
            "--mapping-quality-threshold-for-genotyping",
            str(int(mapping_quality_threshold_for_genotyping)),
            "--disable-tool-default-read-filters",
            "true",
            "--max-reads-per-alignment-start",
            "0",
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=gatk_subprocess_env()
        )
        if proc.returncode != 0 or not out_tsv.is_file():
            err = (proc.stderr or proc.stdout or "DumpPairHMMLikelihoods failed").strip()
            return err[:400], {}, [], []

        by_local = _parse_likelihood_tsv(out_tsv)
        trim_by_local = _parse_trimmed_haplotypes_tsv(trim_haps_tsv) if trim_haps_tsv.is_file() else {}
        remapped: Dict[int, PairHMMRegionResult] = {}
        body: List[str] = []
        with out_tsv.open("r", encoding="utf-8") as fh:
            header = fh.readline()
            del header
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                cols = line.split("\t")
                if len(cols) < 7:
                    continue
                local = int(cols[0])
                if local < 0 or local >= len(global_ids):
                    continue
                cols[0] = str(global_ids[local])
                body.append("\t".join(cols) + "\n")

        hap_lines: List[str] = []
        if trim_haps_tsv.is_file():
            with trim_haps_tsv.open("r", encoding="utf-8") as fh:
                _hdr = fh.readline()
                del _hdr
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    cols = line.split("\t")
                    if len(cols) < 6:
                        continue
                    local = int(cols[0])
                    if local < 0 or local >= len(global_ids):
                        continue
                    cols[0] = str(global_ids[local])
                    hap_lines.append("\t".join(cols) + "\n")

        for local_idx, global_idx in enumerate(global_ids):
            local_res = by_local.get(local_idx)
            trim_haps = trim_by_local.get(local_idx, [])
            if local_res is None:
                remapped[global_idx] = PairHMMRegionResult(
                    region_index=global_idx,
                    read_names=[],
                    n_haplotypes=len(trim_haps)
                    or len(haplotype_assembly.haplotypes_per_region[global_idx]),
                    haplotypes=trim_haps,
                )
            else:
                remapped[global_idx] = PairHMMRegionResult(
                    region_index=global_idx,
                    read_names=local_res.read_names,
                    n_haplotypes=local_res.n_haplotypes,
                    log10_lik=local_res.log10_lik,
                    n_rows_tsv=local_res.n_rows_tsv,
                    haplotypes=trim_haps,
                    read_starts=list(local_res.read_starts),
                    read_ends=list(local_res.read_ends),
                )
        return None, remapped, body, hap_lines

    chunk_results: Dict[
        int, Tuple[List[int], Dict[int, PairHMMRegionResult], List[str], List[str]]
    ] = {}
    failed: List[Tuple[List[int], str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run, chunk): chunk for chunk in chunks}
        for fut in as_completed(futs):
            chunk = futs[fut]
            err, by_g, body, hbody = fut.result()
            if err is None:
                chunk_results[chunk[0]] = (chunk, by_g, body, hbody)
            else:
                failed.append((chunk, err))

    # Bisect failed chunks instead of launching one JVM per region (was ~1000s+).
    for chunk, err in failed:
        _bisect_retry(chunk, _run, chunk_results)

    for start in sorted(chunk_results):
        _chunk_ids, by_g, body, hbody = chunk_results[start]
        parsed.update(by_g)
        lik_body.extend(body)
        hap_body.extend(hbody)

    with merged_lik.open("w", encoding="utf-8") as fh:
        fh.write("region_index\tsample\tread_name\tread_start\tread_end\thap_index\tlog10_lik\n")
        fh.writelines(lik_body)
    with merged_haps.open("w", encoding="utf-8") as fh:
        fh.write(
            "region_index\thap_index\thaplotype_bases\tcigar\tscore\tis_ref"
            "\tref_loc_contig\tref_loc_start\tref_loc_end\talign_start_hapwrt_ref\n"
        )
        fh.writelines(hap_body)

    out_regions: List[PairHMMRegionResult] = []
    for i in range(n):
        if i in parsed:
            out_regions.append(parsed[i])
        else:
            out_regions.append(
                PairHMMRegionResult(
                    region_index=i,
                    read_names=[],
                    n_haplotypes=len(haplotype_assembly.haplotypes_per_region[i]),
                )
            )

    return PairHMMResult(
        regions=out_regions,
        likelihoods_tsv=merged_lik,
        haplotypes_tsv=merged_haps,
        input_bam=in_bam,
        reference_path=ref,
        work_dir=work_dir,
    )


def _chunk_interval(regions: Sequence[AssemblyRegionResult], fallback: str) -> str:
    """Tight -L span for one chunk so GATK does not re-scan the full interval."""
    if not regions:
        return fallback
    chrom = str(regions[0].chrom)
    start = min(int(r.padded_start) for r in regions)
    end = max(int(r.padded_end) for r in regions)
    if end < start:
        return fallback
    return f"{chrom}:{start}-{end}"


def _plan_region_chunks(
    n_regions: int, region_chunk_size: int, num_workers: int
) -> List[List[int]]:
    """
    Partition indices into JVM jobs.

    With one worker, use a single job (HC-like one BAM pass). With W workers,
    size jobs so one wave covers the work: effective = max(chunk_size, ceil(N/W)).
    """
    if n_regions <= 0:
        return []
    w = max(1, int(num_workers))
    effective = max(int(region_chunk_size), (n_regions + w - 1) // w)
    return [
        list(range(start, min(n_regions, start + effective)))
        for start in range(0, n_regions, effective)
    ]


def _bisect_retry(
    chunk: List[int],
    run_fn,
    chunk_results: Dict[
        int, Tuple[List[int], Dict[int, PairHMMRegionResult], List[str], List[str]]
    ],
) -> None:
    """Retry a failed chunk by halves (log N JVMs) instead of per-region singletons."""
    stack = [chunk]
    while stack:
        ids = stack.pop()
        if not ids:
            continue
        err, by_g, body, hbody = run_fn(ids)
        if err is None:
            chunk_results[ids[0]] = (ids, by_g, body, hbody)
            continue
        if len(ids) == 1:
            continue
        mid = len(ids) // 2
        stack.append(ids[mid:])
        stack.append(ids[:mid])


def _regions_from_events(events_tsv: Path) -> List[AssemblyRegionResult]:
    """Build padded-only regions from events TSV when active_regions were not stored."""
    by_idx: Dict[int, AssemblyRegionResult] = {}
    with events_tsv.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        del header
        for raw in fh:
            cols = raw.strip().split("\t")
            if len(cols) < 6:
                continue
            idx = int(cols[0])
            if idx in by_idx:
                continue
            contig = cols[3]
            start = int(cols[4])
            end = int(cols[5])
            by_idx[idx] = AssemblyRegionResult(
                chrom=contig,
                active_start=start,
                active_end=end,
                is_active=True,
                padded_start=start,
                padded_end=end,
            )
    if not by_idx:
        return []
    n = max(by_idx) + 1
    return [
        by_idx.get(
            i,
            AssemblyRegionResult(
                chrom="unknown",
                active_start=1,
                active_end=1,
                is_active=False,
                padded_start=1,
                padded_end=1,
            ),
        )
        for i in range(n)
    ]


def _parse_trimmed_haplotypes_tsv(path: Path) -> Dict[int, List[TrimmedHaplotype]]:
    """Parse DumpPairHMMLikelihoods ``--haplotypes-output`` (post-trim hap order)."""
    by_region: Dict[int, Dict[int, TrimmedHaplotype]] = {}
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().strip()
        if not header.startswith("region_index\thap_index\thaplotype_bases"):
            raise RuntimeError(f"Unexpected trimmed-haplotype TSV header: {header}")
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < 6:
                continue
            ri = int(cols[0])
            hi = int(cols[1])
            if len(cols) >= 10:
                ref_contig = cols[6]
                ref_start = int(cols[7])
                ref_end = int(cols[8])
                align_start = int(cols[9])
            else:
                ref_contig, ref_start, ref_end, align_start = ".", -1, -1, 0
            by_region.setdefault(ri, {})[hi] = TrimmedHaplotype(
                bases=cols[2],
                cigar=cols[3],
                score=float(cols[4]),
                is_ref=cols[5].lower() == "true",
                ref_contig=ref_contig,
                ref_start=ref_start,
                ref_end=ref_end,
                align_start_hapwrt_ref=align_start,
            )
    out: Dict[int, List[TrimmedHaplotype]] = {}
    for ri, hmap in by_region.items():
        if not hmap:
            out[ri] = []
            continue
        n = max(hmap) + 1
        out[ri] = [hmap[i] for i in range(n) if i in hmap]
        # If sparse indices, keep only contiguous prefix matching matrix expectation.
        if len(out[ri]) != n:
            out[ri] = [hmap[i] for i in sorted(hmap)]
    return out


def _parse_likelihood_tsv(path: Path) -> Dict[int, PairHMMRegionResult]:
    """Parse DumpPairHMMLikelihoods TSV into dense per-region matrices."""
    # region -> read_key -> (read_name, hap_index -> lik)
    accum: Dict[int, Dict[Tuple[str, int, int], Dict[int, float]]] = {}
    n_haps: Dict[int, int] = {}
    n_rows: Dict[int, int] = {}

    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header.startswith("region_index\tsample\tread_name"):
            raise RuntimeError(f"Unexpected PairHMM TSV header: {header.strip()}")
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < 7:
                continue
            ri = int(cols[0])
            read_name = cols[2]
            read_start = int(cols[3])
            read_end = int(cols[4])
            hap_index = int(cols[5])
            lik = float(cols[6])
            key = (read_name, read_start, read_end)
            region_map = accum.setdefault(ri, {})
            region_map.setdefault(key, {})[hap_index] = lik
            n_haps[ri] = max(n_haps.get(ri, 0), hap_index + 1)
            n_rows[ri] = n_rows.get(ri, 0) + 1

    out: Dict[int, PairHMMRegionResult] = {}
    for ri, reads_map in accum.items():
        nh = n_haps.get(ri, 0)
        # Stable order: sorted by (start, end, name)
        keys = sorted(reads_map.keys(), key=lambda k: (k[1], k[2], k[0]))
        matrix: List[List[float]] = []
        names: List[str] = []
        starts: List[int] = []
        ends: List[int] = []
        for key in keys:
            names.append(key[0])
            starts.append(int(key[1]))
            ends.append(int(key[2]))
            hap_map = reads_map[key]
            row = [hap_map.get(h, float("-inf")) for h in range(nh)]
            matrix.append(row)
        out[ri] = PairHMMRegionResult(
            region_index=ri,
            read_names=names,
            n_haplotypes=nh,
            log10_lik=matrix,
            n_rows_tsv=n_rows.get(ri, 0),
            read_starts=starts,
            read_ends=ends,
        )
    return out


def _rewrite_tsv_for_kept_regions(
    src: Path,
    dst: Path,
    kept_global: Sequence[int],
    *,
    n_cols: int,
) -> None:
    global_to_local = {g: i for i, g in enumerate(kept_global)}
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        header = fin.readline()
        fout.write(header)
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < n_cols:
                continue
            g = int(cols[0])
            if g not in global_to_local:
                continue
            cols[0] = str(global_to_local[g])
            fout.write("\t".join(cols) + "\n")


def _write_regions_file(regions: Sequence[AssemblyRegionResult], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write("#contig\tactive_start\tactive_end\tpadded_start\tpadded_end\n")
        for r in regions:
            fh.write(
                f"{r.chrom}\t{int(r.active_start)}\t{int(r.active_end)}\t"
                f"{int(r.padded_start)}\t{int(r.padded_end)}\n"
            )


def _write_reads_bam(reads: Sequence[pysam.AlignedSegment], out_bam: Path) -> None:
    if not reads:
        raise ValueError("No reads to write for PairHMM")
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")
    # DumpPairHMMLikelihoods assumes coordinate order (forward read cursor).
    ordered = sorted(
        reads,
        key=lambda r: (
            r.reference_id if r.reference_id is not None else 1 << 30,
            int(r.reference_start) if r.reference_start is not None else 1 << 30,
        ),
    )
    with pysam.AlignmentFile(str(out_bam), "wb", header=header) as out:
        for r in ordered:
            out.write(r)
    pysam.index(str(out_bam))


def _parse_xmx_gb(java_options: Optional[str]) -> float:
    if not java_options:
        return 2.0
    m = re.search(r"-Xmx(\d+(?:\.\d+)?)([kKmMgGtT]?)", java_options)
    if not m:
        return 2.0
    value = float(m.group(1))
    unit = (m.group(2) or "g").lower()
    scale = {"k": 1.0 / (1024**2), "m": 1.0 / 1024, "g": 1.0, "t": 1024.0}
    return value * scale.get(unit, 1.0)


def _available_ram_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 4.0


def _resolve_workers(num_workers: Optional[int], java_options: Optional[str] = None) -> int:
    """
    Cap parallel GATK JVMs by MemAvailable.

    MemAvailable already reflects Python RSS, so only reserve ~1g for OS /
    page cache (same as activity / haplotypes). The old 3g reserve forced a
    single worker and multi-wave full-BAM rescans.
    """
    cpus = os.cpu_count() or 2
    xmx_gb = max(0.5, _parse_xmx_gb(java_options))
    budget_gb = max(1.0, _available_ram_gb() - 1.0)
    mem_cap = max(1, int(budget_gb // xmx_gb))
    auto = max(1, min(cpus, mem_cap, 8))
    if num_workers is None:
        return auto
    requested = max(1, int(num_workers))
    if requested > mem_cap:
        logger.warning(
            "Requested PairHMM workers=%d with ~%.1fg Xmx exceeds ~%.1fg free; "
            "capping to %d to avoid OOM",
            requested,
            xmx_gb,
            budget_gb,
            mem_cap,
        )
        return mem_cap
    return requested
