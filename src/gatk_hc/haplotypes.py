"""
HC-exact per-region haplotype assembly via DumpReadThreadingGraphEdges.

Produces injectable haplotypes + events TSVs so genotyping can skip re-assembly.
"""

from __future__ import annotations

import heapq
import logging
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import pysam

from .assembly_regions import AssemblyRegionResult
from .paths import default_java_options, gatk_dump_wrapper, gatk_subprocess_env
from .tempfiles import mkdtemp

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
DEFAULT_KMER_SIZES = (10, 25)


@dataclass
class AssembledHaplotype:
    """One haplotype from DumpReadThreadingGraphEdges --emit-haplotypes."""

    bases: str
    cigar: str
    score: float
    is_ref: bool
    graph_index: int
    status: str
    kmer_size: int


@dataclass
class HaplotypeAssemblyResult:
    """
    Assembly output that genotyping consumes.

    ``haplotypes_tsv`` / ``events_tsv`` are DumpReadThreadingGraphEdges outputs
    (global region_index aligned with ``active_regions``). DumpHaplotypeCallerCalls
    injects them and skips assembleReads.
    """

    haplotypes_per_region: List[List[AssembledHaplotype]]
    read_ids_per_region: List[List[int]]
    haplotypes_tsv: Optional[Path] = None
    events_tsv: Optional[Path] = None
    work_dir: Optional[Path] = None
    active_regions: Optional[List[AssemblyRegionResult]] = None
    _extra: dict = field(default_factory=dict, repr=False)

    def __iter__(self) -> Iterator[object]:
        yield self.haplotypes_per_region
        yield self.read_ids_per_region

    @property
    def n_regions(self) -> int:
        return len(self.haplotypes_per_region)

    @property
    def n_nonempty(self) -> int:
        return sum(1 for hs in self.haplotypes_per_region if hs)

    @property
    def n_haplotypes(self) -> int:
        return sum(len(hs) for hs in self.haplotypes_per_region)


def check_haplotypes_per_region(
    reads: Sequence[pysam.AlignedSegment],
    active_regions: Sequence[AssemblyRegionResult],
    pruning: int,
    min_base_quality_score: int,
    full_region: dict,
    reference_path: PathLike,
    *,
    recover_all_dangling_branches: bool = False,
    min_dangling_branch_length: int = 20,
    max_num_haplotypes_in_population: int = 128,
    region_chunk_size: int = 2000,
    num_workers: Optional[int] = None,
    java_options: Optional[str] = None,
    bam_path: Optional[PathLike] = None,
) -> HaplotypeAssemblyResult:
    """
    Assemble haplotypes for each active region and persist injectable TSVs.

    Assembly knobs belong here only. ``generate_vcf_file`` must genotype from
    ``haplotypes_tsv`` / ``events_tsv`` without re-passing those knobs.

    ``bam_path``: optional indexed BAM holding exactly ``reads``, in order
    (e.g. the clipped BAM they were loaded from). When set, GATK reads it
    directly and ``reads`` is not written back out to a temp BAM. Without it,
    or if the file / its index is missing, ``reads`` is written as before.
    """
    regions_list = list(active_regions)
    if not regions_list:
        return HaplotypeAssemblyResult([], [], active_regions=regions_list)

    ref = Path(reference_path)
    if not ref.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref}")

    jopts = java_options or default_java_options("2g")
    if "-XX:ActiveProcessorCount" not in jopts:
        jopts = f"{jopts} -XX:ActiveProcessorCount=1"

    work_dir = mkdtemp(prefix="gatk_hc_haps_persist_")
    chrom = str(full_region["chr"])
    full_interval = f"{chrom}:{int(full_region['start'])}-{int(full_region['end'])}"

    # The read -> region assignment is independent of the assembly, and this
    # thread only waits on the GATK processes meanwhile: do both at once.
    with ThreadPoolExecutor(max_workers=1) as side:
        read_ids_future = side.submit(get_read_ids_per_region, reads, regions_list)
        haplotypes, haps_tsv, events_tsv = _assemble_haplotypes_batch(
            regions=regions_list,
            reads=reads,
            reference_path=ref,
            full_interval=full_interval,
            min_pruning=int(pruning),
            min_base_quality_score=int(min_base_quality_score),
            recover_all_dangling_branches=bool(recover_all_dangling_branches),
            min_dangling_branch_length=int(min_dangling_branch_length),
            max_num_haplotypes_in_population=int(max_num_haplotypes_in_population),
            region_chunk_size=max(1, int(region_chunk_size)),
            num_workers=_resolve_workers(num_workers, jopts),
            java_options=jopts,
            work_dir=work_dir,
            bam_path=_usable_indexed_bam(bam_path),
        )
        read_ids = read_ids_future.result()

    return HaplotypeAssemblyResult(
        haplotypes_per_region=haplotypes,
        read_ids_per_region=read_ids,
        haplotypes_tsv=haps_tsv,
        events_tsv=events_tsv,
        work_dir=work_dir,
        active_regions=regions_list,
    )


_check_haplotypes_per_region = check_haplotypes_per_region


def subset_haplotype_assembly(
    haplotype_assembly: HaplotypeAssemblyResult,
    focus_regions: Sequence[int],
) -> HaplotypeAssemblyResult:
    """
    Slice an existing assembly down to selected region indices.

    Does **not** re-run DumpReadThreadingGraphEdges. Builds a new
    ``HaplotypeAssemblyResult`` whose region indices are dense ``0..k-1``
    in **genomic order**, with remapped ``haplotypes_tsv`` / ``events_tsv``
    so PairHMM / genotyping can consume it.

    Genomic order is required: ``DumpPairHMMLikelihoods`` walks the BAM with a
    forward-only read cursor, so out-of-order regions silently get zero reads.
    """
    n = haplotype_assembly.n_regions
    # Drop invalid / out-of-range / duplicates (order resolved below).
    seen: Set[int] = set()
    idxs: List[int] = []
    for raw in focus_regions:
        i = int(raw)
        if i < 0 or i >= n or i in seen:
            continue
        seen.add(i)
        idxs.append(i)

    if not idxs:
        return HaplotypeAssemblyResult(
            haplotypes_per_region=[],
            read_ids_per_region=[],
            active_regions=[],
            _extra={"source_region_indices": []},
        )

    src_regions = haplotype_assembly.active_regions
    if src_regions is not None and len(src_regions) == n:
        # DumpPairHMMLikelihoods requires ascending padded spans.
        idxs.sort(
            key=lambda i: (
                str(src_regions[i].chrom),
                int(src_regions[i].padded_start),
                int(src_regions[i].padded_end),
                i,
            )
        )
        active = [src_regions[i] for i in idxs]
    else:
        # No span metadata: keep ascending source index (usual assembly order).
        idxs.sort()
        active = None

    haps = [list(haplotype_assembly.haplotypes_per_region[i]) for i in idxs]
    read_ids = [list(haplotype_assembly.read_ids_per_region[i]) for i in idxs]

    work_dir = mkdtemp(prefix="gatk_hc_haps_focus_")
    haps_tsv: Optional[Path] = None
    events_tsv: Optional[Path] = None
    old_to_new = {old: new for new, old in enumerate(idxs)}

    if haplotype_assembly.haplotypes_tsv is not None and Path(
        haplotype_assembly.haplotypes_tsv
    ).is_file():
        haps_tsv = work_dir / "haplotypes_focus.tsv"
        _filter_remap_tsv(
            Path(haplotype_assembly.haplotypes_tsv),
            haps_tsv,
            old_to_new,
            header=(
                "region_index\tgraph_index\tstatus\tkmer_size\t"
                "haplotype_bases\tcigar\tscore\tis_ref\n"
            ),
        )

    if haplotype_assembly.events_tsv is not None and Path(
        haplotype_assembly.events_tsv
    ).is_file():
        events_tsv = work_dir / "events_focus.tsv"
        _filter_remap_tsv(
            Path(haplotype_assembly.events_tsv),
            events_tsv,
            old_to_new,
            header=(
                "region_index\thap_index\tis_ref\tref_loc_contig\tref_loc_start\t"
                "ref_loc_end\talign_start_hapwrt_ref\tevent_start\tevent_ref\tevent_alt\n"
            ),
        )

    logger.info(
        "Focus haplotype assembly: kept %d / %d regions",
        len(idxs),
        n,
    )
    return HaplotypeAssemblyResult(
        haplotypes_per_region=haps,
        read_ids_per_region=read_ids,
        haplotypes_tsv=haps_tsv,
        events_tsv=events_tsv,
        work_dir=work_dir,
        active_regions=active,
        _extra={"source_region_indices": list(idxs)},
    )


def _filter_remap_tsv(
    src: Path,
    dst: Path,
    old_to_new: Dict[int, int],
    *,
    header: str,
) -> None:
    """Keep TSV rows whose region_index is in ``old_to_new``; rewrite to new index."""
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        first = fin.readline()
        fout.write(header if header else first)
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            try:
                old = int(cols[0])
            except ValueError:
                continue
            new = old_to_new.get(old)
            if new is None:
                continue
            cols[0] = str(new)
            fout.write("\t".join(cols) + "\n")


def get_read_ids_per_region(
    reads: Sequence[pysam.AlignedSegment],
    regions: Sequence[AssemblyRegionResult],
) -> List[List[int]]:
    """Assign read indices to regions by padded-span overlap."""
    if not regions:
        return []

    reg_starts0 = [int(r.padded_start) - 1 for r in regions]
    reg_ends0 = [int(r.padded_end) for r in regions]
    out: List[List[int]] = [[] for _ in regions]

    n_regions = len(regions)
    next_region = 0
    active_heap: List[Tuple[int, int]] = []
    active_set: Set[int] = set()

    for idx, read in enumerate(reads):
        if read.is_unmapped or read.reference_start is None or read.reference_end is None:
            continue
        r_start0 = int(read.reference_start)
        r_end0 = int(read.reference_end)
        if r_end0 <= r_start0:
            continue

        while next_region < n_regions and reg_starts0[next_region] < r_end0:
            heapq.heappush(active_heap, (reg_ends0[next_region], next_region))
            active_set.add(next_region)
            next_region += 1

        while active_heap and active_heap[0][0] <= r_start0:
            _, reg_idx = heapq.heappop(active_heap)
            active_set.discard(reg_idx)

        for reg_idx in active_set:
            if reg_starts0[reg_idx] < r_end0 and reg_ends0[reg_idx] > r_start0:
                out[reg_idx].append(idx)

    return out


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
    Partition region indices into JVM jobs.

    Stock HC walks all assembly regions in **one** BAM pass. With a single
    worker, force one job so we do not pay N JVM startups × full BAM scans.
    With W workers, size jobs so a wave covers ~all regions (~W jobs), while
    still respecting ``region_chunk_size`` as a soft upper bound when that
    does not create many serial waves.
    """
    if n_regions <= 0:
        return []
    w = max(1, int(num_workers))
    # Prefer ~W parallel shards; never create more serial waves than needed.
    # effective = max(caller_cap, ceil(N/W)) → W=1 ⇒ one HC-like pass.
    effective = max(int(region_chunk_size), (n_regions + w - 1) // w)
    return [
        list(range(start, min(n_regions, start + effective)))
        for start in range(0, n_regions, effective)
    ]


def _assemble_haplotypes_batch(
    regions: List[AssemblyRegionResult],
    reads: Sequence[pysam.AlignedSegment],
    *,
    reference_path: Path,
    full_interval: str,
    min_pruning: int,
    min_base_quality_score: int,
    recover_all_dangling_branches: bool,
    min_dangling_branch_length: int,
    max_num_haplotypes_in_population: int,
    region_chunk_size: int,
    num_workers: int,
    java_options: Optional[str],
    work_dir: Path,
    bam_path: Optional[Path] = None,
) -> Tuple[List[List[AssembledHaplotype]], Path, Path]:
    results: List[List[AssembledHaplotype]] = [[] for _ in regions]
    recover_flag = "true" if recover_all_dangling_branches else "false"
    jopts = java_options or default_java_options("2g")

    merged_haps = work_dir / "haplotypes_all.tsv"
    merged_events = work_dir / "events_all.tsv"
    hap_lines: List[str] = []
    event_lines: List[str] = []

    if bam_path is not None:
        in_bam = bam_path
    else:
        in_bam = work_dir / "reads.bam"
        _write_reads_bam(reads, in_bam)
    # Without this each JVM stalls on GCS metadata DNS lookups before doing any work.
    jvm_env = gatk_subprocess_env()

    def _run(global_ids: List[int]) -> Tuple[Optional[str], Dict[int, List[AssembledHaplotype]], List[str], List[str]]:
        if not global_ids:
            return None, {}, [], []
        subset = [regions[i] for i in global_ids]
        regions_path = work_dir / f"regions_{global_ids[0]}_{len(global_ids)}.tsv"
        out_tsv = work_dir / f"haps_{global_ids[0]}_{len(global_ids)}.tsv"
        events_tsv = work_dir / f"events_{global_ids[0]}_{len(global_ids)}.tsv"
        _write_regions_file(subset, regions_path)
        # Critical: restrict -L to this chunk's padded span. Using the full
        # interval made every serial chunk re-scan the entire BAM (~9× HC I/O).
        chunk_l = _chunk_interval(subset, full_interval)

        cmd = [
            str(gatk_dump_wrapper()),
            "--java-options",
            jopts,
            "DumpReadThreadingGraphEdges",
            "-R",
            str(reference_path),
            "-I",
            str(in_bam),
            "-L",
            chunk_l,
            "-O",
            str(out_tsv),
            "--regions-file",
            str(regions_path),
            "--emit-haplotypes",
            "true",
            "--events-output",
            str(events_tsv),
            "--kmer-sizes",
            ",".join(str(k) for k in DEFAULT_KMER_SIZES),
            "--min-pruning",
            str(min_pruning),
            "--recover-dangling-branches",
            "true",
            "--min-base-quality-score",
            str(min_base_quality_score),
            "--recover-all-dangling-branches",
            recover_flag,
            "--min-dangling-branch-length",
            str(min_dangling_branch_length),
            "--max-num-haplotypes-in-population",
            str(max_num_haplotypes_in_population),
            "--disable-tool-default-read-filters",
            "true",
        ]
        logger.info(
            "DumpReadThreadingGraphEdges --emit-haplotypes (%d regions, -L %s)",
            len(global_ids),
            chunk_l,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=jvm_env)
        logger.info(
            "DumpReadThreadingGraphEdges %d regions from index %d: exit %d in %.2fs",
            len(global_ids),
            global_ids[0],
            proc.returncode,
            time.perf_counter() - t0,
        )
        if proc.returncode == 0 and out_tsv.is_file():
            by_idx = _parse_haplotype_tsv_by_region(out_tsv)
            local_hap_lines: List[str] = []
            local_event_lines: List[str] = []
            _remap_tsv_region_index(out_tsv, global_ids, local_hap_lines, is_events=False)
            if events_tsv.is_file():
                _remap_tsv_region_index(events_tsv, global_ids, local_event_lines, is_events=True)
            return None, by_idx, local_hap_lines, local_event_lines
        return (proc.stderr or proc.stdout or "haplotype dump failed").strip()[:400], {}, [], []

    chunks = _plan_region_chunks(len(regions), region_chunk_size, num_workers)

    chunk_results: Dict[int, Tuple[List[int], Dict[int, List[AssembledHaplotype]], List[str], List[str]]] = {}

    # A chunk that fails (e.g. the JVM ran out of heap) is split in two and
    # retried in parallel until single regions remain; a region that still
    # fails alone gets no haplotypes. Regions are assembled independently of
    # their chunk, so this gives what retrying every region of the chunk in its
    # own JVM, one after another, gave: without the thousands of JVM starts.
    pending = chunks
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        while pending:
            future_to_chunk = {pool.submit(_run, chunk_ids): chunk_ids for chunk_ids in pending}
            pending = []
            for fut in as_completed(future_to_chunk):
                chunk_ids = future_to_chunk[fut]
                err, by_idx, ch_haps, ch_events = fut.result()
                if err is None:
                    chunk_results[chunk_ids[0]] = (chunk_ids, by_idx, ch_haps, ch_events)
                    continue
                logger.warning(
                    "haplotype dump failed for %d region(s) from index %d: %s",
                    len(chunk_ids),
                    chunk_ids[0],
                    err,
                )
                if len(chunk_ids) > 1:
                    mid = len(chunk_ids) // 2
                    pending.append(chunk_ids[:mid])
                    pending.append(chunk_ids[mid:])

    for start in sorted(chunk_results):
        chunk_ids, by_idx, ch_haps, ch_events = chunk_results[start]
        for local_idx, global_idx in enumerate(chunk_ids):
            results[global_idx] = by_idx.get(local_idx, [])
        hap_lines.extend(ch_haps)
        event_lines.extend(ch_events)

    with merged_haps.open("w", encoding="utf-8") as fh:
        fh.write(
            "region_index\tgraph_index\tstatus\tkmer_size\thaplotype_bases\tcigar\tscore\tis_ref\n"
        )
        fh.writelines(hap_lines)
    with merged_events.open("w", encoding="utf-8") as fh:
        fh.write(
            "region_index\thap_index\tis_ref\tref_loc_contig\tref_loc_start\tref_loc_end"
            "\talign_start_hapwrt_ref\tevent_start\tevent_ref\tevent_alt\n"
        )
        fh.writelines(event_lines)

    return results, merged_haps, merged_events


def _remap_tsv_region_index(
    path: Path,
    global_ids: Sequence[int],
    out_lines: List[str],
    *,
    is_events: bool,
) -> None:
    """Rewrite local chunk region_index → global active_regions index."""
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        del header  # merged file writes its own header
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            local = int(cols[0])
            if local < 0 or local >= len(global_ids):
                continue
            cols[0] = str(global_ids[local])
            out_lines.append("\t".join(cols) + "\n")


def _write_regions_file(regions: Sequence[AssemblyRegionResult], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write("#contig\tstart_1based\tend_1based\n")
        for r in regions:
            fh.write(f"{r.chrom}\t{int(r.padded_start)}\t{int(r.padded_end)}\n")


def _parse_haplotype_tsv_by_region(path: Path) -> Dict[int, List[AssembledHaplotype]]:
    by_region: Dict[int, List[AssembledHaplotype]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline().strip()
        if not header:
            return {}
        if not header.startswith(
            "region_index\tgraph_index\tstatus\tkmer_size\thaplotype_bases\tcigar\tscore\tis_ref"
        ):
            raise RuntimeError(f"Unexpected haplotype dump header: {header}")
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) != 8:
                continue
            region_idx = int(cols[0])
            by_region[region_idx].append(
                AssembledHaplotype(
                    graph_index=int(cols[1]),
                    status=cols[2],
                    kmer_size=int(cols[3]),
                    bases=cols[4],
                    cigar=cols[5],
                    score=float(cols[6]),
                    is_ref=(cols[7].lower() == "true"),
                )
            )
    return dict(by_region)


def _write_reads_bam(reads: Sequence[pysam.AlignedSegment], out_bam: Path) -> None:
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")
    # BGZF blocks are compressed independently, so htslib worker threads give
    # the same bytes as a single-threaded write (checked: identical .bam and
    # .bai SHA-256 for 1..12 threads). No JVMs are running yet, so cores are free.
    threads = max(1, min(8, os.cpu_count() or 1))
    with pysam.AlignmentFile(str(out_bam), "wb", header=header, threads=threads) as out:
        for r in reads:
            out.write(r)
    pysam.index("-@", str(threads), str(out_bam))


def _usable_indexed_bam(bam_path: Optional[PathLike]) -> Optional[Path]:
    """``bam_path`` if both it and a ``.bai`` exist, else None (caller rewrites)."""
    if bam_path is None:
        return None
    bam = Path(bam_path)
    if not bam.is_file():
        return None
    if Path(str(bam) + ".bai").is_file() or bam.with_suffix(".bai").is_file():
        return bam
    return None


def _parse_xmx_gb(java_options: Optional[str]) -> float:
    """Best-effort parse of -Xmx from java options; default 2g."""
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
                    # kB
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 4.0


def _resolve_workers(num_workers: Optional[int], java_options: Optional[str] = None) -> int:
    """
    Cap parallel GATK JVMs so total heap fits in MemAvailable.

    MemAvailable already reflects Python RSS (in-memory reads), so only reserve
    ~1g for OS / page cache — same accounting as activity. The old 3g reserve
    often forced a single worker and ~9 serial full-BAM rescans.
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
            "Requested haplotype workers=%d with ~%.1fg Xmx exceeds ~%.1fg free; "
            "capping to %d to avoid OOM",
            requested,
            xmx_gb,
            budget_gb,
            mem_cap,
        )
        return mem_cap
    return requested
