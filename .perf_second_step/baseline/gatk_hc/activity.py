"""
HC-exact per-locus active probabilities via GATK 4.5.0.0 HaplotypeCaller.

Delegates to stock HC ``isActive`` → soft-clip propagation →
``BandPassActivityProfile`` smoothing, dumped with
``--activity-profile-out`` under ``--just-determine-active-regions``.

Large intervals are sharded and run in parallel via ``java -cp`` (patched
installDist). Each shard is expanded by ``_ACTIVITY_SHARD_PAD`` and only the
shard interior is kept, so merged BandPass probs match a single-process dump.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pysam

from .paths import default_java_options, gatk_dump_wrapper

_GATK_INSTALL_LIB = Path("/home/trong/PC/gatk/build/install/gatk/lib")
_GATK_CP_CACHE: Optional[str] = None


def _gatk_classpath() -> Optional[str]:
    """Classpath for patched installDist libs (avoids per-shard Python gatk launcher)."""
    global _GATK_CP_CACHE
    if _GATK_CP_CACHE is not None:
        return _GATK_CP_CACHE or None
    if not _GATK_INSTALL_LIB.is_dir():
        _GATK_CP_CACHE = ""
        return None
    jars = sorted(_GATK_INSTALL_LIB.glob("*.jar"))
    if not jars:
        _GATK_CP_CACHE = ""
        return None
    _GATK_CP_CACHE = ":".join(str(j) for j in jars)
    return _GATK_CP_CACHE

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# HomoSapiensConstants / GenotypeCalculationArgumentCollection defaults
_HC_DEFAULT_HETEROZYGOSITY = 0.001
_HC_DEFAULT_SAMPLE_PLOIDY = 2

# BandPassActivityProfile: DEFAULT_MAX_PROB_PROPAGATION_DISTANCE(50) + MAX_FILTER_SIZE(50).
# Extra margin so soft-clip propagation + Gaussian edges match a full-interval run.
_ACTIVITY_SHARD_PAD = 150


def calculate_active_probability(
    min_base_quality_score: int,
    reference_path: PathLike,
    region: dict,
    heterozygosity: float = _HC_DEFAULT_HETEROZYGOSITY,
    *,
    sample_ploidy: int = _HC_DEFAULT_SAMPLE_PLOIDY,
    java_options: Optional[str] = None,
    num_workers: Optional[int] = None,
    bam_path: Optional[PathLike] = None,
    min_mapping_quality: int = 0,
    max_reads_per_alignment_start: int = 0,
) -> Dict[str, object]:

    ref = Path(reference_path)
    if not ref.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref}")

    chrom = str(region["chr"])
    start = int(region["start"])
    end = int(region["end"])
    if end < start:
        raise ValueError(f"Invalid region: end ({end}) < start ({start})")

    # Cap per-JVM CPU so N workers don't oversubscribe a 12-core host.
    jopts = java_options or (
        "-Xmx768m -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
    )
    if "-XX:ActiveProcessorCount" not in jopts:
        jopts = f"{jopts} -XX:ActiveProcessorCount=1"
    workers = _resolve_workers(num_workers, jopts)
    gatk_cp = _gatk_classpath()
    gatk_bin = gatk_dump_wrapper()
    jopt_args = jopts.split()

    with tempfile.TemporaryDirectory(prefix="gatk_hc_activity_") as tmp:
        tmp_path = Path(tmp)
        if bam_path is not None:
            in_bam = Path(bam_path)
            if not in_bam.is_file():
                raise FileNotFoundError(f"BAM not found: {in_bam}")
            contig_len = _contig_length_from_bam(in_bam, chrom, end)
            shards = _make_shards(start, end, workers)

        logger.info(
            "HaplotypeCaller activity profile: %d shard(s), %d worker(s), "
            "mbq=%d het=%s ploidy=%d bam=%s",
            len(shards),
            workers,
            int(min_base_quality_score),
            heterozygosity,
            int(sample_ploidy),
            in_bam.name,
        )

        probs: Dict[int, float] = {}
        raw_probs: Dict[int, float] = {}

        def _run_shard(
            shard_idx: int, shard_start: int, shard_end: int
        ) -> Tuple[Dict[int, float], Dict[int, float]]:
            run_start = max(1, shard_start - _ACTIVITY_SHARD_PAD)
            run_end = min(contig_len, shard_end + _ACTIVITY_SHARD_PAD)
            interval = f"{chrom}:{run_start}-{run_end}"
            out_vcf = tmp_path / f"hc_{shard_idx}.vcf.gz"
            smoothed_tsv = tmp_path / f"activity_smoothed_{shard_idx}.tsv"

            hc_args = [
                "HaplotypeCaller",
                "-R",
                str(ref),
                "-I",
                str(in_bam),
                "-L",
                interval,
                "-O",
                str(out_vcf),
                "--min-base-quality-score",
                str(int(min_base_quality_score)),
                "--heterozygosity",
                str(float(heterozygosity)),
                "--sample-ploidy",
                str(int(sample_ploidy)),
                "--minimum-mapping-quality",
                str(int(min_mapping_quality)),
                "--max-reads-per-alignment-start",
                str(int(max_reads_per_alignment_start)),
                "--just-determine-active-regions",
                "true",
                "--activity-profile-out",
                str(smoothed_tsv),
                # Skip raw dump: writing ~1 locus/base × 8 shards saturates disk and
                # does not affect BandPass-smoothed probs used for region cutting.
                "--create-output-variant-index",
                "false",
                "--QUIET",
                "true",
            ]
            if gatk_cp:
                cmd = [
                    "java",
                    *jopt_args,
                    "-cp",
                    gatk_cp,
                    "org.broadinstitute.hellbender.Main",
                    *hc_args,
                ]
            else:
                cmd = [str(gatk_bin), "--java-options", jopts, *hc_args]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            elapsed = time.time() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    "HaplotypeCaller activity-profile dump failed "
                    f"(shard {shard_idx} {interval}, exit {proc.returncode}).\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"STDOUT:\n{proc.stdout}\n"
                    f"STDERR:\n{proc.stderr}"
                )
            sm = _parse_activity_tsv(
                smoothed_tsv, chrom, keep_start=shard_start, keep_end=shard_end
            )
            logger.info(
                "Activity shard %d %s done in %.2fs (smoothed=%d)",
                shard_idx,
                interval,
                elapsed,
                len(sm),
            )
            return sm, {}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_run_shard, i, s0, s1): i for i, (s0, s1) in enumerate(shards)
            }
            for fut in as_completed(futures):
                sm, raw = fut.result()
                probs.update(sm)
                raw_probs.update(raw)

    return {
        "contig": chrom,
        "probs": probs,
        "raw_probs": raw_probs,
    }


def _make_shards(start: int, end: int, n_shards: int) -> List[Tuple[int, int]]:
    """Disjoint 1-based inclusive shards covering [start, end] (equal length)."""
    n_shards = max(1, int(n_shards))
    length = end - start + 1
    if n_shards == 1 or length <= n_shards:
        return [(start, end)]
    n = min(length, n_shards)
    shard_len = (length + n - 1) // n
    shards: List[Tuple[int, int]] = []
    cur = start
    while cur <= end:
        shard_end = min(end, cur + shard_len - 1)
        shards.append((cur, shard_end))
        cur = shard_end + 1
    return shards


def _contig_length_from_reads(
    reads: Sequence[pysam.AlignedSegment], chrom: str, fallback_end: int
) -> int:
    header = reads[0].header
    if header is not None:
        try:
            tid = header.get_tid(chrom)
            if tid is not None and tid >= 0:
                return int(header.lengths[tid])
        except (ValueError, KeyError, TypeError, IndexError):
            pass
    return max(fallback_end, 1)


def _contig_length_from_bam(bam: Path, chrom: str, fallback_end: int) -> int:
    with pysam.AlignmentFile(str(bam), "rb") as af:
        try:
            tid = af.header.get_tid(chrom)
            if tid is not None and tid >= 0:
                return int(af.header.lengths[tid])
        except (ValueError, KeyError, TypeError, IndexError):
            pass
    return max(fallback_end, 1)


def _write_reads_bam(reads: Sequence[pysam.AlignedSegment], out_bam: Path) -> None:
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")
    threads = max(1, min(4, os.cpu_count() or 1))
    # Compressed BAM: smaller on disk → better page-cache hit rate for parallel HC.
    with pysam.AlignmentFile(str(out_bam), "wb", header=header, threads=threads) as out:
        for r in reads:
            out.write(r)
    pysam.index(str(out_bam))


def _parse_activity_tsv(
    path: Path,
    expected_contig: str,
    *,
    keep_start: Optional[int] = None,
    keep_end: Optional[int] = None,
) -> Dict[int, float]:
    """Parse GATK activity-profile TSV: contig  pos_1based  prob."""
    out: Dict[int, float] = {}
    if not path.is_file():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            contig, pos_s, prob_s = parts[0], parts[1], parts[2]
            if contig != expected_contig:
                continue
            try:
                pos = int(pos_s)
                prob = float(prob_s)
            except ValueError:
                continue
            if keep_start is not None and pos < keep_start:
                continue
            if keep_end is not None and pos > keep_end:
                continue
            if prob > 0.0:
                out[pos] = prob
    return out


def _parse_xmx_gb(java_options: Optional[str]) -> float:
    if not java_options:
        return 1.5
    m = re.search(r"-Xmx(\d+(?:\.\d+)?)([kKmMgGtT]?)", java_options)
    if not m:
        return 1.5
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
    Cap parallel HC JVMs by MemAvailable.

    MemAvailable already reflects Python RSS, so only reserve ~1.5g for OS /
    page cache rather than double-counting the read list.
    """
    cpus = os.cpu_count() or 2
    xmx_gb = max(0.5, _parse_xmx_gb(java_options))
    # MemAvailable already excludes Python RSS; keep a small OS/page-cache cushion.
    budget_gb = max(1.0, _available_ram_gb() - 1.0)
    mem_cap = max(1, int(budget_gb // xmx_gb))
    auto = max(1, min(cpus, mem_cap, 12))
    if num_workers is None:
        return auto
    requested = max(1, int(num_workers))
    if requested > mem_cap:
        logger.warning(
            "Requested activity workers=%d with ~%.1fg Xmx exceeds ~%.1fg budget; "
            "capping to %d to avoid OOM",
            requested,
            xmx_gb,
            budget_gb,
            mem_cap,
        )
        return mem_cap
    return requested
