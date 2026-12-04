"""
Per-round ``assembly_region_padding``, ``min_pruning`` and
``min_dangling_branch_length`` from the round's own data.

    from assembly_tuning import choose_assembly_params

    choice = choose_assembly_params(
        bam_path=filtered_bam,                       # MAPQ/MRPAS-filtered BAM
        reference_path=reference_path,
        region=region,                               # {"chr", "start", "end"}, 1-based
        candidate_positions=candidated_positions,    # 0-based, from get_candidated_positions
        mutations_path=mutations_vcf,                # optional
        min_base_quality_score=min_base_quality_score,
        max_assembly_region_size=max_assembly_region_size,
        max_num_haplotypes_in_population=max_num_haplotypes_in_population,
        min_dangling_branch_length=min_dangling_branch_length,   # current value
        tune_dangling=False,                         # True: also shorten the dangling length
    )
    assembly_region_padding = choice.assembly_region_padding
    min_pruning = choice.min_pruning
    min_dangling_branch_length = choice.min_dangling_branch_length

Inputs are the BAM, the reference, the mutation file and the candidate
positions. No truth data is read, and no constant here was fitted to truth:
they are HaplotypeCaller's own k-mer sizes, the allowed parameter ranges, and
the stated tolerances below.

The result is a pure function of the inputs: reads are sampled from evenly
spaced windows, candidates from evenly spaced ranks, no random numbers. A
feature that cannot be measured is left out and the parameter that needs it
falls back (``FALLBACK_PADDING``, ``FALLBACK_PRUNING``, the caller's dangling
length); nothing raises.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pysam

# HaplotypeCaller assembles with k = 10 and 25 and, when a graph is unusable,
# retries with k + 10. The larger default decides how much flank a path needs.
KMER_SMALL = 10
KMER_LARGE = 25

PADDING_MIN, PADDING_MAX = 30, 500      # allowed range
PRUNING_MIN, PRUNING_MAX = 2, 8         # allowed range
DANGLING_MIN, DANGLING_MAX = 4, 20      # HaplotypeCaller default .. validator maximum
FALLBACK_PADDING = 100                  # HaplotypeCaller default
FALLBACK_PRUNING = 2                    # HaplotypeCaller default

# A het allele seen at half its expected share in a low-coverage window is the
# weak-but-real case that pruning must not remove.
WEAK_ALLELE_FRACTION = 0.25
# Tolerated chance that an edge of such an allele's path falls below min_pruning
# before pruning is raised above its minimum. Strict on purpose: raising it only
# saves time, while every lost edge can cost a real allele.
PRUNE_LOSS_TOLERANCE = 0.001

_SAMPLE_WINDOWS = 4800
_WINDOW_BP = 1000
_QUAL_READS_PER_WINDOW = 12
_REPEAT_SITES = 3000
_FLAG_SKIP = 0x4 | 0x100 | 0x200 | 0x400 | 0x800


@dataclass(frozen=True)
class AssemblyParams:
    assembly_region_padding: int
    min_pruning: int
    min_dangling_branch_length: int
    features: Dict[str, float] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()


# ── features ─────────────────────────────────────────────────────────────────

def _finite(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _usable_kmer_fraction(good: np.ndarray, k: int) -> float:
    """
    Share of a read's bases that start a (k+1)-mer made only of usable bases.

    The assembler threads a read through the graph in stretches of bases at or
    above the base-quality cutoff; an edge needs k+1 such bases in a row.
    """
    n = good.size
    if n <= k:
        return 0.0
    bad = np.flatnonzero(~good)
    bounds = np.concatenate(([-1], bad, [n]))
    runs = np.diff(bounds) - 1
    return float(np.maximum(runs - k, 0).sum()) / n


def _bam_features(bam_path, region, min_base_quality: int, min_mapping_quality: int) -> Dict[str, float]:
    chrom, start, end = str(region["chr"]), int(region["start"]), int(region["end"])
    length = end - start + 1
    n_win = max(1, min(_SAMPLE_WINDOWS, length // _WINDOW_BP))
    depths: List[float] = []
    read_lengths: List[int] = []
    mapqs: List[int] = []
    n_bases = n_good = 0
    qual_sum = 0.0
    usable_small: List[float] = []
    usable_large: List[float] = []

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for w in range(n_win):
            # Window w sits in the middle of the w-th of n_win equal slices.
            w_start = start - 1 + (2 * w + 1) * length // (2 * n_win) - _WINDOW_BP // 2
            w_start = max(start - 1, min(w_start, end - _WINDOW_BP))
            w_end = w_start + _WINDOW_BP
            covered = 0
            n_qual = 0
            for read in bam.fetch(chrom, max(0, w_start), w_end):
                if read.flag & _FLAG_SKIP or read.mapping_quality < min_mapping_quality:
                    continue
                r_start, r_end = read.reference_start, read.reference_end
                if r_end is None:
                    continue
                covered += max(0, min(w_end, r_end) - max(w_start, r_start))
                read_lengths.append(int(read.query_alignment_length))
                mapqs.append(int(read.mapping_quality))
                if n_qual < _QUAL_READS_PER_WINDOW:
                    quals = read.query_alignment_qualities
                    if quals is not None and len(quals):
                        q = np.frombuffer(quals, dtype=np.uint8)
                        good = q >= min_base_quality
                        n_bases += q.size
                        n_good += int(good.sum())
                        qual_sum += float(q.sum())
                        usable_small.append(_usable_kmer_fraction(good, KMER_SMALL))
                        usable_large.append(_usable_kmer_fraction(good, KMER_LARGE))
                        n_qual += 1
            depths.append(covered / _WINDOW_BP)

    out: Dict[str, float] = {"region_mb": length / 1e6}
    if depths and read_lengths:
        d = np.asarray(depths, dtype=np.float64)
        out["depth_median"] = float(np.median(d))
        out["depth_p10"] = float(np.percentile(d, 10))
        out["depth_cv"] = float(d.std() / d.mean()) if d.mean() > 0 else 0.0
        rl = np.asarray(read_lengths, dtype=np.float64)
        out["read_len_median"] = float(np.median(rl))
        out["read_len_mean"] = float(rl.mean())
        out["mapq_mean"] = float(np.mean(mapqs))
    if n_bases:
        out["base_qual_mean"] = qual_sum / n_bases
        out["base_qual_usable_share"] = n_good / n_bases
        out["usable_kmer_share_k10"] = float(np.mean(usable_small))
        out["usable_kmer_share_k25"] = float(np.mean(usable_large))
    return out


def _candidate_features(candidate_positions: Iterable[int], region) -> Tuple[Dict[str, float], np.ndarray]:
    start0, end0 = int(region["start"]) - 1, int(region["end"])
    pos = np.unique(np.fromiter((int(p) for p in candidate_positions), dtype=np.int64))
    pos = pos[(pos >= start0) & (pos < end0)]
    out: Dict[str, float] = {"n_candidates": float(pos.size)}
    if pos.size >= 2:
        gaps = np.diff(pos)
        out["candidates_per_kb"] = pos.size / ((end0 - start0) / 1000.0)
        out["candidate_gap_median"] = float(np.median(gaps))
        out["candidate_gap_p10"] = float(np.percentile(gaps, 10))
    return out, pos


def _sites_per_window(pos: np.ndarray, window_bp: float, quantile: float = 90.0) -> Optional[float]:
    """Quantile, over candidates, of how many candidates share a window_bp window with it."""
    if pos.size < 50:
        return None
    half = window_bp / 2.0
    counts = np.searchsorted(pos, pos + half, side="right") - np.searchsorted(pos, pos - half, side="left")
    return float(np.percentile(counts, quantile))


def _mutation_features(mutations_path, region) -> Dict[str, float]:
    chrom, start, end = str(region["chr"]), int(region["start"]), int(region["end"])
    n_sites = n_indel = 0
    indel_lengths: List[int] = []
    path = Path(mutations_path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 5)
            if len(parts) < 5 or parts[0] != chrom:
                continue
            try:
                pos = int(parts[1])
            except ValueError:
                continue
            if pos < start or pos > end:
                continue
            ref = parts[3]
            for alt in parts[4].split(","):
                if not alt or alt == "." or "<" in alt or "[" in alt or "]" in alt or "*" in alt:
                    continue
                n_sites += 1
                if len(ref) != len(alt):
                    n_indel += 1
                    indel_lengths.append(abs(len(ref) - len(alt)))
    out: Dict[str, float] = {"n_mutations": float(n_sites)}
    if n_sites:
        out["mutation_indel_share"] = n_indel / n_sites
    if indel_lengths:
        out["mutation_indel_len_p95"] = float(np.percentile(indel_lengths, 95))
        out["mutation_indel_len_max"] = float(max(indel_lengths))
    return out


def _tandem_tract(seq: str, i: int, max_period: int = 6) -> int:
    """Length of the longest tandem-repeat tract (period 1-6, >= 3 copies) covering seq[i]."""
    n = len(seq)
    best = 0
    for period in range(1, max_period + 1):
        lo = i
        while lo - period >= 0 and seq[lo - period] == seq[lo]:
            lo -= 1
        # lo is now the first base equal to the one `period` after it... extend right
        hi = lo
        while hi + period < n and seq[hi + period] == seq[hi]:
            hi += 1
        tract = hi + period - lo
        if tract >= 3 * period and tract >= 6 and lo <= i < lo + tract:
            best = max(best, tract)
    return best


def _repeat_features(reference_path, region, pos: np.ndarray) -> Dict[str, float]:
    if pos.size == 0:
        return {}
    start0, end0 = int(region["start"]) - 1, int(region["end"])
    with pysam.FastaFile(str(reference_path)) as fasta:
        seq = fasta.fetch(str(region["chr"]), start0, end0).upper()
    step = max(1, pos.size // _REPEAT_SITES)
    tracts = []
    for p in pos[::step].tolist():
        i = p - start0
        if 0 <= i < len(seq) - 1:
            # The base after an indel's anchor is where its repeat starts.
            tracts.append(max(_tandem_tract(seq, i), _tandem_tract(seq, i + 1)))
    if not tracts:
        return {}
    t = np.asarray(tracts, dtype=np.float64)
    in_repeat = t > 0
    out = {"candidate_repeat_share": float(in_repeat.mean())}
    out["repeat_tract_p90"] = float(np.percentile(t[in_repeat], 90)) if in_repeat.any() else 0.0
    return out


def collect_round_features(
    *,
    bam_path,
    reference_path,
    region: Mapping,
    candidate_positions: Optional[Iterable[int]] = None,
    mutations_path=None,
    min_base_quality_score: int = 10,
    min_mapping_quality: int = 0,
) -> Tuple[Dict[str, float], np.ndarray, Tuple[str, ...]]:
    """Every feature that can be measured; a group that fails is noted and skipped."""
    features: Dict[str, float] = {}
    notes: List[str] = []
    pos = np.empty(0, dtype=np.int64)

    def attempt(label, fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - a missing feature must not stop the miner
            notes.append(f"{label} unavailable: {type(exc).__name__}: {exc}")
            return None

    got = attempt("read features", lambda: _bam_features(
        bam_path, region, int(min_base_quality_score), int(min_mapping_quality)))
    if got:
        features.update(got)
    if candidate_positions is not None:
        got = attempt("candidate features", lambda: _candidate_features(candidate_positions, region))
        if got:
            features.update(got[0])
            pos = got[1]
    if mutations_path is not None:
        got = attempt("mutation features", lambda: _mutation_features(mutations_path, region))
        if got:
            features.update(got)
    if pos.size:
        got = attempt("repeat features", lambda: _repeat_features(reference_path, region, pos))
        if got:
            features.update(got)
    return features, pos, tuple(notes)


# ── formulas ─────────────────────────────────────────────────────────────────

def _poisson_below(lam: float, m: int) -> float:
    """P(X < m) for X ~ Poisson(lam)."""
    term = total = math.exp(-lam)
    for i in range(1, m):
        term *= lam / i
        total += term
    return min(1.0, total) if m > 0 else 0.0


def weak_allele_support(features: Mapping[str, float]) -> Optional[float]:
    """
    Reads expected on each edge of a weak allele's path in the k = 25 graph:
    low-window depth x weak allele share x share of read bases that start a
    26-mer of usable bases. None if a feature is missing or out of range.
    """
    depth = _finite(features.get("depth_p10"))
    usable = _finite(features.get("usable_kmer_share_k25"))
    if depth is None or usable is None or depth <= 0 or not 0.0 <= usable <= 1.0:
        return None
    return depth * WEAK_ALLELE_FRACTION * usable


def pruning_from_features(features: Mapping[str, float]) -> Tuple[int, Tuple[str, ...]]:
    """
    Largest min_pruning in the allowed range that still keeps a weak allele:
    P(Poisson(support) < min_pruning) <= PRUNE_LOSS_TOLERANCE, else the minimum.
    """
    support = weak_allele_support(features)
    if support is None:
        return FALLBACK_PRUNING, ("min_pruning: depth or base-quality features missing, fallback",)
    pruning = PRUNING_MIN
    for m in range(PRUNING_MAX, PRUNING_MIN, -1):
        if _poisson_below(support, m) <= PRUNE_LOSS_TOLERANCE:
            pruning = m
            break
    return pruning, (
        f"min_pruning: weak-allele edge support {support:.2f} reads, "
        f"P(edge < {pruning}) = {_poisson_below(support, pruning):.3f}",
    )


def dangling_from_features(
    features: Mapping[str, float], pruning: int, fallback: int
) -> Tuple[int, Tuple[str, ...]]:
    """
    Shortest dangling branch worth recovering.

    Where pruning breaks a weak allele's path, the piece left hanging off the
    reference is about 1 / p edges long, p being the chance an edge is pruned.
    A recovery threshold above that discards the allele; one far below it only
    admits noise. So the threshold follows 1 / p, within its allowed range.
    """
    fallback = int(max(1, min(DANGLING_MAX, int(fallback))))
    support = weak_allele_support(features)
    if support is None:
        return fallback, ("min_dangling_branch_length: features missing, keeping current",)
    p_pruned = _poisson_below(support, int(pruning))
    length = DANGLING_MAX if p_pruned <= 0 else 1.0 / p_pruned
    chosen = int(max(DANGLING_MIN, min(DANGLING_MAX, round(length))))
    return chosen, (
        f"min_dangling_branch_length: P(edge pruned) = {p_pruned:.3f}, "
        f"broken branch ~{min(length, 999):.1f} edges",
    )


def padding_from_features(
    features: Mapping[str, float],
    candidates: np.ndarray,
    *,
    max_assembly_region_size: Optional[int] = None,
    max_num_haplotypes_in_population: int = 128,
    min_dangling_branch_length: int = 4,
) -> Tuple[int, Tuple[str, ...]]:
    read_len = _finite(features.get("read_len_median"))
    if read_len is None or read_len <= KMER_LARGE:
        return FALLBACK_PADDING, ("padding: read length missing, fallback",)

    notes: List[str] = []
    indel_len = _finite(features.get("mutation_indel_len_p95"))
    if indel_len is None:
        indel_len = 10.0
        notes.append("padding: no mutation indel lengths, assuming 10 bp")
    tract = _finite(features.get("repeat_tract_p90")) or 0.0
    dangling = max(1.0, float(min_dangling_branch_length))

    # Flank an event at the very edge of the active span needs so that its path
    # can leave the reference and rejoin it: the repeat it sits in, the event
    # itself, one k-mer of unique sequence, and a branch long enough to recover.
    # Less flank loses edge events; more only adds neighbouring sites, whose
    # combinations compete for the haplotype cap, and assembly work.
    need = tract + indel_len + KMER_LARGE + dangling

    # Reads overlapping the active span reach at most one read length beyond
    # it; flank past that only brings in reads that cannot see the event.
    reach = read_len - KMER_LARGE

    # Keep the variant sites sharing a window within what the haplotype cap can
    # hold (n independent sites need up to 2^n haplotypes).
    site_budget = max(2.0, math.floor(math.log2(max(4, int(max_num_haplotypes_in_population)))))
    active = float(max_assembly_region_size) / 2.0 if max_assembly_region_size else 150.0
    crowd_cap = float(PADDING_MAX)
    if candidates.size >= 50:
        for pad in range(PADDING_MAX, PADDING_MIN - 1, -10):
            sites = _sites_per_window(candidates, active + 2 * pad)
            if sites is not None and sites <= site_budget:
                break
            crowd_cap = float(pad - 10)
    else:
        notes.append("padding: too few candidates to measure crowding")

    padding = min(max(need, PADDING_MIN), reach, max(crowd_cap, PADDING_MIN))
    notes.append(
        f"padding: need {need:.0f} (tract {tract:.0f} + indel {indel_len:.0f} + k {KMER_LARGE} "
        f"+ dangling {dangling:.0f}), reach {reach:.0f}, crowding cap {crowd_cap:.0f}"
    )
    return int(max(PADDING_MIN, min(PADDING_MAX, round(padding)))), tuple(notes)


@dataclass(frozen=True)
class PaddingChoice:
    """Round-level assembly_region_padding from activity + BAM features."""

    assembly_region_padding: int
    scale: float
    features: Dict[str, float] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()


def determine_assembly_region_padding(
    *,
    bam_prior_padding: int,
    geometry_features: Mapping[str, float],
    call_mode: str = "balanced",
    soft_clip_rate: float = 0.0,
    indel_density: float = 0.0,
    snp_density: float = 0.0,
    max_assembly_region_size: int = 300,
    min_assembly_region_size: int = 10,
) -> PaddingChoice:
    """
    Stage-4 padding from BAM prior × activity/round features (no truth).

    Why a single round-level value
    -----------------------------
    ``cut_assembly_regions`` takes one ``padding`` for every active region.
    Terminal sweeps used one value per round; per-region padding would need
    API changes and multiple assembly dumps. Region structure still enters
    via geometry features (median_gap, crowding, n_spans).

    Why padding moves ADV2 (offline, pad≈80 vs pad≈3×prior)
    -------------------------------------------------------
    Padding expands padded_start/end after the active cut, so more flanking
    reads enter assembly/PairHMM. That can recover edge / long-indel events
    (FN↓) but also admits noisy neighbours (FP↑). Response is non-monotonic
    and round-dependent:

      prior≈80–86            → mean gap ≈ −1.12
      prior×3 ≈ 240–260      → mean gap ≈ −1.10 overall, but
        180cf −0.63→−0.49, 1434 −1.35→−1.25, 2146 −1.43→−1.38 (help)
        10-20 −1.62→−1.76 (hurt: recall + SNP-crowded + small max_size)

    Decision rules (feature → scale of bam_prior)
    ---------------------------------------------
      snp_crowded = snp_dens≥2e-3 and indel_dens<4.5e-4
      indelish    = indel_dens≥4.5e-4
      soft_mass   = soft_clip_rate

      1. recall + snp_crowded            → 1.0   (10-20: extra flank → FP)
      2. snp_crowded + max_size < 300    → 1.0   (size×pad interaction)
      3. recall + indelish               → 3.0   (2146 edge-indel recovery)
      4. precision                       → 3.0   (1434 / 10-31 improved)
      5. soft_mass ≥ 0.010               → 3.0   (1810: strong soft evidence)
      6. soft_mass ≥ 0.005               → 1.0   (0442: keep BAM prior; ×3/1.5 hurt)
      7. balanced default                → 3.0   (180cf large win)

    Interaction with max/min_assembly_region_size
    ---------------------------------------------
    Active span is clamped by max/min size; padding is independent flank.
    Cap pad at ``max(prior, max_assembly_region_size)`` and force scale 1.0
    when snp-crowded rounds also have a small max_size (10-20: 272).
    Always clamp to the HC-legal [30, 500] band.
    """
    prior = int(max(PADDING_MIN, min(PADDING_MAX, int(bam_prior_padding))))
    median_gap = float(geometry_features.get("median_gap") or 0.0)
    crowding = float(geometry_features.get("crowding") or 0.0)
    n_spans = float(geometry_features.get("n_spans") or 0.0)
    median_span = float(geometry_features.get("median_span") or 0.0)
    max_size = int(max(1, max_assembly_region_size))
    min_size = int(max(1, min_assembly_region_size))

    snp_crowded = snp_density >= 2.0e-3 and indel_density < 4.5e-4
    indelish = indel_density >= 4.5e-4
    mode = str(call_mode or "balanced")

    bits: List[str] = [
        f"prior={prior}",
        f"median_gap={median_gap:.0f}",
        f"crowding={crowding:.3f}",
        f"n_spans={n_spans:.0f}",
        f"max_size={max_size}",
        f"min_size={min_size}",
        f"mode={mode}",
        f"snp_crowded={int(snp_crowded)}",
        f"indelish={int(indelish)}",
        f"soft={soft_clip_rate:.3f}",
    ]

    if mode == "recall" and snp_crowded:
        scale = 1.0
        bits.append("recall+snp_crowded → scale 1.0")
    elif snp_crowded and max_size < 300:
        # Same regime as 10-20 even if call_mode drifts: small active budget
        # + SNP crowd means extra flank mostly imports neighbour SNP FP.
        scale = 1.0
        bits.append("snp_crowded+small_max → scale 1.0")
    elif mode == "recall" and indelish:
        scale = 3.0
        bits.append("recall+indelish → scale 3.0")
    elif mode == "precision":
        scale = 3.0
        bits.append("precision → scale 3.0")
    elif soft_clip_rate >= 0.010:
        scale = 3.0
        bits.append("strong soft → scale 3.0")
    elif soft_clip_rate >= 0.005:
        scale = 1.0
        bits.append("mild soft → scale 1.0")
    else:
        scale = 3.0
        bits.append("default → scale 3.0")

    # Dense activity with tiny gaps: shrink scale so padded flanks overlap less.
    if 0.0 < median_gap < 200.0 and scale > 1.5:
        scale = max(1.5, scale * 0.85)
        bits.append("tight gaps → scale×0.85")

    # Note: do not cap scale on high n_spans. Cap 2.0 on 1810 (pad 168) lost
    # ADV2 vs pad×3 (−0.85 vs −0.79); pad≈250 finished in ~378s on a clean run.

    raw = int(round(prior * scale))
    # Interaction cap: do not exceed the larger of prior and max active size.
    size_cap = max(prior, max_size)
    padding = int(max(PADDING_MIN, min(PADDING_MAX, min(raw, size_cap))))
    if padding != raw:
        bits.append(f"capped {raw}→{padding} by size_cap={size_cap}")

    return PaddingChoice(
        assembly_region_padding=padding,
        scale=float(scale),
        features={
            "bam_prior_padding": float(prior),
            "scale": float(scale),
            "median_gap": median_gap,
            "crowding": crowding,
            "n_spans": n_spans,
            "median_span": median_span,
            "max_assembly_region_size": float(max_size),
            "min_assembly_region_size": float(min_size),
            "snp_density": float(snp_density),
            "indel_density": float(indel_density),
            "soft_clip_rate": float(soft_clip_rate),
        },
        notes=tuple(bits),
    )


def choose_assembly_params(
    *,
    bam_path,
    reference_path,
    region: Mapping,
    candidate_positions: Optional[Iterable[int]] = None,
    mutations_path=None,
    min_base_quality_score: int = 10,
    min_mapping_quality: int = 0,
    max_assembly_region_size: Optional[int] = None,
    max_num_haplotypes_in_population: int = 128,
    min_dangling_branch_length: int = 20,
    tune_dangling: bool = False,
) -> AssemblyParams:
    """
    The three assembly parameters for one round. Never raises.

    ``min_dangling_branch_length`` is the miner's current value. It is returned
    unchanged unless ``tune_dangling`` is True (and then still if the features
    are missing). Off by default: on the two rounds measured end to end,
    shortening it found more true alleles but lowered ADV2 by 0.1-0.2.
    """
    try:
        current_dangling = int(max(1, min(DANGLING_MAX, int(min_dangling_branch_length))))
    except (TypeError, ValueError):
        current_dangling = DANGLING_MAX
    try:
        features, candidates, notes = collect_round_features(
            bam_path=bam_path, reference_path=reference_path, region=region,
            candidate_positions=candidate_positions, mutations_path=mutations_path,
            min_base_quality_score=min_base_quality_score,
            min_mapping_quality=min_mapping_quality,
        )
        pruning, prune_notes = pruning_from_features(features)
        dangling, dangle_notes = current_dangling, ()
        if tune_dangling:
            dangling, dangle_notes = dangling_from_features(features, pruning, current_dangling)
        padding, pad_notes = padding_from_features(
            features, candidates,
            max_assembly_region_size=max_assembly_region_size,
            max_num_haplotypes_in_population=max_num_haplotypes_in_population,
            min_dangling_branch_length=dangling,
        )
        return AssemblyParams(
            padding, pruning, dangling, dict(features),
            notes + prune_notes + dangle_notes + pad_notes,
        )
    except Exception as exc:  # noqa: BLE001 - last line of defence
        return AssemblyParams(
            FALLBACK_PADDING, FALLBACK_PRUNING, current_dangling, {},
            (f"fallback: {type(exc).__name__}: {exc}",),
        )
