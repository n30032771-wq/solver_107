"""
Staged, truth-free joint parameter selection for the SN107 miner.

Stage 1 (this module — early stack)
-----------------------------------
Before BAM filter / clip:
  Features : quality entropy, soft-clip rate, snp/indel density, depth, mean MAPQ
  Decides  : min_mapping_quality_score, max_reads_per_alignment_start,
             dont_use_soft_clipped_bases, provisional min_base_quality_score

Stage 5 (this module — per-region assembly)
-------------------------------------------
After active regions are cut:
  Features : per-region active/padded size, mean activity, overlapping candidates,
             round soft-clip / indel / depth hints, call_mode
  Decides  : min_pruning, min_dangling_branch_length,
             recover_all_dangling_branches, max_num_haplotypes_in_population
             (and a provisional base_quality_score_threshold hint)
  Why per-region: one global prune/dangle/recover/maxhap cannot fit every span;
  the assembly API takes one knob set per call, so regions are grouped by the
  chosen stack and assembled in batches, then merged in genomic order.

No truth or mutation file is read here.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pysam

_SKIP = 0x4 | 0x100 | 0x200 | 0x400 | 0x800
_WINDOWS = 800
_WINDOW = 2000
_BASE_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _BASE_CODE[_b] = _i
    _BASE_CODE[_b + 32] = _i

BINNED_ENTROPY = 1.0
SOFT_RICH_RATE = 0.005

# Allowed / safe bands used by the choosers.
MAPQ_MIN, MAPQ_MAX = 20, 60
MRPAS_MIN, MRPAS_MAX = 1, 5
MBQ_MIN, MBQ_MAX = 10, 30
PRUNE_MIN, PRUNE_MAX = 2, 4
DANGLE_MIN, DANGLE_MAX = 4, 20
MAXHAP_MIN, MAXHAP_MAX = 32, 64  # 128 first-pass over-called on recall spot
BQS_MIN, BQS_MAX = 10, 50


# ── data structures ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EarlyRecipe:
    """Stage-1 joint stack applied before BAM filter / soft-clip."""

    name: str
    min_mapping_quality_score: int
    max_reads_per_alignment_start: int
    dont_use_soft_clipped_bases: bool
    min_base_quality_score: int  # provisional; Stage-1b may revise from filtered BAM


@dataclass(frozen=True)
class JointRecipe:
    """
    Backward-compatible round-level recipe (early + default assembly).

    Assembly fields are the round default; per-region chooser overrides them.
    """

    name: str
    dont_use_soft_clipped_bases: bool
    max_reads_per_alignment_start: int
    min_pruning: int
    min_dangling_branch_length: int
    recover_all_dangling_branches: bool
    max_num_haplotypes_in_population: int
    min_mapping_quality_score: int = 40
    min_base_quality_score: int = 30


@dataclass(frozen=True)
class RegionAssemblyParams:
    """Four assembly knobs (+ BQS hint) for one active region."""

    min_pruning: int
    min_dangling_branch_length: int
    recover_all_dangling_branches: bool
    max_num_haplotypes_in_population: int
    base_quality_score_threshold: int
    recipe_name: str


@dataclass
class RoundFeatures:
    quality_entropy: float = 0.0
    soft_clip_rate: float = 0.0
    indel_density: float = 0.0
    snp_density: float = 0.0
    median_depth: float = 0.0
    mean_mapq: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class RegionFeatures:
    index: int
    active_size: int
    padded_size: int
    mean_activity: float
    n_candidates: int
    candidate_density: float
    gap_to_prev: int
    soft_clip_rate: float
    indel_density: float
    median_depth: float
    notes: List[str] = field(default_factory=list)


@dataclass
class EarlyChoice:
    recipe: EarlyRecipe
    features: RoundFeatures
    scores: Dict[str, float]
    note: str


@dataclass
class JointChoice:
    """Legacy wrapper: early recipe + round-default assembly fields."""

    recipe: JointRecipe
    features: RoundFeatures
    scores: Dict[str, float]
    note: str


@dataclass
class PerRegionAssemblyChoice:
    params: List[RegionAssemblyParams]
    features: List[RegionFeatures]
    group_counts: Dict[str, int]
    note: str

    @property
    def dominant(self) -> RegionAssemblyParams:
        if not self.params:
            return RegionAssemblyParams(2, 20, False, 50, 20, "default")
        counts = Counter(p.recipe_name for p in self.params)
        name = counts.most_common(1)[0][0]
        for p in self.params:
            if p.recipe_name == name:
                return p
        return self.params[0]


# Offline-validated early stacks. MAPQ is tuned but defaults to 60: these BAMs
# already show mean MAPQ≈60, and lowering the floor admits multi-maps that
# inflate FP (0442 MAPQ=20 cost ~0.67 ADV2 vs MAPQ=60). Only ease MAPQ when
# mean_mapq itself is low (see _score_early_recipe / post-clamp).
EARLY_RECIPES: Tuple[EarlyRecipe, ...] = (
    EarlyRecipe("full_default", 60, 3, True, 30),
    EarlyRecipe("deep_sensitive", 60, 5, True, 30),
    EarlyRecipe("full_crowded", 40, 3, True, 30),
    EarlyRecipe("full_indel", 40, 5, True, 30),
    # Binned + keep soft clips when soft-clip mass is real.
    EarlyRecipe("binned_soft", 60, 3, False, 10),
    # Binned + drop soft clips when soft-clip mass is thin.
    EarlyRecipe("binned_drop", 40, 3, True, 10),
)

# Legacy menu kept for score diagnostics / choose_joint_stack compatibility.
RECIPES: Tuple[JointRecipe, ...] = (
    JointRecipe("full_default", True, 3, 2, 20, False, 50, 40, 30),
    JointRecipe("full_indel", True, 3, 2, 20, False, 64, 30, 30),
    JointRecipe("full_crowded", True, 3, 2, 20, False, 32, 50, 30),
    JointRecipe("binned_soft", False, 3, 2, 20, False, 64, 20, 10),
    JointRecipe("binned_drop", True, 3, 2, 20, False, 50, 30, 10),
    JointRecipe("deep_sensitive", True, 2, 2, 20, False, 64, 30, 30),
)


# ── BAM probe ────────────────────────────────────────────────────────────────


def probe_round_features(
    bam_path,
    reference_path,
    region: dict,
    *,
    n_windows: int = _WINDOWS,
    window: int = _WINDOW,
) -> RoundFeatures:
    """Light BAM/reference sample used before filtering (no truth)."""
    chrom = str(region["chr"])
    start0 = int(region["start"]) - 1
    end = int(region["end"])
    length = max(1, end - start0)
    n_windows = max(1, min(n_windows, length // window))
    step = length / n_windows

    qual = np.zeros(256, dtype=np.int64)
    depth_hist = np.zeros(201, dtype=np.int64)
    mapq_sum = mapq_n = 0
    soft_bases = aligned_bases = 0
    indel_sites = snp_sites = positions = 0

    with pysam.AlignmentFile(str(bam_path), "rb") as bam, pysam.FastaFile(str(reference_path)) as fasta:
        for w in range(n_windows):
            ws = start0 + int(w * step + max(0.0, (step - window) / 2))
            we = min(ws + window, end)
            size = we - ws
            if size <= 0:
                continue
            ref = _BASE_CODE[np.frombuffer(fasta.fetch(chrom, ws, we).encode("latin-1"), dtype=np.uint8)]
            pos_parts: List[np.ndarray] = []
            code_parts: List[np.ndarray] = []
            qual_parts: List[np.ndarray] = []
            gap_anchors: List[int] = []
            for read in bam.fetch(chrom, ws, we):
                cigar = read.cigartuples
                if read.flag & _SKIP or cigar is None:
                    continue
                seq, quals = read.query_sequence, read.query_qualities
                if seq is None or quals is None:
                    continue
                mapq_sum += int(read.mapping_quality)
                mapq_n += 1
                codes = _BASE_CODE[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
                qarr = np.frombuffer(quals, dtype=np.uint8)
                rpos, qpos = int(read.reference_start), 0
                for op, ln in cigar:
                    if op in (0, 7, 8):
                        lo, hi = max(rpos, ws), min(rpos + ln, we)
                        if hi > lo:
                            off = qpos + lo - rpos
                            pos_parts.append(np.arange(lo - ws, hi - ws))
                            code_parts.append(codes[off:off + hi - lo])
                            qual_parts.append(qarr[off:off + hi - lo])
                            aligned_bases += hi - lo
                        rpos += ln
                        qpos += ln
                    elif op in (1, 2):
                        if ws <= rpos - 1 < we:
                            gap_anchors.append(rpos - 1 - ws)
                        if op == 1:
                            qpos += ln
                        else:
                            rpos += ln
                    elif op == 3:
                        rpos += ln
                    elif op == 4:
                        soft_bases += ln
                        qpos += ln
            positions += size
            if not pos_parts:
                depth_hist[0] += size
                continue
            pos = np.concatenate(pos_parts)
            code = np.concatenate(code_parts)
            qv = np.concatenate(qual_parts)
            known = (code < 4) & (ref[pos] < 4)
            pos, code, qv = pos[known], code[known], qv[known]
            depth = np.bincount(pos, minlength=size)
            is_ref = code == ref[pos]
            alt = np.bincount(pos[~is_ref] * 4 + code[~is_ref], minlength=size * 4).reshape(size, 4)
            top = alt.max(axis=1)
            gap = np.bincount(np.asarray(gap_anchors, dtype=np.int64), minlength=size)
            floor = np.maximum(2, np.ceil(0.2 * depth))
            snp_like = top >= floor
            indel_like = gap >= floor
            clean = ~(snp_like | indel_like)[pos]
            qual += np.bincount(qv[clean], minlength=256)
            depth_hist += np.bincount(np.minimum(depth, 200), minlength=201)
            snp_sites += int((snp_like & (top >= 3)).sum())
            indel_sites += int((indel_like & (gap >= 3)).sum())

    total_q = float(qual.sum())
    if total_q > 0:
        p = qual[qual > 0] / total_q
        entropy = float(-(p * np.log2(p)).sum())
    else:
        entropy = 0.0
    depths = np.repeat(np.arange(len(depth_hist)), depth_hist.astype(np.int64))
    med_depth = float(np.median(depths)) if depths.size else 0.0
    soft_rate = soft_bases / max(1, soft_bases + aligned_bases)
    return RoundFeatures(
        quality_entropy=entropy,
        soft_clip_rate=soft_rate,
        indel_density=(indel_sites / max(1, positions)),
        snp_density=(snp_sites / max(1, positions)),
        median_depth=med_depth,
        mean_mapq=(mapq_sum / max(1, mapq_n)),
        notes=[
            f"entropy {entropy:.2f}",
            f"soft-clip rate {soft_rate:.3f}",
            f"indel density {indel_sites / max(1, positions):.2e}",
            f"snp density {snp_sites / max(1, positions):.2e}",
            f"median depth {med_depth:.0f}",
            f"mean MAPQ {mapq_sum / max(1, mapq_n):.1f}",
        ],
    )


# ── Stage 1: early stack ─────────────────────────────────────────────────────


def _score_early_recipe(recipe: EarlyRecipe, feat: RoundFeatures) -> float:
    """
    Expected-ADV2 proxy for one early stack.

    Soft-clip × quality regime remains the dominant interaction (offline
    real-GATK + python sweeps). MAPQ trades sensitivity vs multi-map FP:
    binned rounds want MAPQ≈20; SNP-crowded full-range prefer higher MAPQ.
    """
    binned = feat.quality_entropy < BINNED_ENTROPY
    soft_rich = feat.soft_clip_rate >= SOFT_RICH_RATE
    snp_crowded = (not binned) and feat.snp_density >= 2.0e-3 and feat.indel_density < 4.5e-4
    indel_heavy = (not binned) and feat.indel_density >= 4.5e-4
    score = 0.0

    # Soft-clip policy × quality regime × soft-clip mass.
    if binned and soft_rich and not recipe.dont_use_soft_clipped_bases:
        score += 1.50
    elif binned and (not soft_rich) and recipe.dont_use_soft_clipped_bases:
        score += 1.20
    elif binned and soft_rich and recipe.dont_use_soft_clipped_bases:
        score -= 0.30
    elif binned and (not soft_rich) and not recipe.dont_use_soft_clipped_bases:
        score -= 0.60
    elif (not binned) and recipe.dont_use_soft_clipped_bases:
        score += 0.70
    else:
        score -= 0.80

    # MAPQ × mean_mapq. Prefer 60 when reads are already uniquely mapped;
    # only reward a lower floor when the BAM's own mean MAPQ is weak.
    if feat.mean_mapq >= 55 and recipe.min_mapping_quality_score >= 60:
        score += 0.50
    elif feat.mean_mapq < 45 and recipe.min_mapping_quality_score <= 30:
        score += 0.40
    elif feat.mean_mapq < 55 and 35 <= recipe.min_mapping_quality_score <= 45:
        score += 0.25
    if feat.mean_mapq >= 55 and recipe.min_mapping_quality_score <= 40:
        score -= 0.60  # admitting multi-maps on high-MAPQ BAMs hurts ADV2

    # Prefer named regime recipe.
    if binned and recipe.name.startswith("binned"):
        score += 0.30
    if (not binned) and recipe.name.startswith("full"):
        score += 0.15
    # Prefer full_default over full_indel when both fit: Stage-1b precision
    # caps maxhap anyway, and full_indel's maxhap_in=64 path was a no-op that
    # only changed logging. Keep a small indel tip without overpowering default.
    if indel_heavy and recipe.name == "full_default":
        score += 0.15
    if indel_heavy and recipe.name == "full_indel":
        score += 0.10
    if snp_crowded and recipe.name == "full_crowded":
        score += 0.20

    # MRPAS × depth.
    if feat.median_depth >= 30 and recipe.max_reads_per_alignment_start <= 2:
        score += 0.20
    if feat.median_depth < 22 and recipe.max_reads_per_alignment_start <= 2:
        score -= 0.35

    # Provisional MBQ: binned BAMs need the low floor (CONSERVATIVE path).
    if binned and recipe.min_base_quality_score <= 10:
        score += 0.25
    if (not binned) and recipe.min_base_quality_score >= 25:
        score += 0.15

    return score


def choose_early_stack(
    bam_path,
    reference_path,
    region: dict,
) -> EarlyChoice:
    """Stage 1: pick MAPQ / MRPAS / soft-clip / provisional MBQ from a BAM probe."""
    feat = probe_round_features(bam_path, reference_path, region)
    scores = {r.name: _score_early_recipe(r, feat) for r in EARLY_RECIPES}
    best = max(EARLY_RECIPES, key=lambda r: scores[r.name])
    # Feature → MAPQ override (explicit): ease only when mean MAPQ is weak.
    mapq = int(best.min_mapping_quality_score)
    if feat.mean_mapq >= 55:
        mapq = 60
    elif feat.mean_mapq < 45:
        mapq = 30
    else:
        mapq = 40
    best = EarlyRecipe(
        name=best.name,
        min_mapping_quality_score=int(max(MAPQ_MIN, min(MAPQ_MAX, mapq))),
        max_reads_per_alignment_start=int(
            max(MRPAS_MIN, min(MRPAS_MAX, best.max_reads_per_alignment_start))
        ),
        dont_use_soft_clipped_bases=bool(best.dont_use_soft_clipped_bases),
        min_base_quality_score=int(
            max(MBQ_MIN, min(MBQ_MAX, best.min_base_quality_score))
        ),
    )
    note = (
        f"early stack {best.name} (score {scores[best.name]:+.2f}); "
        f"MAPQ={best.min_mapping_quality_score} MRPAS={best.max_reads_per_alignment_start} "
        f"nosc={best.dont_use_soft_clipped_bases} mbq0={best.min_base_quality_score}; "
        + ", ".join(feat.notes)
        + "; menu "
        + ", ".join(f"{n}={scores[n]:+.2f}" for n in sorted(scores, key=scores.get, reverse=True))
    )
    return EarlyChoice(recipe=best, features=feat, scores=scores, note=note)


def choose_joint_stack(
    bam_path,
    reference_path,
    region: dict,
) -> JointChoice:
    """
    Compatibility wrapper: Stage-1 early stack + round-default assembly knobs.

    Prefer ``choose_early_stack`` + ``choose_per_region_assembly_params`` in the
    miner. Assembly fields here are defaults only; the per-region chooser
    overrides them after active regions exist.
    """
    early = choose_early_stack(bam_path, reference_path, region)
    feat = early.features
    binned = feat.quality_entropy < BINNED_ENTROPY
    soft_rich = feat.soft_clip_rate >= SOFT_RICH_RATE
    snp_crowded = (not binned) and feat.snp_density >= 2.0e-3 and feat.indel_density < 4.5e-4
    indel_heavy = (not binned) and feat.indel_density >= 4.5e-4

    if binned and soft_rich:
        maxhap, name = 64, "binned_soft"
    elif binned:
        maxhap, name = 50, "binned_drop"
    elif snp_crowded:
        maxhap, name = 32, "full_crowded"
    elif indel_heavy:
        maxhap, name = 64, "full_indel"
    elif feat.median_depth >= 30:
        maxhap, name = 64, "deep_sensitive"
    else:
        maxhap, name = 50, "full_default"

    recipe = JointRecipe(
        name=name,
        dont_use_soft_clipped_bases=early.recipe.dont_use_soft_clipped_bases,
        max_reads_per_alignment_start=early.recipe.max_reads_per_alignment_start,
        min_pruning=2,
        min_dangling_branch_length=20,
        recover_all_dangling_branches=False,
        max_num_haplotypes_in_population=maxhap,
        min_mapping_quality_score=early.recipe.min_mapping_quality_score,
        min_base_quality_score=early.recipe.min_base_quality_score,
    )
    return JointChoice(
        recipe=recipe,
        features=feat,
        scores=early.scores,
        note=early.note + f"; assembly_default maxhap={maxhap}",
    )


# ── Stage 5: per-region assembly knobs ───────────────────────────────────────


def _activity_spans(
    active_probs: Sequence[Tuple[int, float]],
    threshold: float,
) -> List[Tuple[int, int, float]]:
    """Merge positions above threshold into (start, end_exclusive, mean_prob)."""
    spans: List[Tuple[int, int, float]] = []
    cur_s = cur_e = None
    prob_sum = 0.0
    n = 0
    bf = -1
    for pos, prob in active_probs:
        if prob < threshold:
            continue
        if cur_s is None or bf + 1 != pos:
            if cur_s is not None:
                spans.append((cur_s, cur_e, prob_sum / max(1, n)))
            cur_s, cur_e = pos, pos + 1
            prob_sum, n = float(prob), 1
        else:
            cur_e = pos + 1
            prob_sum += float(prob)
            n += 1
        bf = pos
    if cur_s is not None:
        spans.append((cur_s, cur_e, prob_sum / max(1, n)))
    return spans


def choose_assembly_region_geometry(
    active_probs: Sequence[Tuple[int, float]],
    threshold: float,
    *,
    candidate_positions: Optional[Sequence[int]] = None,
    call_mode: str = "balanced",
    region_length: int = 1,
) -> Dict[str, object]:
    """
    Stage 4 — assembly-region geometry from activity-span features.

    Replaces ``get_region_and_padding`` with explicit feature → param rules:

      max_assembly_region_size
        ← clamp(max_span+1, 100..950); recall widens +10%, precision narrows −5%
      min_assembly_region_size
        ← clamp(min_span-1, 10..295); dense candidate rounds raise the floor
      assembly_region_padding
        ← 0.5*median_span + 0.25*min(median_gap, 200), then:
          · candidate crowding (sites / median_span) > 3 → +25% padding
          · sparse gaps (median_gap > 2*median_span) → −15% padding
          · recall → +10%; precision → −10%
          · clamp to [30, 500]
    """
    spans = _activity_spans(active_probs, threshold)
    if not spans:
        return {
            "max_assembly_region_size": 100,
            "min_assembly_region_size": 10,
            "assembly_region_padding": 100,
            "features": {"n_spans": 0},
            "notes": ("geometry: no active spans → HC-like defaults",),
        }

    lengths = [e - s for s, e, _ in spans]
    max_span = max(lengths)
    min_span = min(lengths)
    lengths_sorted = sorted(lengths)
    mid = len(lengths_sorted) // 2
    median_span = (
        lengths_sorted[mid]
        if len(lengths_sorted) % 2
        else (lengths_sorted[mid - 1] + lengths_sorted[mid]) / 2.0
    )
    gaps = [
        spans[i][0] - spans[i - 1][1]
        for i in range(1, len(spans))
        if spans[i][0] > spans[i - 1][1]
    ]
    if gaps:
        gaps_sorted = sorted(gaps)
        gmid = len(gaps_sorted) // 2
        median_gap = (
            gaps_sorted[gmid]
            if len(gaps_sorted) % 2
            else (gaps_sorted[gmid - 1] + gaps_sorted[gmid]) / 2.0
        )
    else:
        median_gap = float(median_span)

    # Candidates overlapping any span (0-based candidates vs 1-based probs).
    n_cand = 0
    if candidate_positions:
        # probs keys in this codebase are 1-based positions.
        cand = np.fromiter((int(p) for p in candidate_positions), dtype=np.int64)
        # Treat candidates as 0-based; compare to span starts that are 1-based.
        for s, e, _ in spans:
            # convert span to 0-based half-open
            s0, e0 = s - 1, e - 1
            n_cand += int(np.sum((cand >= s0) & (cand < e0)))
    cand_per_span = n_cand / max(1, len(spans))
    crowding = cand_per_span / max(1.0, float(median_span))

    max_size = max(min(max_span + 1, 950), 100)
    min_size = max(min(min_span - 1, 295), 10)
    # Activity spans are often 1–3 bp after thresholding; padding must track the
    # event neighbourhood (gap + a workable floor), not the raw median span.
    span_for_pad = max(float(median_span), 40.0)
    padding = int(round(0.5 * span_for_pad + 0.25 * min(median_gap, 200.0)))

    notes: List[str] = [
        f"n_spans={len(spans)}",
        f"median_span={median_span:.0f}",
        f"median_gap={median_gap:.0f}",
        f"cand_per_span={cand_per_span:.2f}",
        f"crowding={crowding:.3f}",
    ]

    # call_mode padding/size multipliers are deferred to the BAM prior path;
    # applying them here shifted max_size (1434 513→487) without helping ADV2.
    if crowding > 3.0:
        padding = int(round(padding * 1.25))
        min_size = max(min_size, 50)
        notes.append("crowded candidates → +25% padding, min_size≥50")
    elif median_gap > 2.0 * max(median_span, 1.0):
        notes.append("sparse gaps (padding left to BAM prior)")

    # Dense candidate rate: only a mild min-size nudge. Forcing ≥80 changed
    # region cuts vs baseline get_region_and_padding and hurt 1434/1810-class
    # rounds; keep the observed min_span clamp instead.
    region_length = max(1, int(region_length))
    if candidate_positions is not None:
        cand_dens = len(candidate_positions) / region_length
        if cand_dens > 4.0e-3:
            min_size = max(min_size, 50)
            notes.append("very dense cand_dens → min_size≥50")

    # Floor: tiny activity spans still need workable flank; stay near the
    # assembly_tuning prior (~80).
    if median_span < 20:
        padding = max(padding, 80)
        notes.append("tiny spans → padding≥80")
    padding = max(30, min(500, padding))
    return {
        "max_assembly_region_size": int(max_size),
        "min_assembly_region_size": int(min_size),
        "assembly_region_padding": int(padding),
        "features": {
            "n_spans": float(len(spans)),
            "median_span": float(median_span),
            "median_gap": float(median_gap),
            "cand_per_span": float(cand_per_span),
            "crowding": float(crowding),
        },
        "notes": tuple(notes),
    }


def _count_candidates_in_span(
    cand_pos: np.ndarray,
    active_start: int,
    active_end: int,
) -> int:
    """active_start/end are 1-based inclusive; candidates are 0-based."""
    if cand_pos.size == 0:
        return 0
    s0, e0 = int(active_start) - 1, int(active_end)  # end exclusive in 0-based
    return int(np.searchsorted(cand_pos, e0) - np.searchsorted(cand_pos, s0))


def _mean_activity_in_span(
    probs_map: Mapping[int, float],
    active_start: int,
    active_end: int,
) -> float:
    total = 0.0
    n = 0
    # Sample up to 64 positions across the span for speed.
    span = max(1, int(active_end) - int(active_start) + 1)
    step = max(1, span // 64)
    for pos in range(int(active_start), int(active_end) + 1, step):
        total += float(probs_map.get(pos, 0.0))
        n += 1
    return total / max(1, n)


def _pick_region_stack(
    feat: RegionFeatures,
    *,
    call_mode: str,
    provisional_bqs: int,
    round_maxhap_floor: int,
    round_maxhap_ceil: int,
) -> RegionAssemblyParams:
    """
    Explicit feature → assembly-stack rules (truth-free).

    recover=True is never selected: offline it lowered ADV2 (−0.17 on 1434).
    prune stays at 2 (prune>2 costs ADV2). dangle stays ≥20 except we keep 20
    always after recover=False path was locked.

    Stacks:
      sensitive — large / high-activity / candidate-rich / recall → maxhap 64
      crowded   — short SNP-like spans on precision/crowded rounds → maxhap 32
      default   — otherwise maxhap 50
    recover=True is never selected: offline + spot Stage-5b both lowered ADV2.
    """
    prune = 2
    dangle = 20
    recover = False
    bqs = int(max(BQS_MIN, min(BQS_MAX, provisional_bqs)))
    name = "default"
    maxhap = 50

    large = feat.active_size >= 120 or feat.padded_size >= 400
    hot = feat.mean_activity >= 0.15
    cand_rich = feat.n_candidates >= 3 or feat.candidate_density >= 0.02
    indelish = feat.indel_density >= 4.0e-4
    shallow = feat.median_depth > 0 and feat.median_depth < 18
    # Tiny 1–3 bp activity spans are normal; do NOT map them all to maxhap=32.
    # "crowded" is for precision mode or truly candidate-packed short spans.
    packed = feat.active_size <= 60 and feat.n_candidates >= 4

    soft_rich = feat.soft_clip_rate >= SOFT_RICH_RATE
    if call_mode == "recall" or (large and hot and cand_rich) or (indelish and cand_rich):
        maxhap = 64
        name = "sensitive"
        if shallow:
            bqs = min(bqs, 18)
    elif call_mode == "precision":
        # Single precision stack at the round ceil (usually 40). Splitting
        # into maxhap 40 + 32 dual batches drifted 1434 vs baseline.
        maxhap = 40
        name = "crowded"
        bqs = max(bqs, 22)
    elif packed:
        maxhap = 32
        name = "crowded"
        bqs = max(bqs, 22)
    elif soft_rich:
        # Soft-clip-kept / binned_soft rounds: match the old joint maxhap=64
        # default so we do not split into a maxhap-50 majority + maxhap-64
        # minority (0442 dual-batch cost ADV2 vs single maxhap=64).
        maxhap = 64
        name = "sensitive"
    else:
        maxhap = 50
        name = "default"

    maxhap = int(max(round_maxhap_floor, min(round_maxhap_ceil, maxhap)))
    maxhap = int(max(MAXHAP_MIN, min(MAXHAP_MAX, maxhap)))
    prune = int(max(PRUNE_MIN, min(PRUNE_MAX, prune)))
    dangle = int(max(DANGLE_MIN, min(DANGLE_MAX, dangle)))
    return RegionAssemblyParams(
        min_pruning=prune,
        min_dangling_branch_length=dangle,
        recover_all_dangling_branches=recover,
        max_num_haplotypes_in_population=maxhap,
        base_quality_score_threshold=bqs,
        recipe_name=name,
    )


def choose_per_region_assembly_params(
    active_regions: Sequence,
    *,
    probs_map: Mapping[int, float],
    candidate_positions: Sequence[int],
    round_features: RoundFeatures,
    call_mode: str = "balanced",
    provisional_bqs: int = 20,
    round_maxhap_floor: int = 32,
    round_maxhap_ceil: int = 64,
) -> PerRegionAssemblyChoice:
    """
    Stage 5 — per active region: prune / dangle / recover / maxhap (+ BQS hint).

    Features are taken from the cut regions + activity map + candidate overlap
    and the round-level BAM probe (soft-clip / indel / depth). No truth.
    """
    cand = np.unique(np.fromiter((int(p) for p in candidate_positions), dtype=np.int64))
    cand.sort()
    feats: List[RegionFeatures] = []
    params: List[RegionAssemblyParams] = []
    prev_end = None
    for i, reg in enumerate(active_regions):
        a0 = int(getattr(reg, "active_start"))
        a1 = int(getattr(reg, "active_end"))
        p0 = int(getattr(reg, "padded_start"))
        p1 = int(getattr(reg, "padded_end"))
        active_size = max(1, a1 - a0 + 1)
        padded_size = max(1, p1 - p0 + 1)
        n_cand = _count_candidates_in_span(cand, a0, a1)
        gap = 0 if prev_end is None else max(0, a0 - prev_end - 1)
        prev_end = a1
        rf = RegionFeatures(
            index=i,
            active_size=active_size,
            padded_size=padded_size,
            mean_activity=_mean_activity_in_span(probs_map, a0, a1),
            n_candidates=n_cand,
            candidate_density=n_cand / float(active_size),
            gap_to_prev=gap,
            soft_clip_rate=float(round_features.soft_clip_rate),
            indel_density=float(round_features.indel_density),
            median_depth=float(round_features.median_depth),
        )
        rp = _pick_region_stack(
            rf,
            call_mode=call_mode,
            provisional_bqs=provisional_bqs,
            round_maxhap_floor=round_maxhap_floor,
            round_maxhap_ceil=round_maxhap_ceil,
        )
        rf.notes = [rp.recipe_name]
        feats.append(rf)
        params.append(rp)

    counts = Counter(p.recipe_name for p in params)
    note = (
        f"per-region assembly stacks: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        + f" over {len(params)} regions; call_mode={call_mode}"
    )
    return PerRegionAssemblyChoice(
        params=params,
        features=feats,
        group_counts=dict(counts),
        note=note,
    )


def assembly_param_key(p: RegionAssemblyParams) -> Tuple[int, int, bool, int]:
    """Grouping key for batched ``check_haplotypes_per_region`` calls."""
    return (
        int(p.min_pruning),
        int(p.min_dangling_branch_length),
        bool(p.recover_all_dangling_branches),
        int(p.max_num_haplotypes_in_population),
    )
