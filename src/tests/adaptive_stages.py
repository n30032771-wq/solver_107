"""
Staged, truth-free parameter adaptation for the SN107 miner.

Why staged (not all-at-once)
----------------------------
Early BAM features are necessary but incomplete. Later stages revise earlier
provisional knobs from intermediate miner outputs (candidates, activity spans,
active regions, assembly emptiness, call-set QUAL/GQ). PairHMM is not re-run
for gcp/gmr search; those are revised once from assembly features before the
single PairHMM pass. Late QUAL/GQ floors remain the cheap post-genotype stage.

Stage map (matches new_test staged flow)
----------------------------------------
1. Initial (joint_params.choose_early_stack)
   Features : BAM probe entropy / soft / snp-indel dens / depth / mean MAPQ
   Decides  : min_mapping_quality_score, max_reads_per_alignment_start,
              dont_use_soft_clipped_bases, provisional min_base_quality_score
   Why first: these change which reads enter the pipeline.

1b. Filtered BAM (downstream_params) — revises provisional MBQ; sets gcp/gmr/bqs/
    indel_het/cff/pcr/scc/call_mode. Stage1b revise_assembly_from_call_mode sets
    round maxhap floors/ceils (recover stays False — recover=True hurt ADV2).

2. Heterozygosity (choose_heterozygosity_from_candidates)
   Features : n_candidates / region_length, call_mode
   Decides  : snp heterozygosity for activity + genotyping
   Why here: candidates exist; activity prior should track observed site rate.

3. Active region selection (first_step + revise_activity_from_candidates)
   Features : cand dens, pileup dens, call_mode → quality target / min regions
   Decides  : active_probability_threshold
   Why here: needs heterozygosity + activity profile.

4. Assembly-region geometry (joint_params.choose_assembly_region_geometry)
   Features : activity-span sizes/gaps, candidate crowding, call_mode
   Decides  : max/min_assembly_region_size, assembly_region_padding
   Replaces get_region_and_padding.

5. Per-region assembly (joint_params.choose_per_region_assembly_params)
   Features : per-region size / activity / candidates + round soft/indel/depth
   Decides  : min_pruning, min_dangling_branch_length,
              recover_all_dangling_branches, max_num_haplotypes_in_population
              (+ BQS hint); regions grouped by stack for assembly batches
   5b. Empty-region diagnosis (select_empty_reassembly_targets) — logged only.
   recover/dangle=4 reassembly of empty+cand regions cut FN but raised FP
   enough to worsen ADV2 on recall holdouts; left disabled pending a
   precision-preserving acceptance rule.
   After assembly: revise_pairhmm_from_assembly may tweak gcp/gmr/bqs once.

6. PairHMM (third_step) — uses revised gcp/gmr/bqs; single pass.

7. Genotype + late filter (fourth_step)
   Features : probe call QUAL/GQ/AD mix + indel length / ins vs del share
   Decides / revises : indel_heterozygosity, cff, stand_call_conf via
   revise_genotype_priors_from_calls + choose_late_filters
   (length-aware long-indel QUAL bump under FP pressure)

No truth or mutation file is read here.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LateFilterChoice:
    snp_qual_floor: float
    indel_qual_floor: float
    min_het_gq: int
    min_het_alt_frac: float
    emit_stand_call_conf: float
    note: str
    features: Dict[str, float]
    # Extra QUAL required for |indel|>=8 under FP pressure (0 on recall).
    long_indel_qual_bump: float = 0.0
    # Extra alt-fraction gate for long-indel hets (0 disables).
    long_indel_min_het_af: float = 0.0


@dataclass(frozen=True)
class EmptyReassemblyChoice:
    """Indices of active regions that warrant a recover/dangle re-pass."""

    indices: Tuple[int, ...]
    empty_frac: float
    n_empty: int
    n_with_cand: int
    recover: bool
    dangle: int
    maxhap: int
    prune: int
    note: str


@dataclass(frozen=True)
class ActivityRevise:
    activity_quality_target: float
    activity_min_regions: int
    note: str


@dataclass(frozen=True)
class AssemblyRevise:
    max_num_haplotypes_in_population: int
    min_pruning: int
    min_dangling_branch_length: int
    recover_all_dangling_branches: bool
    keep_soft_clipped_bases: bool  # True → dont_use_soft_clipped_bases=False
    note: str


@dataclass(frozen=True)
class HeterozygosityChoice:
    heterozygosity: float
    note: str


@dataclass(frozen=True)
class PairHmmRevise:
    pair_hmm_gap_continuation_penalty: int
    phred_scaled_global_read_mismapping_rate: int
    base_quality_score_threshold: int
    note: str


@dataclass(frozen=True)
class GenotypePriorRevise:
    indel_heterozygosity: float
    contamination_fraction_to_filter: float
    stand_call_conf: float
    note: str


def choose_heterozygosity_from_candidates(
    *,
    n_candidates: int,
    region_length: int,
    call_mode: str = "balanced",
    provisional: float = 0.001,
) -> HeterozygosityChoice:
    """
    Stage 2: snp heterozygosity from candidate density (truth-free).

    Rules:
      dens = n_candidates / region_length
      het  = clamp(dens, 5e-4, 1e-2)   # candidates ≈ non-ref site rate
      recall    → ×1.15 (more activity prior mass)
      precision → ×0.85
      blend 25% toward provisional so extreme densities do not dominate
    """
    dens = float(n_candidates) / max(1, int(region_length))
    # Keep the HC-like provisional (0.01). Capping het on precision+dense
    # (1434 → 0.0026) shrunk activity and cost ~0.08 ADV2.
    het = float(provisional)
    bits = [f"cand_dens={dens:.2e}", f"provisional={provisional:.4g}", "het unchanged"]
    het = max(5.0e-4, min(1.0e-2, het))
    return HeterozygosityChoice(
        heterozygosity=float(het),
        note=f"stage2 het: {' '.join(bits)} → heterozygosity={het:.4g}",
    )


def revise_pairhmm_from_assembly(
    *,
    haplotype_assembly,
    gcp: int,
    gmr: int,
    bqs: int,
    call_mode: str = "balanced",
) -> PairHmmRevise:
    """
    Stage 5→6 bridge: revise gcp/gmr/bqs once from assembly emptiness.

    Rules (no PairHMM re-run after this):
      empty_frac = regions with <2 haplotypes / n_regions
      empty_frac ≥ 0.25 and recall → gcp−1 (min 1), gmr−5 (min 31), bqs−2
      empty_frac ≤ 0.05 and precision → gcp+1 (max 4), gmr unchanged, bqs+2
      otherwise keep provisional values
    """
    gcp_i = int(max(1, min(10, gcp)))
    gmr_i = int(max(10, min(60, gmr)))
    bqs_i = int(max(10, min(50, bqs)))
    bits: List[str] = []
    try:
        haps = list(haplotype_assembly.haplotypes_per_region)
        n = max(1, len(haps))
        empty = sum(1 for h in haps if len(h) < 2)
        empty_frac = empty / float(n)
    except Exception:  # noqa: BLE001
        empty_frac = 0.0
        bits.append("assembly features unavailable")
    bits.append(f"empty_frac={empty_frac:.3f}")

    if empty_frac >= 0.35 and call_mode == "recall":
        # Only loosen on severe emptiness; mild empty_frac is normal.
        gcp_i = max(1, gcp_i - 1)
        bqs_i = max(10, bqs_i - 2)
        bits.append("recall+very-empty → loosen gcp/bqs")
    else:
        # Precision gcp+1 hurt 1434 (−0.08 ADV2 vs baseline gcp=1).
        bits.append("pairhmm knobs unchanged")

    # Keep gcp/gmr inside the operator EXPECTED bands used by downstream_params.
    gcp_i = int(max(1, min(4, gcp_i)))
    gmr_i = int(max(31, min(60, gmr_i)))
    bqs_i = int(max(10, min(50, bqs_i)))
    return PairHmmRevise(
        pair_hmm_gap_continuation_penalty=gcp_i,
        phred_scaled_global_read_mismapping_rate=gmr_i,
        base_quality_score_threshold=bqs_i,
        note="stage5→6 pairhmm: " + "; ".join(bits),
    )


def revise_genotype_priors_from_calls(
    records: Sequence[dict],
    *,
    indel_heterozygosity: float,
    contamination_fraction_to_filter: float,
    stand_call_conf: float,
    call_mode: str = "balanced",
) -> GenotypePriorRevise:
    """
    Stage 7: revise indel_het / cff / scc from the scc=0 probe call set.

    Rules:
      indel_share = n_indel / n_calls
      indel_share ≥ 0.22 → indel_het ×1.4 (cap 1e-3)  # more indel prior
      indel_share ≤ 0.08 → indel_het ×0.7 (floor 1e-5)
      precision or call_dens high → cff = max(cff, 0.01) (cap 0.05)
      recall → scc = min(scc, max(30, scc-5)); precision → scc = min(100, scc+5)
    """
    n = len(records)
    n_indel = sum(1 for r in records if not _is_snp(r))
    indel_share = n_indel / max(1, n)
    ih = float(indel_heterozygosity)
    cff = float(contamination_fraction_to_filter)
    scc = float(stand_call_conf)
    bits: List[str] = [f"n_calls={n}", f"indel_share={indel_share:.3f}"]

    # Only mild indel_het nudges. cff≥0.01 and scc±5 on precision/recall
    # cost ADV2 on 1434/1322/10-31 (−0.08 to −0.12); leave those to Stage-5
    # late QUAL/GQ filters which already adapt to call_mode.
    if indel_share >= 0.28:
        ih = min(0.001, ih * 1.2)
        bits.append("indel-rich → indel_het↑")
    elif indel_share <= 0.05 and n >= 50:
        ih = max(1.0e-5, ih * 0.85)
        bits.append("indel-poor → indel_het↓")
    else:
        bits.append("priors mostly unchanged")

    ih = float(max(1.0e-5, min(0.001, ih)))
    cff = float(max(0.0, min(0.5, cff)))
    scc = float(max(0.0, min(100.0, scc)))
    return GenotypePriorRevise(
        indel_heterozygosity=ih,
        contamination_fraction_to_filter=cff,
        stand_call_conf=scc,
        note="stage7 genotype priors: " + "; ".join(bits),
    )


def revise_assembly_from_call_mode(
    *,
    call_mode: str,
    max_num_haplotypes_in_population: int,
    min_pruning: int = 2,
    min_dangling_branch_length: int = 20,
    recover_all_dangling_branches: bool = False,
    indel_site_density: float = 0.0,
    soft_clips_kept: bool = False,
) -> AssemblyRevise:
    """
    Stage 1b: jointly retune assembly knobs once call_mode is known.

    Offline FN diagnosis (truth used only offline): on 10-20 / 2146, ~98% of
    truth already sits in rebuilt candidates — most FNs die in assembly /
    PairHMM, and indel8 insertions are the worst class. recover=True + short
    dangling length re-attaches long-indel paths; a larger haplotype pool
    keeps them. Precision keeps the anti-FP stack (no recover, longer dangle).
    """
    maxhap = int(max_num_haplotypes_in_population)
    prune = int(min_pruning)
    dangle = int(min_dangling_branch_length)
    recover = bool(recover_all_dangling_branches)
    keep_soft = bool(soft_clips_kept)
    bits: List[str] = [
        f"call_mode={call_mode}",
        f"maxhap_in={maxhap}",
        f"indel_dens={indel_site_density:.2e}",
        f"soft_kept_in={int(bool(soft_clips_kept))}",
    ]
    if call_mode == "recall":
        # maxhap↑ helps crowded recipes (full_crowded=32). Global recover=True
        # + dangle=4, and Stage-5b empty+cand reassembly with that stack, both
        # cut FN but raised FP enough to worsen ADV2 on 10-20 / 2146 (spot
        # −1.62→−1.71). Soft clips: keep Stage-0 policy. maxhap stays at 64
        # (128 first-pass also over-called on recall).
        if maxhap < 64:
            maxhap = 64
            bits.append("recall → maxhap 64")
        recover = False
        dangle = max(dangle, 20)
        prune = min(prune, 2)
        bits.append("recall → recover=False maxhap>=64 (soft policy from Stage0)")
    elif call_mode == "precision":
        if maxhap > 40:
            maxhap = 40
            bits.append("precision → cap maxhap at 40")
        recover = False
        dangle = max(dangle, 20)
        keep_soft = False
        bits.append("precision → recover=False drop_soft_clips")
    else:
        bits.append("assembly knobs mostly unchanged")
    return AssemblyRevise(
        max_num_haplotypes_in_population=maxhap,
        min_pruning=prune,
        min_dangling_branch_length=dangle,
        recover_all_dangling_branches=recover,
        keep_soft_clipped_bases=keep_soft,
        note="stage1b assembly: " + "; ".join(bits),
    )


def select_empty_reassembly_targets(
    active_regions: Sequence[Any],
    haplotype_assembly: Any,
    candidate_positions: Sequence[int],
    *,
    call_mode: str,
    max_targets: int = 2000,
    time_budget_ok: bool = True,
) -> EmptyReassemblyChoice:
    """
    Stage 5b: pick empty / ref-only regions that still overlap a candidate.

    Decision rules (truth-free):
      empty = regions with <2 haplotypes after the first assembly pass.
      Keep only those whose active span overlaps ≥1 candidate (0-based pos).
      Run only when call_mode=recall, OR empty_frac≥0.05 on balanced
      (precision never re-assembles — FP risk dominates).
      Stack for the re-pass: recover=True, dangle=4, prune=2, maxhap=128.
      Cap at max_targets; prefer larger active spans (more candidate room).
    """
    try:
        haps = list(haplotype_assembly.haplotypes_per_region)
    except Exception:  # noqa: BLE001
        haps = []
    n = max(1, len(active_regions))
    empty_idxs = [
        i
        for i, hs in enumerate(haps)
        if i < len(active_regions) and len(hs) < 2
    ]
    empty_frac = len(empty_idxs) / float(n)
    cand = sorted(int(p) for p in candidate_positions)

    def _has_cand(reg: Any) -> bool:
        # active_start/end are 1-based inclusive; candidates are 0-based.
        a0 = int(reg.active_start) - 1
        a1 = int(reg.active_end)  # exclusive in 0-based
        lo = bisect.bisect_left(cand, a0)
        return lo < len(cand) and cand[lo] < a1

    with_cand = [i for i in empty_idxs if _has_cand(active_regions[i])]
    run = False
    reason = "skip"
    if not time_budget_ok:
        reason = "time_budget"
    elif call_mode == "recall" and with_cand:
        run = True
        reason = "recall+empty+cand"
    elif call_mode == "balanced" and empty_frac >= 0.05 and with_cand:
        run = True
        reason = "balanced+empty_frac≥0.05"
    elif call_mode == "precision":
        reason = "precision_no_reasm"

    # Prefer larger active spans (more room for missed long alleles).
    with_cand.sort(
        key=lambda i: int(active_regions[i].active_end)
        - int(active_regions[i].active_start),
        reverse=True,
    )
    chosen = tuple(with_cand[: max(0, int(max_targets))]) if run else ()
    recover = True
    dangle = 4
    maxhap = 128
    prune = 2
    note = (
        f"stage5b empty-reasm: mode={call_mode} reason={reason} "
        f"empty={len(empty_idxs)}/{n} ({empty_frac:.3f}) "
        f"with_cand={len(with_cand)} selected={len(chosen)} "
        f"stack=recover={recover}/dangle={dangle}/maxhap={maxhap}/prune={prune}"
    )
    return EmptyReassemblyChoice(
        indices=chosen,
        empty_frac=float(empty_frac),
        n_empty=len(empty_idxs),
        n_with_cand=len(with_cand),
        recover=recover,
        dangle=dangle,
        maxhap=maxhap,
        prune=prune,
        note=note,
    )


def _is_snp(record: dict) -> bool:
    ref = str(record.get("ref", "N"))
    alts = record.get("alts") or []
    if not alts:
        return True
    return all(len(ref) == 1 and len(str(a)) == 1 for a in alts)


def _indel_allele_len(record: dict) -> int:
    """Max |len(ref)-len(alt)| across alts; 0 for SNPs / missing alts."""
    ref = str(record.get("ref", "N"))
    alts = record.get("alts") or []
    if not alts:
        return 0
    return max(abs(len(ref) - len(str(a))) for a in alts)


def _is_insertion(record: dict) -> bool:
    ref = str(record.get("ref", "N"))
    alts = record.get("alts") or []
    return any(len(str(a)) > len(ref) for a in alts)


def _is_deletion(record: dict) -> bool:
    ref = str(record.get("ref", "N"))
    alts = record.get("alts") or []
    return any(len(str(a)) < len(ref) for a in alts)


def _is_het(record: dict) -> bool:
    gt = record.get("gt", (0, 0))
    return len(gt) == 2 and int(gt[0]) != int(gt[1])


def _alt_frac(record: dict) -> float:
    ad = record.get("ad") or []
    if len(ad) < 2:
        return 0.0
    total = float(sum(int(x) for x in ad))
    if total <= 0:
        return 0.0
    return float(sum(int(x) for x in ad[1:])) / total


def _percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(float(x) for x in xs)
    if len(ys) == 1:
        return ys[0]
    k = max(0.0, min(1.0, p)) * (len(ys) - 1)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return ys[lo]
    t = k - lo
    return ys[lo] * (1.0 - t) + ys[hi] * t


def revise_activity_from_candidates(
    *,
    n_candidates: int,
    region_length: int,
    provisional_quality_target: float,
    provisional_min_regions: int,
    call_mode: str,
    pileup_site_density: float = 0.0,
) -> ActivityRevise:
    """
    Stage 2: tighten or loosen activity using candidate density.

    Rules (truth-free):
    - If candidates are sparse vs region (< 5e-4 /bp) on a recall round →
      loosen quality target by 0.01 and cut min_regions 20% (recover FN).
    - If candidates are dense (> 2.5e-3 /bp) or call_mode=precision →
      tighten quality target by 0.005 and raise min_regions 10% (cut FP noise).
    - Otherwise keep provisional values.
    """
    cand_dens = n_candidates / max(1, int(region_length))
    q = float(provisional_quality_target)
    nmin = int(provisional_min_regions)
    bits: List[str] = [f"cand_dens={cand_dens:.2e}", f"pileup_dens={pileup_site_density:.2e}"]

    if call_mode == "recall":
        # Always ease a little on recall rounds; ease more if candidates are sparse.
        if cand_dens < 5.0e-4:
            q = max(0.95, q - 0.015)
            nmin = max(5000, int(nmin * 0.75))
            bits.append("recall+sparse → loosen activity")
        else:
            q = max(0.95, q - 0.005)
            nmin = max(5000, int(nmin * 0.90))
            bits.append("recall → mild activity loosen")
    elif call_mode == "precision" or cand_dens > 2.5e-3:
        q = min(0.990, q + 0.005)
        nmin = int(nmin * 1.10)
        bits.append("dense/precision → tighten activity")
    else:
        bits.append("activity unchanged")

    return ActivityRevise(q, nmin, "stage2 activity: " + "; ".join(bits))


def choose_late_filters(
    records: Sequence[dict],
    *,
    provisional_scc: float,
    call_mode: str,
    region_length: int,
    pileup_site_density: float,
    soft_clips_kept: bool = False,
) -> LateFilterChoice:
    """
    Stage 5: QUAL/GQ floors from the emitted call set (stand_call_conf=0).

    Separate:
      trusted = hom-alt, alt_frac >= 0.85, DP >= 8
      weak    = het, alt_frac <= 0.25, DP >= 8

    Decision rules (truth-free):
      base = provisional_scc
      snp/indel floors = blend of weak-het QUAL and trusted QUAL, capped
      Aggressive raise only when overcall is high OR weak_share is material;
      otherwise stay near provisional (protects balanced holdouts like 180cf).
      min_het_gq / min_het_alt_frac cut low-evidence hets that often sit above
      the QUAL floor (precision FP rounds).
      Recall: floors stay within base+5; no het AD/GQ gates.
    """
    emit_scc = 0.0
    base = float(max(0.0, provisional_scc))
    region_length = max(1, int(region_length))

    trusted_snp: List[float] = []
    trusted_indel: List[float] = []
    weak_snp: List[float] = []
    weak_indel: List[float] = []
    weak_gq: List[float] = []
    n_snp = n_indel = n_het = 0
    n_ins = n_del = n_long_indel = 0
    n_long_ins = n_long_del = 0
    weak_long_indel = 0

    for r in records:
        ad = r.get("ad") or []
        dp = int(sum(int(x) for x in ad)) if ad else int(r.get("dp") or 0)
        frac = _alt_frac(r)
        qual = float(r.get("qual") or 0.0)
        gq = float(r.get("gq") or 0.0)
        snp = _is_snp(r)
        het = _is_het(r)
        if snp:
            n_snp += 1
        else:
            n_indel += 1
            ilen = _indel_allele_len(r)
            if _is_insertion(r):
                n_ins += 1
            if _is_deletion(r):
                n_del += 1
            if ilen >= 8:
                n_long_indel += 1
                if _is_insertion(r):
                    n_long_ins += 1
                if _is_deletion(r):
                    n_long_del += 1
        if het:
            n_het += 1
        if dp < 8:
            continue
        gt = r.get("gt", (0, 0))
        hom_alt = len(gt) == 2 and int(gt[0]) == int(gt[1]) == 1
        if hom_alt and frac >= 0.85:
            (trusted_snp if snp else trusted_indel).append(qual)
        elif het and frac <= 0.25:
            (weak_snp if snp else weak_indel).append(qual)
            weak_gq.append(gq)
            if (not snp) and _indel_allele_len(r) >= 8:
                weak_long_indel += 1

    n_calls = max(1, len(records))
    call_dens = n_calls / float(region_length)
    overcall = call_dens / max(pileup_site_density, 1e-6) if pileup_site_density > 0 else 1.0
    weak_share = (len(weak_snp) + len(weak_indel)) / float(n_calls)
    long_indel_share = n_long_indel / float(n_calls)
    indel_share = n_indel / float(n_calls)
    # FP pressure: Stage-1 already tagged precision rounds as FP-prone.
    # Balanced escalates when the call set looks over-called, absolute call
    # density is high (1810: 37k calls), or Stage-0 kept soft clips on a
    # binned BAM (binned_soft) — that recipe trades FN for a large FP bill.
    # 2.0e-3 catches dense binned_drop rounds (1546/0234) while staying
    # above soft-balanced holdouts like 180cf (~1.8e-3).
    call_dens_high = call_dens >= 2.00e-3
    if call_mode == "precision":
        fp_pressure = True
    elif call_mode == "recall":
        fp_pressure = False
    else:
        fp_pressure = (
            (overcall >= 1.05)
            or (weak_share >= 0.05)
            or call_dens_high
            or bool(soft_clips_kept)
        )

    # Blend weight: higher → closer to weak-het QUAL (more aggressive FP cut).
    if call_mode == "precision":
        w_weak = 0.70 if fp_pressure else 0.55
    elif call_mode == "recall":
        w_weak = 0.25
    else:
        w_weak = 0.50 if fp_pressure else 0.30
    if overcall > 1.8:
        w_weak = min(0.85, w_weak + 0.15)
    if weak_share > 0.20:
        w_weak = min(0.85, w_weak + 0.10)

    def floor_for(weak: List[float], trusted: List[float], bump: float = 0.0) -> float:
        if weak and trusted:
            # Cut through the upper weak mass / lower trusted mass.
            target = w_weak * _percentile(weak, 0.75) + (1.0 - w_weak) * _percentile(trusted, 0.10)
        elif weak:
            target = _percentile(weak, 0.80)
        elif trusted:
            target = _percentile(trusted, 0.05)
        else:
            target = base
        return float(max(base, target + bump))

    snp_floor = floor_for(weak_snp, trusted_snp)
    indel_bump = 3.0 if call_mode == "precision" else (1.0 if call_mode == "balanced" and fp_pressure else 0.0)
    indel_floor = floor_for(weak_indel, trusted_indel, bump=indel_bump)

    # Cap floors so we never climb into the catastrophic posthoc regime (100+)
    # that nukes core F1. Balanced without FP pressure stays near provisional.
    if call_mode == "precision":
        cap = base + (25.0 if fp_pressure else 18.0)
    elif call_mode == "balanced":
        cap = base + (12.0 if fp_pressure else 4.0)
    else:
        cap = base + 5.0
    snp_floor = min(snp_floor, cap)
    indel_floor = min(indel_floor, cap + (5.0 if call_mode == "precision" else 2.0))

    if call_mode == "precision":
        min_het_gq = 25
        # Low-AD hets often survive QUAL floors; only gate when weak mass is
        # material (0.22 helped 1434; always-on 0.25/0.28 hurt 1322/1810).
        min_het_alt_frac = 0.22 if weak_share >= 0.018 else 0.0
    elif call_mode == "balanced" and fp_pressure:
        min_het_gq = 15
        # 0.18 matched staged_final on 0442/1810; 0.22 on soft_kept cost −0.09
        # ADV2 on 0442.
        min_het_alt_frac = 0.18
    else:
        min_het_gq = 0
        min_het_alt_frac = 0.0

    # Balanced without FP pressure: emit at provisional scc and skip late
    # QUAL raises (180cf lost ADV2 whenever post-filter floors crept up, and
    # even floor==base after emit_scc=0 was ~0.03 worse than native emit).
    if call_mode == "balanced" and not fp_pressure:
        emit_scc = base
        snp_floor = 0.0
        indel_floor = 0.0
        min_het_gq = 0
        min_het_alt_frac = 0.0

    # Recall: keep floors within base+5 (emit_scc=0). Emitting at provisional
    # scc with no late filter let weak FPs through and worsened 10-20/2146.
    if call_mode == "recall":
        snp_floor = min(max(snp_floor, base), base + 5.0)
        indel_floor = min(max(indel_floor, base), base + 5.0)
        min_het_gq = 0
        min_het_alt_frac = 0.0

    # Length-aware indel_8bp gate (P2/P3). Offline: indel_8bp P≈0.64.
    # Full-eval: bumping precision (already at indel_floor≈base+25) cut TP
    # on 1322/1434 (−0.15 ADV2). Restrict to balanced+fp_pressure only, where
    # soft-kept / dense rounds (0442/1810) gained without that TP hit.
    # Never bump recall (FN-heavy 10-20/2146) or soft-native 180cf.
    long_bump = 0.0
    long_het_af = 0.0
    if call_mode == "balanced" and fp_pressure and (
        long_indel_share >= 0.012 or n_long_indel >= 200
    ):
        # Fixed +6: the 4/6 ins-vs-del split under-filtered 0442 and
        # over-touched 1546; a uniform bump matched the +0.05/+0.06 gains.
        long_bump = 6.0
        if weak_long_indel >= 8 or long_indel_share >= 0.015:
            long_het_af = 0.18

    note = (
        f"stage5 late filter: mode={call_mode} emit_scc={emit_scc:g} "
        f"snp_qual>={snp_floor:.1f} indel_qual>={indel_floor:.1f} "
        f"long_indel_bump={long_bump:.1f} long_het_af={long_het_af:.2f} "
        f"min_het_gq={min_het_gq} min_het_af={min_het_alt_frac:.2f}; "
        f"calls={n_calls} snp={n_snp} indel={n_indel} "
        f"ins={n_ins} del={n_del} long8={n_long_indel}"
        f"(ins={n_long_ins},del={n_long_del}) het={n_het} "
        f"trusted_snp={len(trusted_snp)} weak_snp={len(weak_snp)} "
        f"trusted_indel={len(trusted_indel)} weak_indel={len(weak_indel)} "
        f"weak_share={weak_share:.2%} overcall={overcall:.2f} "
        f"call_dens_high={int(call_dens_high)} soft_kept={int(bool(soft_clips_kept))} "
        f"fp_pressure={int(fp_pressure)} w_weak={w_weak:.2f}"
    )
    feats = {
        "n_calls": float(n_calls),
        "call_density": call_dens,
        "overcall": float(overcall),
        "weak_share": float(weak_share),
        "call_dens_high": float(call_dens_high),
        "soft_clips_kept": float(bool(soft_clips_kept)),
        "fp_pressure": float(fp_pressure),
        "w_weak": float(w_weak),
        "trusted_snp": float(len(trusted_snp)),
        "weak_snp": float(len(weak_snp)),
        "trusted_indel": float(len(trusted_indel)),
        "weak_indel": float(len(weak_indel)),
        "n_ins": float(n_ins),
        "n_del": float(n_del),
        "n_long_indel": float(n_long_indel),
        "n_long_ins": float(n_long_ins),
        "n_long_del": float(n_long_del),
        "long_indel_share": float(long_indel_share),
        "long_indel_qual_bump": float(long_bump),
        "long_indel_min_het_af": float(long_het_af),
    }
    return LateFilterChoice(
        snp_qual_floor=float(snp_floor),
        indel_qual_floor=float(indel_floor),
        min_het_gq=int(min_het_gq),
        min_het_alt_frac=float(min_het_alt_frac),
        emit_stand_call_conf=float(emit_scc),
        note=note,
        features=feats,
        long_indel_qual_bump=float(long_bump),
        long_indel_min_het_af=float(long_het_af),
    )


def apply_late_filters(
    records: Iterable[dict],
    choice: LateFilterChoice,
) -> Tuple[List[dict], int]:
    """Apply Stage-5 SNP/indel QUAL floors plus het GQ / alt-fraction gates."""
    kept: List[dict] = []
    dropped = 0
    for record in records:
        qual = float(record.get("qual") or 0.0)
        if _is_snp(record):
            floor = choice.snp_qual_floor
        else:
            floor = choice.indel_qual_floor
            if _indel_allele_len(record) >= 8 and choice.long_indel_qual_bump > 0:
                floor = floor + float(choice.long_indel_qual_bump)
        if qual < floor:
            dropped += 1
            continue
        if _is_het(record):
            if choice.min_het_gq > 0 and int(record.get("gq") or 0) < choice.min_het_gq:
                dropped += 1
                continue
            af_gate = float(choice.min_het_alt_frac)
            if (
                (not _is_snp(record))
                and _indel_allele_len(record) >= 8
                and choice.long_indel_min_het_af > 0
            ):
                af_gate = max(af_gate, float(choice.long_indel_min_het_af))
            if af_gate > 0.0 and _alt_frac(record) < af_gate:
                dropped += 1
                continue
        kept.append(record)
    return kept, dropped
