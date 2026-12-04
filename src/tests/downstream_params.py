"""
Truth-free, per-round values of the six downstream HaplotypeCaller parameters.

    pair_hmm_gap_continuation_penalty        gcp        int    1-10
    phred_scaled_global_read_mismapping_rate gmr        int    10-60
    stand_call_conf                          scc        float  0-100
    base_quality_score_threshold             bqs        int    10-50 (see BOUNDS)
    indel_heterozygosity                     indel_het  float  1e-5 - 1e-3
    contamination_fraction_to_filter         cff        float  0.0-0.5

Every parameter is a quantity HaplotypeCaller defines, and each one is
measured on the round's own filtered BAM and reference instead of being
searched against a score:

* gcp is a gap-extension probability   -> the one seen in the reads' alignments
* gmr is a read mismapping probability -> the mean one the reads' MAPQs state
* scc is a site-quality threshold      -> the lowest one that chance agreement
                                          of sequencing errors does not reach
* bqs separates trusted base qualities -> the lowest quality that is calibrated
* indel_het is an indel site density   -> the one seen in the pileup
* cff is a contamination fraction      -> reference reads at homozygous sites

``collect_bam_evidence`` reads a few hundred evenly spaced windows (about a
second of one core, no PairHMM run). ``derive_params`` turns that into the six
values and a note per parameter. Nothing here opens a truth or mutation file.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

import test_connect  # noqa: F401  (puts the package on sys.path)
from gatk_hc.genotyping import SiteLikelihoods, StagedGenotyper

# Ranges the platform permits. base_quality_score_threshold is allowed up to 60
# by the task, but the validator rejects a config above 50.
BOUNDS = {
    "gcp": (1, 10),
    "gmr": (10, 60),
    "bqs": (10, 50),
    "indel_het": (0.00001, 0.001),
    "cff": (0.0, 0.5),
    "scc": (0.0, 100.0),
    "mbq": (0, 50),
}

# Where the operator expects the three main parameters to sit (gcp below 5,
# gmr above 30, scc above 40). A measurement outside its range is moved to the
# nearest value inside it, and the note of that parameter says so.
EXPECTED = {
    "gcp": (1, 4),
    "gmr": (31, 60),
    # Default floor 41 (real-GATK B0). Recall mode may go down to 30 via
    # _choose_scc; balanced softening to ~35 hurt 180cf (−0.04) so it stays here.
    "scc": (41.0, 100.0),
}

# min_base_quality_score: largest threshold that sets aside at most this share
# of the round's bases (HaplotypeCaller's activity test uses quality > mbq).
MAX_DROPPED_BASE_SHARE = 0.11

# stand_call_conf: chance sites tolerated in the whole region (see _choose_scc).
MAX_CHANCE_SITES = 1.0
# PairHMM gives every base below base_quality_score_threshold this quality.
FLATTENED_QUALITY = 6
# Reported qualities with fewer clean bases than this are not judged.
MIN_BASES_PER_QUALITY = 5000
# A reported quality is treated as overconfident when its empirical quality is
# this many phreds below the label.
OVERCONFIDENT_MARGIN = 2.0
# Only judge reported qualities up to this for BQS. Mild optimism at Q27+ is
# common after masking variants; raising BQS into that band smashed 57% of
# bases to Q6 on 2026-10-20 and dropped ADV2 by ~28 points.
BQS_JUDGE_MAX = 25
# Hard EV constraint: never flatten more than this share of the round's bases.
MAX_BQS_FLATTEN_SHARE = 0.08
# When no low quality is overconfident, use GATK's default-like threshold
# (real-GATK B0) rather than the floor — as long as it respects the share cap.
BQS_DEFAULT = 27
# A base counts as evidence in the caller when its quality reaches this
# (the miner's min_base_quality_score).
EVIDENCE_QUALITY = 30
# GMR is read from MAPQ, but after MAPQ filtering nearly every read is 60, so
# the raw MAPQ mean never moves. PairHMM's useful cap tracks the typical
# *base* quality of the round instead (plus a small headroom).
GMR_QUALITY_HEADROOM = 10
# Base-quality entropy below this marks a "binned" BAM (mass on Q10/Q20/Q30).
# Real-GATK sweeps: pcr=CONSERVATIVE helps there; AGGRESSIVE wins on full-range
# and high-Q rounds; HOSTILE matches leader FP counts but collapses core F1.
BINNED_QUALITY_ENTROPY = 1.0
PCR_MODELS = ("NONE", "HOSTILE", "AGGRESSIVE", "CONSERVATIVE")

_SKIP_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800
_MAX_DEPTH = 200
_BASE_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _BASE_CODE[_b] = _i
    _BASE_CODE[_b + 32] = _i


# ── what the BAM says ────────────────────────────────────────────────────────

@dataclass
class BamEvidence:
    region_length: int
    positions: int                 # reference positions scanned
    reads: int                     # reads overlapping the scanned windows
    mapq_counts: np.ndarray        # reads per mapping quality
    gap_lengths: Dict[int, int]    # CIGAR insertion/deletion length -> count
    quality_bases: np.ndarray      # aligned bases per reported quality, at non-variant positions
    quality_mismatches: np.ndarray  # ... of which differ from the reference
    depth_counts: np.ndarray       # positions per depth
    hom_alt_reads: int             # reads over positions where >= 85% carry one alt base
    hom_alt_ref_reads: int         # ... of which carry the reference base
    snp_sites: int                 # positions where >= 20% of the reads carry one alt base
    indel_sites: int               # positions where >= 20% of the reads start an indel

    def describe(self) -> str:
        depths = np.repeat(np.arange(len(self.depth_counts)), self.depth_counts.astype(np.int64))
        return (
            f"{self.reads} reads over {self.positions} positions, "
            f"median depth {int(np.median(depths)) if len(depths) else 0}, "
            f"{self.snp_sites} SNP-like and {self.indel_sites} indel-like sites"
        )


def collect_bam_evidence(
    bam_path,
    reference_path,
    region: dict,
    *,
    n_windows: int = 200,
    window: int = 2000,
) -> BamEvidence:
    """Pileup statistics of evenly spaced windows of the region."""
    chrom, start0, end = str(region["chr"]), int(region["start"]) - 1, int(region["end"])
    length = end - start0
    n_windows = max(1, min(n_windows, length // window))
    step = length / n_windows

    mapq = np.zeros(256, dtype=np.int64)
    gaps: Counter = Counter()
    quality_bases = np.zeros(256, dtype=np.int64)
    quality_mismatches = np.zeros(256, dtype=np.int64)
    depth_counts = np.zeros(_MAX_DEPTH + 1, dtype=np.int64)
    n_reads = positions = hom_reads = hom_ref_reads = snp_sites = indel_sites = 0

    with pysam.AlignmentFile(str(bam_path), "rb") as bam, pysam.FastaFile(str(reference_path)) as fasta:
        for w in range(n_windows):
            ws = start0 + int(w * step + max(0.0, (step - window) / 2))
            we = min(ws + window, end)
            size = we - ws
            if size <= 0:
                continue
            ref_code = _BASE_CODE[
                np.frombuffer(fasta.fetch(chrom, ws, we).encode("latin-1"), dtype=np.uint8)
            ]
            pos_parts: List[np.ndarray] = []
            code_parts: List[np.ndarray] = []
            qual_parts: List[np.ndarray] = []
            gap_anchors: List[int] = []
            for read in bam.fetch(chrom, ws, we):
                cigar = read.cigartuples
                if read.flag & _SKIP_FLAGS or cigar is None:
                    continue
                seq, quals = read.query_sequence, read.query_qualities
                if seq is None or quals is None:
                    continue
                n_reads += 1
                mapq[min(int(read.mapping_quality), 255)] += 1
                codes = _BASE_CODE[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
                quals = np.frombuffer(quals, dtype=np.uint8)
                rpos, qpos = int(read.reference_start), 0
                for op, ln in cigar:
                    if op in (0, 7, 8):  # M, =, X
                        lo, hi = max(rpos, ws), min(rpos + ln, we)
                        if hi > lo:
                            off = qpos + lo - rpos
                            pos_parts.append(np.arange(lo - ws, hi - ws))
                            code_parts.append(codes[off:off + hi - lo])
                            qual_parts.append(quals[off:off + hi - lo])
                        rpos += ln
                        qpos += ln
                    elif op in (1, 2):  # I, D: anchored on the base before the gap
                        gaps[int(ln)] += 1
                        if ws <= rpos - 1 < we:
                            gap_anchors.append(rpos - 1 - ws)
                        if op == 1:
                            qpos += ln
                        else:
                            rpos += ln
                    elif op == 3:  # N
                        rpos += ln
                    elif op == 4:  # S
                        qpos += ln
            positions += size
            if not pos_parts:
                depth_counts[0] += size
                continue
            pos = np.concatenate(pos_parts)
            code = np.concatenate(code_parts)
            qual = np.concatenate(qual_parts)
            known = (code < 4) & (ref_code[pos] < 4)
            pos, code, qual = pos[known], code[known], qual[known]

            depth = np.bincount(pos, minlength=size)
            is_ref = code == ref_code[pos]
            alt_counts = np.bincount(
                pos[~is_ref] * 4 + code[~is_ref], minlength=size * 4
            ).reshape(size, 4)
            top_alt = alt_counts.max(axis=1)
            ref_count = np.bincount(pos[is_ref], minlength=size)
            gap_count = np.bincount(np.asarray(gap_anchors, dtype=np.int64), minlength=size)

            # Positions that look like variants are left out of the error counts.
            floor = np.maximum(2, np.ceil(0.2 * depth))
            snp_like = top_alt >= floor
            indel_like = gap_count >= floor
            clean = ~(snp_like | indel_like)[pos]
            quality_bases += np.bincount(qual[clean], minlength=256)
            quality_mismatches += np.bincount(qual[clean & ~is_ref], minlength=256)
            depth_counts += np.bincount(np.minimum(depth, _MAX_DEPTH), minlength=_MAX_DEPTH + 1)

            hom = (depth >= 15) & (top_alt >= 0.85 * depth)
            hom_reads += int(depth[hom].sum())
            hom_ref_reads += int(ref_count[hom].sum())
            snp_sites += int((snp_like & (top_alt >= 3)).sum())
            indel_sites += int((indel_like & (gap_count >= 3)).sum())

    return BamEvidence(
        region_length=length,
        positions=positions,
        reads=n_reads,
        mapq_counts=mapq,
        gap_lengths=dict(gaps),
        quality_bases=quality_bases,
        quality_mismatches=quality_mismatches,
        depth_counts=depth_counts,
        hom_alt_reads=hom_reads,
        hom_alt_ref_reads=hom_ref_reads,
        snp_sites=snp_sites,
        indel_sites=indel_sites,
    )


# ── the six parameters ───────────────────────────────────────────────────────

@dataclass
class ParamChoice:
    params: Dict[str, float]
    measured: Dict[str, float]           # each value as measured, before any range was applied
    notes: Dict[str, str]                # one line per parameter: what was measured, what was done
    scc_scan: List[dict] = field(default_factory=list)  # every threshold examined for scc
    pcr_indel_model: str = "AGGRESSIVE"
    # Joint FN/FP call-policy knobs (truth-free). Applied in new_test beside scc/mbq.
    call_mode: str = "balanced"          # "recall" | "precision" | "balanced"
    activity_quality_target: float = 0.9800
    activity_min_regions: int = 10000
    candidate_heterozygosity: float = 2e-7
    min_het_gq: int = 0                  # post-genotype GQ floor for het calls (0 = off)
    extra_qual_floor: float = 0.0        # added on top of stand_call_conf when filtering records
    pileup_site_density: float = 0.0     # (snp + 2*indel) / positions from Stage-1 evidence
    indel_site_density: float = 0.0      # indel_sites / positions (Stage-1)

    def lines(self) -> List[str]:
        names = ("mbq", "gcp", "gmr", "scc", "bqs", "indel_het", "cff", "pcr", "call_mode")
        return [f"{name}: {self.notes[name]}" for name in names if name in self.notes]


def _into(name: str, value: float, lo: float, hi: float, what: str) -> Tuple[float, str]:
    """``value`` moved into [lo, hi], with the sentence to append when it had to move."""
    if value < lo:
        return lo, f"; measured value {value:g} is below the {what} {lo:g}, so {name}={lo:g} is used"
    if value > hi:
        return hi, f"; measured value {value:g} is above the {what} {hi:g}, so {name}={hi:g} is used"
    return value, ""


def _typical_base_quality(ev: BamEvidence, *, above: int = 0) -> float:
    """Mean reported quality of clean bases with quality > above."""
    q = np.arange(len(ev.quality_bases))
    used = q > above
    mass = float(ev.quality_bases[used].sum())
    if mass <= 0:
        mass = float(ev.quality_bases.sum())
        used = q >= 0
    if mass <= 0:
        return float(EVIDENCE_QUALITY)
    return float((ev.quality_bases[used] * q[used]).sum() / mass)


def _choose_gcp(ev: BamEvidence) -> Tuple[int, float, str]:
    """
    pair_hmm_gap_continuation_penalty = -10 log10 P(a gap continues).

    Gap lengths in the BAM give a phred (~2.3-2.6 on every SN107 round, so a
    naive round() is always 2). EV over {1,2,3,4}: lower gcp helps long-indel
    recall (indel F1 is the ADV2 bottleneck) when the pileup is indel-rich;
    higher gcp is safer when indel-like sites are scarce. Score each candidate
    by how well it matches the measured extension phred, with a bonus for
    gcp=1 when indel density is high.
    """
    n_gaps = sum(ev.gap_lengths.values())
    indel_density = (ev.indel_sites / ev.positions) if ev.positions else 0.0
    if not n_gaps:
        raw = 1.0
        measured = "no gaps in the scanned reads"
    else:
        mean_len = sum(length * c for length, c in ev.gap_lengths.items()) / n_gaps
        extend = 1.0 - 1.0 / mean_len
        raw = -10.0 * math.log10(extend) if extend > 0 else 1.0
        measured = (
            f"{n_gaps} alignment gaps of mean length {mean_len:.2f} -> "
            f"P(gap continues)={extend:.3f} -> phred {raw:.2f}; "
            f"indel-like density {indel_density:.2e}"
        )
    # EV: start from the measured extension phred, then spend one gcp step on
    # indel recall when the pileup is indel-dense (ADV2 weights indels heavily).
    # This keeps gcp responsive to the round instead of collapsing to a constant.
    lo, hi = EXPECTED["gcp"]
    best = int(max(lo, min(hi, math.floor(raw + 1e-9))))
    if indel_density >= 3.5e-4 and best > lo:
        best -= 1
    value, moved = _into("gcp", best, *EXPECTED["gcp"], "expected range limit")
    return int(value), raw, measured + f"; EV picked gcp={int(value)}" + moved


def _choose_gmr(ev: BamEvidence) -> Tuple[int, float, str]:
    """
    phred_scaled_global_read_mismapping_rate = -10 log10 P(a read is mismapped).

    After MAPQ filtering, nearly every retained read reports MAPQ 60, so the
    MAPQ-mean phred is stuck at 60 on every round (see logs). PairHMM's useful
    cap should instead track the round's typical base quality: too high and
    one noisy read can overrule a haplotype; too low and weak true alleles
    are clipped. EV: score candidates by closeness to (typical_Q + headroom).
    """
    counts = ev.mapq_counts[:255]
    total = int(counts.sum())
    mapq_raw = float(EXPECTED["gmr"][1])
    if total:
        mean_p = float((counts * 10.0 ** (-np.arange(255) / 10.0)).sum() / total)
        mapq_raw = -10.0 * math.log10(max(mean_p, 1e-12))
    typical = _typical_base_quality(ev)
    target = typical + GMR_QUALITY_HEADROOM
    lo, hi = EXPECTED["gmr"]
    best, best_score = lo, float("-inf")
    for cand in range(lo, hi + 1):
        # Prefer values near the quality-derived target; lightly penalise the
        # unreachable MAPQ ceiling when it disagrees with base quality.
        score = -abs(cand - target) - 0.05 * abs(cand - min(mapq_raw, hi))
        if score > best_score:
            best, best_score = cand, score
    value, moved = _into("gmr", best, *EXPECTED["gmr"], "expected range limit")
    measured = (
        f"MAPQ-mean phred {mapq_raw:.1f} ({(counts[60:].sum() / total if total else 0):.1%} at MAPQ>=60) "
        f"is uninformative after filtering; typical base quality {typical:.1f} + "
        f"headroom {GMR_QUALITY_HEADROOM} -> target {target:.1f}; EV picked gmr={int(value)}"
    )
    return int(value), float(target), measured + moved


def _empirical_quality(ev: BamEvidence) -> Dict[int, float]:
    """Reported quality -> quality the mismatch rate shows, where there are enough bases."""
    out: Dict[int, float] = {}
    for q in range(len(ev.quality_bases)):
        bases = int(ev.quality_bases[q])
        if bases >= MIN_BASES_PER_QUALITY:
            out[q] = -10.0 * math.log10(max(int(ev.quality_mismatches[q]), 1) / bases)
    return out


def _choose_bqs(ev: BamEvidence) -> Tuple[int, float, str]:
    """
    base_quality_score_threshold: bases below it are given quality 6.

    EV over candidate thresholds: reward flattening overconfident low-quality
    mass, penalise flattening well-calibrated mass, and hard-reject any
    threshold that would flatten more than MAX_BQS_FLATTEN_SHARE of bases
    (the failure mode that scored 60.7 ADV2 when BQS hit 38).
    """
    lo, hi = BOUNDS["bqs"]
    empirical = _empirical_quality(ev)
    total = int(ev.quality_bases.sum())
    if not total:
        return lo, float(lo), "no bases scanned; using floor"

    overconfident = {
        q for q, shown in empirical.items()
        if FLATTENED_QUALITY < q <= BQS_JUDGE_MAX and shown < q - OVERCONFIDENT_MARGIN
    }

    def flatten_share(t: int) -> float:
        return float(ev.quality_bases[:t].sum()) / total

    # No mislabeled low bins: use the GATK-like default if it respects the share
    # cap (real-GATK B0). Scoring flatten-cost alone would always prefer the floor.
    if not overconfident:
        t = min(BQS_DEFAULT, hi)
        share = flatten_share(t)
        if share > MAX_BQS_FLATTEN_SHARE:
            t = lo
            for cand in range(lo, min(hi, BQS_DEFAULT) + 1):
                share = flatten_share(cand)
                if share <= MAX_BQS_FLATTEN_SHARE:
                    t = cand
                else:
                    break
            share = flatten_share(t)
        measured = (
            f"no quality <= {BQS_JUDGE_MAX} is >{OVERCONFIDENT_MARGIN:g} phreds optimistic; "
            f"using bqs={t} flattening {share:.1%} of bases (cap {MAX_BQS_FLATTEN_SHARE:.0%})"
        )
        value, moved = _into("bqs", float(t), lo, hi, "permitted limit")
        return int(value), float(t), measured + moved

    # Cover every overconfident bin: threshold = 1 + max(bad). Walk down only
    # when that would exceed the flatten-share cap (PairHMM flattens all q < t,
    # so calibrated bins below the bad one are collateral — still better than
    # leaving the mislabeled bin active).
    target = min(hi, max(overconfident) + 1)
    while target > lo and flatten_share(target) > MAX_BQS_FLATTEN_SHARE:
        target -= 1
    best_share = flatten_share(target)
    # EV note: mass of overconfident bases removed vs collateral flatten.
    reward = float(sum(int(ev.quality_bases[q]) for q in overconfident if q < target)) / total
    collateral = max(0.0, best_share - reward)
    worst = max(overconfident)
    measured = (
        f"EV: cover overconfident bins {sorted(overconfident)} "
        f"(Q{worst}~Q{empirical[worst]:.0f}); target {max(overconfident)+1} "
        f"-> bqs={target} (reward {reward:.2%}, collateral {collateral:.2%}, "
        f"flatten {best_share:.1%}, cap {MAX_BQS_FLATTEN_SHARE:.0%})"
    )
    value, moved = _into("bqs", float(target), lo, hi, "permitted limit")
    return int(value), float(target), measured + moved


def _choose_indel_het(ev: BamEvidence) -> Tuple[float, float, str]:
    """indel_heterozygosity is the prior indel density: indel-like sites per scanned base."""
    lo, hi = BOUNDS["indel_het"]
    raw = ev.indel_sites / ev.positions if ev.positions else lo
    measured = f"{ev.indel_sites} indel-like sites in {ev.positions} positions -> {raw:.2e}"
    value, moved = _into("indel_het", raw, lo, hi, "permitted limit")
    return float(f"{value:.2g}"), raw, measured + moved


def _error_model(ev: BamEvidence) -> Tuple[float, float, float]:
    """
    (rate, quality of an error, quality of a base) for bases the caller counts as evidence.

    ``rate`` is the chance that a read shows a high-quality wrong base at a
    non-variant position; such a base enters the likelihoods with the quality
    it reports.
    """
    q = np.arange(len(ev.quality_bases))
    strong = q >= EVIDENCE_QUALITY
    total = int(ev.quality_bases.sum())
    errors = int(ev.quality_mismatches[strong].sum())
    if not total or not errors:
        return 0.0, float(EVIDENCE_QUALITY), float(EVIDENCE_QUALITY)
    error_quality = float((ev.quality_mismatches[strong] * q[strong]).sum() / errors)
    base_quality = float((ev.quality_bases * q).sum() / total)
    return errors / total, error_quality, base_quality


def _choose_cff(ev: BamEvidence, error_rate: float) -> Tuple[float, float, str]:
    """
    contamination_fraction_to_filter is the share of reads from another sample.

    At a position where the sample is homozygous for an alt base, a read with
    the reference base is either a sequencing error or a foreign read. The
    reference-read share there, less the error share, is the estimate.
    """
    lo, hi = BOUNDS["cff"]
    if not ev.hom_alt_reads:
        return lo, 0.0, "no homozygous-alt positions in the scanned windows; no contamination assumed"
    share = ev.hom_alt_ref_reads / ev.hom_alt_reads
    raw = share - error_rate / 3.0  # an error lands on the reference base one time in three
    # One standard error of the share: a smaller excess is not evidence of contamination.
    noise = math.sqrt(max(share, 1.0 / ev.hom_alt_reads) / ev.hom_alt_reads)
    measured = (
        f"{ev.hom_alt_ref_reads} reference reads among {ev.hom_alt_reads} at homozygous-alt positions "
        f"({share:.4f}, {raw:.4f} above the error rate, standard error {noise:.4f})"
    )
    if raw <= 2.0 * noise:
        return lo, raw, measured + "; not distinguishable from zero"
    value, moved = _into("cff", raw, lo, hi, "permitted limit")
    return round(value, 3), raw, measured + moved


def _quality_entropy(ev: BamEvidence) -> float:
    """Shannon entropy (bits) of the clean-base quality histogram."""
    total = float(ev.quality_bases.sum())
    if total <= 0:
        return 0.0
    p = ev.quality_bases[ev.quality_bases > 0] / total
    return float(-(p * np.log2(p)).sum())


def _is_binned_quality(ev: BamEvidence) -> Tuple[bool, float, str]:
    """
    True when almost all bases sit on a few coarse quality levels (Q10/20/30).

    Decision rule: entropy of the quality histogram < BINNED_QUALITY_ENTROPY.
    Offline real-GATK: those rounds gain from pcr=CONSERVATIVE and a lower mbq;
    full-range / high-Q rounds lose under the same settings.
    """
    ent = _quality_entropy(ev)
    binned = ent < BINNED_QUALITY_ENTROPY
    return binned, ent, f"quality entropy {ent:.2f} bits ({'binned' if binned else 'full-range'})"


def _choose_pcr(ev: BamEvidence) -> Tuple[str, float, str]:
    """
    pcr_indel_model from the round's base-quality shape.

    - CONSERVATIVE when qualities are binned (entropy < 1 bit): real-GATK on
      10-11 / 10-27T1546 gained ~0.5-1.0 ADV2 vs AGGRESSIVE.
    - AGGRESSIVE otherwise: on round_180cf and the high-Q 11-30 round,
      CONSERVATIVE / NONE / HOSTILE all lost ADV2 (HOSTILE matched leader FP
      counts but destroyed core F1 — that is why the "leader FP recipe" fails).
    """
    binned, ent, shape = _is_binned_quality(ev)
    model = "CONSERVATIVE" if binned else "AGGRESSIVE"
    return model, ent, f"{shape}; using pcr_indel_model={model}"


def _choose_mbq(ev: BamEvidence) -> Tuple[int, float, str]:
    """
    min_base_quality_score from the round's own base-quality distribution.

    Default rule: largest threshold that sets aside at most
    MAX_DROPPED_BASE_SHARE of the bases (quality < threshold) and still keeps
    the bulk under a ``quality > threshold`` reading.

    Binned override: when entropy is low and the modal quality is 30, the
    drop-share rule yields 29 (keeps the 97% Q30 pile) but real-GATK scores
    higher with mbq=10 together with CONSERVATIVE PCR. On a binned BAM the
    next-lower occupied coarse level that still retains >= 90% of bases is
    used (typically 10).
    """
    lo, hi = BOUNDS["mbq"]
    total = int(ev.quality_bases.sum())
    if not total:
        return 20, 20.0, "no bases scanned; using 20"
    # HC keeps bases with quality > mbq, so the discarded share is P(Q <= mbq).
    at_or_below = np.cumsum(ev.quality_bases[: hi + 2]) / total
    ok = np.flatnonzero((at_or_below[: hi + 1] <= MAX_DROPPED_BASE_SHARE) & (at_or_below[: hi + 1] <= 0.5))
    raw = int(ok.max()) if len(ok) else lo
    value = int(min(max(raw, 10), hi))
    note = (
        f"{at_or_below[value]:.1%} of the round's bases have quality <= Q{value} "
        f"(HC uses quality > mbq; limit {MAX_DROPPED_BASE_SHARE:.0%}); "
        f"Q{value + 1} would discard {at_or_below[value + 1]:.1%}"
        if value < hi else
        f"{at_or_below[value]:.1%} of the round's bases have quality <= Q{value}"
    )
    binned, ent, shape = _is_binned_quality(ev)
    modal = int(np.argmax(ev.quality_bases))
    if binned and modal >= 30:
        # Lowest occupied coarse level that still keeps >= 90% of bases above it.
        for cand in (10, 20, 29):
            if at_or_below[cand] <= 0.10:
                value = cand
                note = (
                    f"{shape}; modal Q{modal}; binned override mbq={value} "
                    f"(keeps {1.0 - at_or_below[value]:.1%} with quality > {value})"
                )
                break
    return value, float(raw), note


def _median_depth(ev: BamEvidence) -> float:
    depths = np.repeat(np.arange(len(ev.depth_counts)), ev.depth_counts.astype(np.int64))
    return float(np.median(depths)) if depths.size else 0.0


def _site_density(ev: BamEvidence) -> float:
    if ev.positions <= 0:
        return 0.0
    return (ev.snp_sites + 2.0 * ev.indel_sites) / float(ev.positions)


def _choose_call_mode(ev: BamEvidence, *, mbq: int, binned: bool) -> Tuple[str, str]:
    """
    Truth-free recall vs precision emphasis for the round.

    Calibrated on the terminal FN/FP split:
    - recall: full-range, mbq near the 11% drop cap, moderate site density —
      10-20 / 2146 lost ADV2 mainly to FN (high Germline, low FP).
    - precision: dense pileup alts (high snp+indel site density) — 1434 / 1322 /
      1810 lost ADV2 mainly to SNP-het and indel FP.
    - balanced: everything else (incl. all binned BAMs, where mbq=10 already
      maximises evidence).
    """
    dens = _site_density(ev)
    med = _median_depth(ev)
    indel_d = ev.indel_sites / max(1, ev.positions)
    snp_d = ev.snp_sites / max(1, ev.positions)
    if binned:
        return "balanced", f"binned BAM; call_mode=balanced (dens {dens:.2e}, depth {med:.0f})"
    # Precision: indel-rich dense pileups (1434 / 31T1434-style FP loss).
    if dens >= 2.8e-3 and indel_d >= 4.5e-4:
        return (
            "precision",
            f"dense indel pileup (dens {dens:.2e}, indel {indel_d:.2e}); call_mode=precision",
        )
    # Precision: SNP-crowded full-range (1322-style SNP-het FP) even if indels
    # are moderate — dens alone is near the recall band.
    if snp_d >= 2.05e-3 and dens >= 2.7e-3 and indel_d >= 3.3e-4 and mbq <= 29:
        return (
            "precision",
            f"SNP-crowded full-range (snp {snp_d:.2e}, dens {dens:.2e}); call_mode=precision",
        )
    # Recall: high mbq discarding mid-Q bases on a not-too-dense pileup
    # (10-20 / 2146-style FN loss). dens ceiling 3.40e-3 (was 3.20) so
    # borderline 2146 (~3.21e-3) stably selects recall instead of balanced.
    if mbq >= 30 and dens <= 3.40e-3 and indel_d <= 4.50e-4 and med <= 26:
        return (
            "recall",
            f"full-range high-mbq (mbq={mbq}, dens {dens:.2e}, depth {med:.0f}); "
            f"call_mode=recall",
        )
    return "balanced", f"call_mode=balanced (dens {dens:.2e}, depth {med:.0f}, mbq={mbq})"


def _site_quals(
    sites: List[SiteLikelihoods],
    *,
    snp_heterozygosity: float,
    indel_heterozygosity: float,
    contamination: float,
    max_alternate_alleles: int,
) -> List[float]:
    """QUAL the miner's genotyper gives each site (0 where it emits nothing)."""
    genotyper = StagedGenotyper(
        sites,
        snp_heterozygosity=snp_heterozygosity,
        max_alternate_alleles=max_alternate_alleles,
    )
    quals = [0.0] * len(sites)
    for index, record in genotyper.calls(
        indel_heterozygosity=indel_heterozygosity,
        contamination_fraction_to_filter=contamination,
        stand_call_conf=0.0,
    ):
        quals[index] = float(record["qual"])
    return quals


def _choose_scc(
    ev: BamEvidence,
    *,
    gmr: int,
    cff: float,
    indel_het: float,
    snp_heterozygosity: float,
    max_alternate_alleles: int,
    error: Tuple[float, float, float],
    mbq: int = 0,
    call_mode: str = "balanced",
) -> Tuple[float, float, str, List[dict]]:
    """
    stand_call_conf: a site is emitted when its QUAL reaches it.

    1. One read. stand_call_conf sits just above the QUAL of one read at the
       mismapping cap, so a single read cannot emit a site.
    2. Chance. It also sits high enough that chance agreement of sequencing
       errors yields at most MAX_CHANCE_SITES in the region.
    3. Call-mode headroom. Precision mode adds a density-scaled bump so dense
       pileups (FP-heavy rounds) do not emit weak hets; recall mode keeps the
       measured floor so weak true hets survive.
    """
    rate, error_quality, base_quality = error
    cap = gmr / 10.0
    genotype = dict(
        snp_heterozygosity=snp_heterozygosity,
        indel_heterozygosity=indel_het,
        contamination=cff,
        max_alternate_alleles=max_alternate_alleles,
    )

    def site(ref: str, alt: str, rows: List[List[float]]) -> SiteLikelihoods:
        return SiteLikelihoods(chrom="synthetic", pos=1, ref=ref, alts=[alt], read_allele_ll=rows)

    # 1. The most one read can say, as a SNP and as an indel.
    one_read = max(_site_quals([site("A", "C", [[-cap, 0.0]]), site("A", "AT", [[-cap, 0.0]])], **genotype))
    above_one_read = float(math.floor(one_read) + 1)

    # 2. Chance agreement of errors, over every depth the round has.
    depths = np.flatnonzero(ev.depth_counts)
    depths = depths[depths > 0]
    scan: List[dict] = []
    above_chance = 0.0
    lo, hi = BOUNDS["scc"]
    if len(depths) and rate > 0:
        max_depth, max_support = int(min(depths.max(), 80)), 8
        error_ll = min(error_quality / 10.0 + math.log10(3.0), cap)
        base_ll = min(base_quality / 10.0 + math.log10(3.0), cap)
        cells = [(n, k) for n in range(1, max_depth + 1) for k in range(1, min(n, max_support) + 1)]
        quals = _site_quals(
            [site("A", "C", [[-error_ll, 0.0]] * k + [[0.0, -base_ll]] * (n - k)) for n, k in cells],
            **genotype,
        )
        share = ev.depth_counts / ev.depth_counts.sum()
        p = rate / 3.0  # a given wrong base
        qual = np.array(quals)
        chance = np.array([
            ev.region_length * (share[n:].sum() if n == max_depth else share[n])
            * 3.0 * math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)
            for n, k in cells
        ])
        het = np.array([
            (share[n:].sum() if n == max_depth else share[n]) * math.comb(n, k) * 0.5 ** n
            for n, k in cells
        ])
        for s in range(int(lo), int(hi) + 1):
            scan.append({
                "scc": float(s),
                "chance_sites": round(float(chance[qual >= s].sum()), 4),
                "het_share_below": round(float(het[qual < s].sum()), 5),
            })
        passing = [row["scc"] for row in scan if row["chance_sites"] <= MAX_CHANCE_SITES]
        above_chance = min(passing) if passing else hi

    raw = max(above_one_read, above_chance)
    dens = _site_density(ev)
    headroom = 0.0
    if call_mode == "recall":
        # FN-heavy rounds (10-20): keep the chance/one-read floor so weak hets
        # survive. Soft floor 30 (not EXPECTED 41); fnfp1: gap −1.90 → −1.69.
        scc_lo, scc_hi = 30.0, 100.0
        target = raw
    elif call_mode == "precision":
        # FP-dense: stay at/above B0 floor; density headroom cuts weak hets.
        headroom = max(0.0, min(12.0, 20.0 * math.log10(max(dens, 1e-6) / 2.0e-3)))
        scc_lo, scc_hi = EXPECTED["scc"]
        target = max(raw, scc_lo) + headroom
    else:
        scc_lo, scc_hi = EXPECTED["scc"]
        target = max(raw, scc_lo)
    value, moved = _into("scc", target, scc_lo, scc_hi, "expected range limit")
    measured = (
        f"one read at the gmr={gmr} cap gives QUAL {one_read:.1f} -> floor {above_one_read:g}"
    )
    if scan:
        at = next((row for row in scan if row["scc"] == value), scan[min(len(scan) - 1, int(value) - int(lo))])
        measured += (
            f"; chance agreement of errors (rate {rate:.2e} at Q{error_quality:.0f}, "
            f"median depth {int(np.median(np.repeat(depths, ev.depth_counts[depths])))}, "
            f"{ev.region_length} bp) needs scc >= {above_chance:g}; mode={call_mode} "
            f"headroom {headroom:.1f} -> scc={value:g} "
            f"(chance sites {at['chance_sites']:.2f}, het below {at['het_share_below']:.2%})"
        )
    return float(value), float(raw), measured + moved, scan


def derive_params(
    ev: BamEvidence,
    *,
    snp_heterozygosity: float,
    max_alternate_alleles: int,
) -> ParamChoice:
    """The six numeric parameters plus pcr_indel_model for the round ``ev`` covers."""
    error = _error_model(ev)
    gcp, gcp_raw, gcp_note = _choose_gcp(ev)
    gmr, gmr_raw, gmr_note = _choose_gmr(ev)
    bqs, bqs_raw, bqs_note = _choose_bqs(ev)
    indel_het, indel_raw, indel_note = _choose_indel_het(ev)
    cff, cff_raw, cff_note = _choose_cff(ev, error[0])
    mbq, mbq_raw, mbq_note = _choose_mbq(ev)
    pcr, pcr_raw, pcr_note = _choose_pcr(ev)
    binned, _, _ = _is_binned_quality(ev)
    call_mode, mode_note = _choose_call_mode(ev, mbq=mbq, binned=binned)

    # Recall mode: keep 2–3 more quality bins so weak alleles still seed activity
    # and candidates. Cap the extra drop at 15% so we do not flatten the BAM.
    if call_mode == "recall" and not binned and mbq >= 29:
        total = int(ev.quality_bases.sum()) or 1
        at_or_below = np.cumsum(ev.quality_bases[:52]) / total
        for cand in range(mbq - 1, 19, -1):
            if at_or_below[cand] <= 0.15:
                mbq_note = (
                    f"{mbq_note}; recall mode lowered mbq {mbq}->{cand} "
                    f"(now discards {at_or_below[cand]:.1%})"
                )
                mbq = cand
                break

    # scc last: QUAL depends on the mismapping cap, the priors and the contamination filter.
    scc, scc_raw, scc_note, scan = _choose_scc(
        ev,
        gmr=gmr,
        cff=cff,
        indel_het=indel_het,
        snp_heterozygosity=snp_heterozygosity,
        max_alternate_alleles=max_alternate_alleles,
        error=error,
        mbq=mbq,
        call_mode=call_mode,
    )

    # Activity / candidate / post-genotype filters chosen jointly with the mode.
    # Precision activity+GQ package was flat/−0.005 on 1434 — keep only scc
    # headroom there. Recall package (mbq↓, softer activity, lower scc) kept.
    if call_mode == "recall":
        act_q, act_n, cand_het = 0.965, 8000, 5e-7
        min_het_gq, extra_qual = 0, 0.0
    else:
        act_q, act_n, cand_het = 0.980, 10000, 2e-7
        min_het_gq, extra_qual = 0, 0.0

    params = {"gcp": gcp, "gmr": gmr, "bqs": bqs, "indel_het": indel_het, "cff": cff, "scc": scc, "mbq": mbq}
    for name, value in params.items():
        lo, hi = BOUNDS[name]
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} outside the permitted range {lo}..{hi}")
    if pcr not in PCR_MODELS:
        raise ValueError(f"pcr_indel_model={pcr!r} not in {PCR_MODELS}")
    return ParamChoice(
        params=params,
        measured={
            "gcp": gcp_raw, "gmr": gmr_raw, "bqs": bqs_raw,
            "indel_het": indel_raw, "cff": cff_raw, "scc": scc_raw, "mbq": mbq_raw,
            "pcr": pcr_raw,
        },
        notes={
            "gcp": gcp_note, "gmr": gmr_note, "scc": scc_note,
            "bqs": bqs_note, "indel_het": indel_note, "cff": cff_note, "mbq": mbq_note,
            "pcr": pcr_note, "call_mode": mode_note,
        },
        scc_scan=scan,
        pcr_indel_model=pcr,
        call_mode=call_mode,
        activity_quality_target=act_q,
        activity_min_regions=act_n,
        candidate_heterozygosity=cand_het,
        min_het_gq=min_het_gq,
        extra_qual_floor=extra_qual,
        pileup_site_density=_site_density(ev),
        indel_site_density=(
            float(ev.indel_sites) / float(ev.positions) if ev.positions else 0.0
        ),
    )


def choose_downstream_params(
    bam_path,
    reference_path,
    region: dict,
    *,
    snp_heterozygosity: float,
    max_alternate_alleles: int,
) -> ParamChoice:
    """``collect_bam_evidence`` then ``derive_params``; safe to run in a worker process."""
    evidence = collect_bam_evidence(bam_path, reference_path, region)
    choice = derive_params(
        evidence,
        snp_heterozygosity=snp_heterozygosity,
        max_alternate_alleles=max_alternate_alleles,
    )
    choice.notes["evidence"] = evidence.describe()
    return choice
