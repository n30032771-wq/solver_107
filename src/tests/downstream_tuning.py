"""
Truth-free choice of the six downstream HaplotypeCaller parameters for one round.

    pair_hmm_gap_continuation_penalty        gcp        int    1-10
    phred_scaled_global_read_mismapping_rate gmr        int    10-60
    base_quality_score_threshold             bqs        int    10-50 (see BOUNDS)
    indel_heterozygosity                     indel_het  float  1e-5 - 1e-3
    contamination_fraction_to_filter         cff        float  0.0-0.5
    stand_call_conf                          scc        float  0-100

Nothing here reads a truth or mutation file. A combination is judged by an
*expected* ADV2 score built from the round's own reads:

1. Read support. PairHMM is run once with HaplotypeCaller's default values of
   the three likelihood parameters (``JUDGE``). At every candidate site this
   gives, per allele, the number of reads that clearly prefer it. Every
   combination is judged against this one count, so a setting cannot make its
   own calls look better by making each read fit each haplotype.
2. Call model. A three-component mixture over (reads for the called allele,
   informative reads at the site) is fitted by EM on the most permissive call
   set: an artifact component with low allele balance, a heterozygous one near
   one half and a homozygous one near one, plus one binary feature per variant
   type (transition/transversion for SNPs, tandem-repeat context for indels).
   It gives each call a probability of being a real variant with the called
   zygosity. No labels are involved.
3. Expected ADV2. Summing those probabilities per ADV2 difficulty class gives
   expected TP and FP counts; expected FN is what is left of the class's
   expected true total. They go through the published ADV2 formula (class
   weights, F1 per class, germline decay). That number is the objective.

``search`` is a nested coordinate descent: the PairHMM parameters (each value
costs a PairHMM run) on the outside, the three genotyping parameters (cheap,
staged in ``gatk_hc.genotyping.StagedGenotyper``) on the inside.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pysam

import test_connect  # noqa: F401  (puts the package on sys.path)
from gatk_hc.genotyping import SPAN_DEL, SiteLikelihoods, StagedGenotyper

try:  # scipy is optional; math.lgamma gives the same numbers, only slower
    from scipy.special import gammaln as _gammaln
except ImportError:  # pragma: no cover
    _gammaln = np.vectorize(math.lgamma, otypes=[float])

# Permitted ranges. base_quality_score_threshold is allowed up to 60 by the
# task, but the validator rejects a config above 50 (templates/tool_params.py),
# so the search stays inside both.
BOUNDS = {
    "gcp": (1, 10),
    "gmr": (10, 60),
    "bqs": (10, 50),
    "indel_het": (0.00001, 0.001),
    "cff": (0.0, 0.5),
    "scc": (0.0, 100.0),
}

# The miner's values before this search existed: where the descent starts.
START = {"gcp": 1, "gmr": 10, "bqs": 10, "indel_het": 0.00001, "cff": 0.0, "scc": 20.0}

# HaplotypeCaller's own defaults for the PairHMM parameters: the setting whose
# read-to-allele assignment every call is judged by.
JUDGE = {"gcp": 10, "gmr": 45, "bqs": 18}

GCP_GRID = (1, 2, 3, 5, 10)
GMR_GRID = (60, 45, 30, 15)
SCC_GRID = (0.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0)
SCC_REFINE_STEP = 5.0
INDEL_HET_GRID = (0.00001, 0.0000316, 0.0001, 0.000316, 0.001)

# The most permissive genotyping setting: the call set the model is fitted on.
PERMISSIVE = {"indel_het": BOUNDS["indel_het"][1], "cff": 0.0, "scc": 0.0}

# Published ADV2 constants (SN107 utils/scoring.py). Formula only, no round data.
CLASS_WEIGHTS = {
    "snp_hom": 0.02,
    "snp_het": 0.18,
    "indel_1bp": 0.40,
    "indel_2_3bp": 0.16,
    "indel_4_7bp": 0.10,
    "indel_8bp": 0.14,
}
CORE_WEIGHT = 0.70
GERMLINE_WEIGHT = 0.30
GERMLINE_FP_SCALE = 8.0
# Synthetic targets the germline FP rate is divided by. The platform announces
# the round's count (``num_mutations`` in the round status); pass it to
# ``search`` when it is known.
DEFAULT_NUM_TARGETS = 600

# AlleleLikelihoods.LOG_10_INFORMATIVE_THRESHOLD: a read supports its best
# allele only when it beats the runner-up by this much.
INFORMATIVE_MARGIN = 0.2
# base_quality_score_threshold flattens every base below it to the minimum
# quality; a value that flattens most bases throws the qualities away.
MAX_FLATTENED_FRACTION = 0.5
MAX_BQS_LEVELS = 5


# ── BAM features ─────────────────────────────────────────────────────────────

@dataclass
class BamFeatures:
    quality_fractions: Dict[int, float]
    read_length: int
    depth: float
    mapq60_fraction: float

    @property
    def binned_qualities(self) -> bool:
        return sum(1 for f in self.quality_fractions.values() if f >= 0.001) <= 8

    def flattened_fraction(self, threshold: int) -> float:
        """Share of bases a base_quality_score_threshold of ``threshold`` flattens."""
        return sum(f for q, f in self.quality_fractions.items() if q < threshold)

    def bqs_levels(self) -> List[int]:
        """
        The thresholds worth a PairHMM run on this BAM.

        Two thresholds with no quality value between them flatten the same
        bases and give the same likelihoods, so one value per distinct effect
        is enough. With many quality values, keep those that double the
        flattened share each time.
        """
        lo, hi = BOUNDS["bqs"]
        present = sorted(q for q, f in self.quality_fractions.items() if f >= 0.001)
        levels = [lo]
        for q in present:
            t = q + 1
            if lo < t <= hi and self.flattened_fraction(t) <= MAX_FLATTENED_FRACTION:
                levels.append(t)
        if len(levels) > MAX_BQS_LEVELS:
            picked = [lo]
            target = max(2.0 * self.flattened_fraction(lo), 0.02)
            for t in levels[1:]:
                if self.flattened_fraction(t) >= target:
                    picked.append(t)
                    target = 2.0 * self.flattened_fraction(t)
                if len(picked) == MAX_BQS_LEVELS:
                    break
            levels = picked
        return levels

    def cff_grid(self) -> List[float]:
        """
        Contamination fractions that remove 0, 1, 2, 3, 4 and 6 reads at this depth.

        Downsampling removes ``int(reads * cff)`` reads per site, so the
        fractions that matter are multiples of one over the depth.
        """
        lo, hi = BOUNDS["cff"]
        depth = max(4.0, self.depth)
        grid = {lo}
        for removed in (1, 2, 3, 4, 6):
            grid.add(round(min(hi, (removed + 0.5) / depth), 3))
        return sorted(grid)

    def describe(self) -> str:
        return (
            f"depth={self.depth:.1f} read_length={self.read_length} "
            f"mapq60={self.mapq60_fraction:.3f} "
            f"qualities={'binned' if self.binned_qualities else 'full-range'} "
            f"bqs_levels={self.bqs_levels()} cff_grid={self.cff_grid()}"
        )

    def as_dict(self) -> dict:
        return {
            "depth": round(self.depth, 2),
            "read_length": self.read_length,
            "mapq60_fraction": round(self.mapq60_fraction, 4),
            "binned_qualities": self.binned_qualities,
            "quality_fractions": {str(q): round(f, 5) for q, f in sorted(self.quality_fractions.items())},
            "bqs_levels": self.bqs_levels(),
            "cff_grid": self.cff_grid(),
        }


def collect_bam_features(
    bam_path,
    reference_path,
    region: dict,
    *,
    # n_windows: int = 1500,
    window: int = 2000,
    reads_per_window: int = 1500,
) -> BamFeatures:
    """Base-quality spectrum, depth and read length from evenly spaced windows."""
    del reference_path
    chrom, start, end = str(region["chr"]), int(region["start"]), int(region["end"])
    quals: Counter = Counter()
    lengths: Counter = Counter()
    n_reads = n_mapq60 = n_in_windows = 0
    # step = max(window, (end - start) // n_windows)
    step = 2500
    n_used = 0
    with pysam.AlignmentFile(str(bam_path)) as bam:
        for w_start in range(start, end - window, step):
            n_used += 1
            n_in_windows += bam.count(chrom, w_start, w_start + window)
            for i, read in enumerate(bam.fetch(chrom, w_start, w_start + window)):
                if i >= reads_per_window:
                    break
                if read.is_unmapped or read.is_secondary or read.is_supplementary:
                    continue
                n_reads += 1
                n_mapq60 += read.mapping_quality >= 60
                lengths[read.query_length] += 1
                if read.query_qualities is not None:
                    quals.update(read.query_qualities)
    if not n_reads or not quals:
        raise ValueError(f"no reads sampled from {bam_path}")
    total = sum(quals.values())
    read_length = lengths.most_common(1)[0][0]
    depth = n_in_windows * read_length / (max(1, n_used) * (window + read_length))
    return BamFeatures(
        quality_fractions={int(q): c / total for q, c in quals.items()},
        read_length=int(read_length),
        depth=float(depth),
        mapq60_fraction=n_mapq60 / n_reads,
    )


# ── what the reads say about one call ────────────────────────────────────────

def informative_counts(read_allele_ll: Sequence[Sequence[float]]) -> List[int]:
    """Reads per allele, counting a read only when its best allele is clearly best."""
    if not read_allele_ll:
        return []
    n_allele = len(read_allele_ll[0])
    counts = [0] * n_allele
    if n_allele == 2:
        for a, b in read_allele_ll:
            d = a - b
            if d > INFORMATIVE_MARGIN:
                counts[0] += 1
            elif d < -INFORMATIVE_MARGIN:
                counts[1] += 1
        return counts
    for row in read_allele_ll:
        best = max(range(n_allele), key=row.__getitem__)
        second = max(row[i] for i in range(n_allele) if i != best)
        if row[best] - second > INFORMATIVE_MARGIN:
            counts[best] += 1
    return counts


def _trim(ref: str, alt: str) -> Tuple[str, str]:
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt = ref[1:], alt[1:]
    return ref, alt


_TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def _indel_class(length: int) -> str:
    if length >= 8:
        return "indel_8bp"
    if length >= 4:
        return "indel_4_7bp"
    if length >= 2:
        return "indel_2_3bp"
    return "indel_1bp"


def _in_repeat(ref: str, alt: str, downstream: str) -> bool:
    """True when the inserted/deleted sequence continues as a tandem repeat in the reference."""
    moved = alt[len(ref):] if len(alt) > len(ref) else ref[len(alt):]
    if not moved:
        return False
    unit = moved
    for period in range(1, len(moved) // 2 + 1):
        if len(moved) % period == 0 and moved[:period] * (len(moved) // period) == moved:
            unit = moved[:period]
            break
    copies = 0
    while downstream[copies * len(unit):(copies + 1) * len(unit)] == unit:
        copies += 1
    return copies >= 3 and copies * len(unit) >= 5


@dataclass(frozen=True)
class CallEvidence:
    group: str       # "snp" or "indel": which mixture the call belongs to
    cls: str         # ADV2 difficulty class of the call as called
    called_hom: bool  # no reference allele in the called genotype
    k: int           # informative reads for the called alt allele(s)
    n: int           # informative reads at the site
    flag: int        # transition (SNP) / tandem-repeat context (indel)


class ReadSupport:
    """Reads per allele at every candidate site, counted under one PairHMM setting."""

    _CONTEXT = 48

    def __init__(self, sites: Sequence[SiteLikelihoods], reference_path) -> None:
        self._support: Dict[Tuple[str, int, str], Tuple[int, Dict[str, int]]] = {}
        for site in sites:
            counts = informative_counts(site.read_allele_ll)
            self._support[(site.chrom, site.pos, site.ref)] = (
                sum(counts),
                dict(zip(site.alts, counts[1:])),
            )
        self._fasta = pysam.FastaFile(str(reference_path))
        self._memo: Dict[tuple, Optional[CallEvidence]] = {}

    def close(self) -> None:
        self._fasta.close()

    def describe(self, site: SiteLikelihoods, record: dict) -> Optional[CallEvidence]:
        """Evidence for one emitted record; None for a record with no real alt allele."""
        key = (site.chrom, site.pos, site.ref, tuple(record["alts"]), record["gt"])
        if key in self._memo:
            return self._memo[key]
        called = []
        for a in record["gt"]:
            if a > 0:
                allele = record["alts"][a - 1]
                if allele not in called:
                    called.append(allele)
        real = [a for a in called if a != SPAN_DEL]
        evidence: Optional[CallEvidence] = None
        if real:
            # A site or allele the judging run never saw has no reads for it.
            n, by_alt = self._support.get((site.chrom, site.pos, site.ref), (0, {}))
            k = sum(by_alt.get(a, 0) for a in called)
            ref, alt = _trim(site.ref, real[0])
            called_hom = 0 not in record["gt"]
            if len(ref) == len(alt):
                group = "snp"
                cls = "snp_hom" if record["gt"][0] == record["gt"][1] else "snp_het"
                flag = int((ref[:1], alt[:1]) in _TRANSITIONS)
            else:
                group = "indel"
                cls = _indel_class(abs(len(ref) - len(alt)))
                downstream = self._fasta.fetch(
                    site.chrom, site.pos, site.pos + self._CONTEXT
                ).upper()
                flag = int(_in_repeat(site.ref, real[0], downstream))
            evidence = CallEvidence(group, cls, called_hom, k, n, flag)
        self._memo[key] = evidence
        return evidence


# ── the mixture model ────────────────────────────────────────────────────────

def _log_beta_binomial(k: np.ndarray, n: np.ndarray, mean: float, concentration: float) -> np.ndarray:
    a = mean * concentration
    b = (1.0 - mean) * concentration
    return (
        _gammaln(n + 1.0) - _gammaln(k + 1.0) - _gammaln(n - k + 1.0)
        + _gammaln(k + a) + _gammaln(n - k + b) - _gammaln(n + a + b)
        + _gammaln(a + b) - _gammaln(a) - _gammaln(b)
    )


_GRIDS = {
    # (mean allele balance, concentration) candidates per component.
    "artifact": [(m, c) for m in (0.04, 0.07, 0.10, 0.14, 0.18, 0.23, 0.30) for c in (3.0, 6.0, 12.0, 25.0, 60.0)],
    "het": [(m, c) for m in (0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52) for c in (15.0, 30.0, 60.0, 120.0, 250.0, 1000.0)],
    "hom": [(m, c) for m in (0.95, 0.975, 0.988, 0.994, 0.997) for c in (30.0, 100.0, 1000.0)],
}
_STATES = ("artifact", "het", "hom")
_INITIAL = {"artifact": (0.10, 12.0), "het": (0.48, 120.0), "hom": (0.988, 100.0)}
_INITIAL_WEIGHTS = {"artifact": 0.05, "het": 0.60, "hom": 0.35}
_EM_ITERATIONS = 200
_EM_TOLERANCE = 1e-6


@dataclass
class GroupModel:
    """Fitted mixture for one variant type."""

    weights: Dict[str, float]
    shapes: Dict[str, Tuple[float, float]]
    flag_real: float      # P(flag | het or hom)
    flag_artifact: float  # P(flag | artifact)
    n_calls: int
    _memo: Dict[Tuple[int, int, int], Tuple[float, float, float]] = field(default_factory=dict, repr=False)

    def posterior(self, k: int, n: int, flag: int) -> Tuple[float, float, float]:
        """P(artifact), P(true het), P(true hom) for a call with this support."""
        key = (k, n, flag)
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        ka, na = np.array([float(k)]), np.array([float(n)])
        logs = []
        for state in _STATES:
            mean, conc = self.shapes[state]
            p_flag = self.flag_artifact if state == "artifact" else self.flag_real
            logs.append(
                math.log(self.weights[state])
                + float(_log_beta_binomial(ka, na, mean, conc)[0])
                + math.log(p_flag if flag else 1.0 - p_flag)
            )
        top = max(logs)
        probs = [math.exp(v - top) for v in logs]
        total = sum(probs)
        out = (probs[0] / total, probs[1] / total, probs[2] / total)
        self._memo[key] = out
        return out

    def as_dict(self) -> dict:
        return {
            "n_calls": self.n_calls,
            "weights": {s: round(w, 4) for s, w in self.weights.items()},
            "shapes": {s: list(v) for s, v in self.shapes.items()},
            "flag_real": round(self.flag_real, 4),
            "flag_artifact": round(self.flag_artifact, 4),
        }


def fit_group_model(evidence: Iterable[CallEvidence]) -> GroupModel:
    """EM for the three-component mixture over (k, n, flag). Unsupervised."""
    tally = Counter((e.k, e.n, e.flag) for e in evidence)
    n_calls = sum(tally.values())
    if n_calls < 50:
        # Too few calls to fit anything: fall back to the starting shapes.
        return GroupModel(dict(_INITIAL_WEIGHTS), dict(_INITIAL), 0.5, 0.5, n_calls)
    keys = list(tally)
    k = np.array([t[0] for t in keys], dtype=float)
    n = np.array([t[1] for t in keys], dtype=float)
    flag = np.array([t[2] for t in keys], dtype=float)
    w = np.array([tally[t] for t in keys], dtype=float)

    tables = {
        state: np.stack([_log_beta_binomial(k, n, m, c) for m, c in grid])
        for state, grid in _GRIDS.items()
    }
    choice = {state: _GRIDS[state].index(_INITIAL[state]) for state in _STATES}
    weights = dict(_INITIAL_WEIGHTS)
    flag_real = float(np.clip((w * flag).sum() / w.sum(), 0.02, 0.98))
    flag_artifact = flag_real

    previous = -math.inf
    for _ in range(_EM_ITERATIONS):
        log_joint = np.stack(
            [
                math.log(weights[state])
                + tables[state][choice[state]]
                + np.where(
                    flag > 0,
                    math.log(flag_artifact if state == "artifact" else flag_real),
                    math.log(1.0 - (flag_artifact if state == "artifact" else flag_real)),
                )
                for state in _STATES
            ]
        )
        top = log_joint.max(axis=0)
        log_total = top + np.log(np.exp(log_joint - top).sum(axis=0))
        resp = np.exp(log_joint - log_total)
        loglik = float((w * log_total).sum())

        mass = (resp * w).sum(axis=1)
        # One pseudo-call per component keeps a weight from collapsing to zero.
        for i, state in enumerate(_STATES):
            weights[state] = float((mass[i] + 1.0) / (w.sum() + len(_STATES)))
            choice[state] = int(np.argmax(tables[state] @ (resp[i] * w)))
        real = (resp[1] + resp[2]) * w
        flag_real = float(np.clip(((real * flag).sum() + 1.0) / (real.sum() + 2.0), 0.02, 0.98))
        art = resp[0] * w
        flag_artifact = float(np.clip(((art * flag).sum() + 1.0) / (art.sum() + 2.0), 0.02, 0.98))

        if abs(loglik - previous) <= _EM_TOLERANCE * max(1.0, abs(loglik)):
            break
        previous = loglik

    return GroupModel(
        weights=weights,
        shapes={state: _GRIDS[state][choice[state]] for state in _STATES},
        flag_real=flag_real,
        flag_artifact=flag_artifact,
        n_calls=n_calls,
    )


@dataclass
class CallModel:
    groups: Dict[str, GroupModel]

    def p_correct(self, e: CallEvidence) -> float:
        """Probability the call is a true variant with the called zygosity."""
        _, p_het, p_hom = self.groups[e.group].posterior(e.k, e.n, e.flag)
        return p_hom if e.called_hom else p_het

    def p_states(self, e: CallEvidence) -> Tuple[float, float, float]:
        return self.groups[e.group].posterior(e.k, e.n, e.flag)


def fit_call_model(evidence: Sequence[CallEvidence]) -> CallModel:
    return CallModel(
        groups={
            group: fit_group_model([e for e in evidence if e.group == group])
            for group in ("snp", "indel")
        }
    )


# ── expected ADV2 ────────────────────────────────────────────────────────────

def expected_counts(evidence: Iterable[Optional[CallEvidence]], model: CallModel) -> Dict[str, List[float]]:
    """Expected [TP, FP] per ADV2 class for one emitted call set."""
    out = {cls: [0.0, 0.0] for cls in CLASS_WEIGHTS}
    for e in evidence:
        if e is None:
            continue
        p = model.p_correct(e)
        slot = out[e.cls]
        slot[0] += p
        slot[1] += 1.0 - p
    return out


def expected_truth(evidence: Iterable[Optional[CallEvidence]], model: CallModel) -> Dict[str, float]:
    """Expected number of true variants per ADV2 class among the permissive calls."""
    out = {cls: 0.0 for cls in CLASS_WEIGHTS}
    for e in evidence:
        if e is None:
            continue
        _, p_het, p_hom = model.p_states(e)
        if e.group == "snp":
            out["snp_het"] += p_het
            out["snp_hom"] += p_hom
        else:
            out[e.cls] += p_het + p_hom
    return out


def expected_adv2(
    counts: Dict[str, Sequence[float]],
    truth: Dict[str, float],
    num_targets: float = DEFAULT_NUM_TARGETS,
) -> float:
    """The ADV2 formula applied to expected counts."""
    core = weight = 0.0
    fp_total = 0.0
    for cls, w in CLASS_WEIGHTS.items():
        tp, fp = counts[cls]
        fp_total += fp
        total = max(truth.get(cls, 0.0), tp)
        if total <= 0.0:
            if fp <= 0.0:
                continue
            weight += w  # calls in a class with no true variants: F1 of zero
            continue
        fn = total - tp
        core += w * (2.0 * tp / (2.0 * tp + fp + fn))
        weight += w
    if weight <= 0.0:
        return 0.0
    germline = math.exp(-(fp_total / max(1.0, float(num_targets))) / GERMLINE_FP_SCALE)
    return 100.0 * (CORE_WEIGHT * core / weight + GERMLINE_WEIGHT * germline)


# ── search ───────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    best: dict
    trials: List[dict]
    notes: List[str]

    @property
    def n_trials(self) -> int:
        return len(self.trials)


def _check_bounds(params: dict) -> None:
    for name, (lo, hi) in BOUNDS.items():
        if not lo <= params[name] <= hi:
            raise ValueError(f"{name}={params[name]} outside [{lo}, {hi}]")


def _titv(evidence: Iterable[CallEvidence]) -> Optional[float]:
    ti = tv = 0
    for e in evidence:
        if e.group == "snp":
            ti += e.flag
            tv += 1 - e.flag
    return ti / tv if tv else None


class _Search:
    def __init__(
        self,
        *,
        site_likelihoods: Callable[[int, int, int], Sequence[SiteLikelihoods]],
        features: BamFeatures,
        reference_path,
        snp_heterozygosity: float,
        max_alternate_alleles: int,
        num_targets: float,
        on_trial: Optional[Callable[[dict, List[dict]], None]],
        log: Callable[[str], None],
        max_pairhmm_runs: int,
        budget_seconds: Optional[float],
    ) -> None:
        self.site_likelihoods = site_likelihoods
        self.features = features
        self.reference_path = reference_path
        self.snp_heterozygosity = snp_heterozygosity
        self.max_alternate_alleles = max_alternate_alleles
        self.num_targets = num_targets
        self.on_trial = on_trial
        self.log = log
        self.max_pairhmm_runs = max_pairhmm_runs
        self.deadline = time.time() + budget_seconds if budget_seconds else None

        self.trials: List[dict] = []
        self.notes: List[str] = []
        self.outer_done: Dict[Tuple[int, int, int], dict] = {}  # outer key -> best inner params
        self.cff_grid = features.cff_grid()

        # Fixed for the whole search once the judging run is in.
        self.support: Optional[ReadSupport] = None
        self.model: Optional[CallModel] = None
        self.truth: Dict[str, float] = {}

        # The PairHMM setting currently in memory.
        self._outer: Optional[Tuple[int, int, int]] = None
        self._genotyper: Optional[StagedGenotyper] = None
        self._inner_memo: Dict[Tuple[float, float, float], dict] = {}

    def objective(self, trial: dict) -> float:
        return trial["objective"]

    def out_of_budget(self) -> bool:
        if len(self.outer_done) >= self.max_pairhmm_runs:
            return True
        return self.deadline is not None and time.time() > self.deadline

    def _genotyper_for(self, sites: Sequence[SiteLikelihoods]) -> StagedGenotyper:
        return StagedGenotyper(
            sites,
            snp_heterozygosity=self.snp_heterozygosity,
            max_alternate_alleles=self.max_alternate_alleles,
        )

    # ── the judging run: read support, call model, expected true totals ──
    def fit(self) -> None:
        outer = (JUDGE["gcp"], JUDGE["gmr"], JUDGE["bqs"])
        sites = self.site_likelihoods(*outer)
        self.support = ReadSupport(sites, self.reference_path)
        self._outer, self._genotyper, self._inner_memo = outer, self._genotyper_for(sites), {}
        calls = self._genotyper.calls(
            indel_heterozygosity=PERMISSIVE["indel_het"],
            contamination_fraction_to_filter=PERMISSIVE["cff"],
            stand_call_conf=PERMISSIVE["scc"],
        )
        described = [self.support.describe(self._genotyper.sites[i], r) for i, r in calls]
        usable = [e for e in described if e is not None]
        self.model = fit_call_model(usable)
        self.truth = expected_truth(usable, self.model)

        doubtful = [e for e in usable if self.model.p_correct(e) < 0.5]
        confident = [e for e in usable if self.model.p_correct(e) >= 0.9]
        titv_low, titv_high = _titv(doubtful), _titv(confident)
        self.notes.append(
            "call model (fitted on gcp={gcp} gmr={gmr} bqs={bqs}, {n} permissive calls): ".format(
                n=len(usable), **JUDGE
            )
            + "; ".join(f"{g} {m.as_dict()}" for g, m in self.model.groups.items())
        )
        self.notes.append(
            "expected true variants per class: "
            + ", ".join(f"{cls}={v:.0f}" for cls, v in self.truth.items())
        )
        # A label-free check of the model: real SNPs are transition-rich, errors are not.
        self.notes.append(
            "Ti/Tv of SNP calls with P(correct)<0.5: "
            + (f"{titv_low:.2f}" if titv_low is not None else "n/a")
            + f" ({sum(e.group == 'snp' for e in doubtful)} calls); with P(correct)>=0.9: "
            + (f"{titv_high:.2f}" if titv_high is not None else "n/a")
            + f" ({sum(e.group == 'snp' for e in confident)} calls)"
        )
        for note in self.notes:
            self.log(note)
        self._record(PERMISSIVE, calls, described, stage="model-fit")

    # ── one PairHMM setting ──
    def _open_outer(self, outer: Tuple[int, int, int]) -> None:
        if self._outer == outer:
            return  # the judging run is still in memory
        self._genotyper = None  # free the previous setting before loading the next
        self._genotyper = self._genotyper_for(self.site_likelihoods(*outer))
        self._outer, self._inner_memo = outer, {}

    def _record(self, inner: dict, calls, described, stage: str) -> dict:
        gcp, gmr, bqs = self._outer
        params = {
            "gcp": gcp, "gmr": gmr, "bqs": bqs,
            "indel_het": float(inner["indel_het"]),
            "cff": float(inner["cff"]),
            "scc": float(inner["scc"]),
        }
        _check_bounds(params)
        counts = expected_counts(described, self.model)
        trial = {
            "trial": len(self.trials),
            "stage": stage,
            "params": params,
            "n_calls": len(calls),
            "expected": {cls: [round(v[0], 3), round(v[1], 3)] for cls, v in counts.items()},
            "objective": round(expected_adv2(counts, self.truth, self.num_targets), 5),
        }
        self.trials.append(trial)
        self._inner_memo[(params["indel_het"], params["cff"], params["scc"])] = trial
        if self.on_trial is not None:
            self.on_trial(dict(trial), [r for _, r in calls])
        return trial

    def _trial(self, inner: dict, stage: str) -> dict:
        key = (float(inner["indel_het"]), float(inner["cff"]), float(inner["scc"]))
        hit = self._inner_memo.get(key)
        if hit is not None:
            return hit
        calls = self._genotyper.calls(
            indel_heterozygosity=key[0],
            contamination_fraction_to_filter=key[1],
            stand_call_conf=key[2],
        )
        described = [self.support.describe(self._genotyper.sites[i], r) for i, r in calls]
        return self._record(inner, calls, described, stage)

    def _line(self, current: dict, name: str, values: Sequence[float]) -> dict:
        """Try every value of one genotyping parameter; move to the best."""
        best, best_score = current, self.objective(self._trial(current, f"inner:{name}"))
        for value in values:
            candidate = dict(current, **{name: value})
            score = self.objective(self._trial(candidate, f"inner:{name}"))
            if score > best_score + 1e-9:
                best, best_score = candidate, score
        return best

    def _inner(self, start: dict, passes: int) -> dict:
        current = dict(start)
        for _ in range(passes):
            before = dict(current)
            current = self._line(current, "scc", SCC_GRID)
            current = self._line(current, "indel_het", INDEL_HET_GRID)
            current = self._line(current, "cff", self.cff_grid)
            if current == before:
                break
        lo, hi = BOUNDS["scc"]
        around = [
            s for s in (current["scc"] - SCC_REFINE_STEP, current["scc"] + SCC_REFINE_STEP)
            if lo <= s <= hi
        ]
        return self._line(current, "scc", around)

    def evaluate_outer(self, outer: Tuple[int, int, int], start_inner: dict, passes: int) -> None:
        if outer in self.outer_done:
            return
        t0 = time.time()
        self._open_outer(outer)
        best_inner = self._inner(start_inner, passes)
        self.outer_done[outer] = best_inner
        self.log(
            f"gcp={outer[0]} gmr={outer[1]} bqs={outer[2]}: best inner "
            f"indel_het={best_inner['indel_het']:g} cff={best_inner['cff']:g} scc={best_inner['scc']:g} "
            f"objective={self.outer_score(outer):.4f} ({time.time() - t0:.0f}s, {len(self.trials)} trials so far)"
        )

    def outer_score(self, outer: Tuple[int, int, int]) -> float:
        return max(
            self.objective(t) for t in self.trials
            if (t["params"]["gcp"], t["params"]["gmr"], t["params"]["bqs"]) == outer
        )

    def best_trial(self) -> dict:
        return max(self.trials, key=self.objective)

    def run(self, start: dict) -> SearchResult:
        outer = {"gcp": int(start["gcp"]), "gmr": int(start["gmr"]), "bqs": int(start["bqs"])}
        inner = {k: float(start[k]) for k in ("indel_het", "cff", "scc")}
        key = lambda o: (o["gcp"], o["gmr"], o["bqs"])  # noqa: E731

        self.fit()
        self.evaluate_outer(key(JUDGE), inner, passes=2)
        self.evaluate_outer(key(outer), inner, passes=2)
        if self.outer_score(key(JUDGE)) > self.outer_score(key(outer)):
            outer = dict(JUDGE)

        lines = (("bqs", self.features.bqs_levels()), ("gmr", GMR_GRID), ("gcp", GCP_GRID))
        for _ in range(2):
            moved = False
            for name, values in lines:
                candidates = [dict(outer, **{name: int(v)}) for v in values]
                for candidate in candidates:
                    if key(candidate) in self.outer_done:
                        continue
                    if self.out_of_budget():
                        self.notes.append(f"budget reached before {name}={candidate[name]}")
                        break
                    # Warm start from the best genotyping setting found so far.
                    warm = self.best_trial()["params"]
                    self.evaluate_outer(
                        key(candidate),
                        {k: warm[k] for k in ("indel_het", "cff", "scc")},
                        passes=1,
                    )
                done = [c for c in candidates if key(c) in self.outer_done]
                best = max(done + [outer], key=lambda c: self.outer_score(key(c)))
                if self.outer_score(key(best)) > self.outer_score(key(outer)) + 1e-9:
                    outer, moved = best, True
            if not moved or self.out_of_budget():
                break

        self.support.close()
        return SearchResult(best=dict(self.best_trial()), trials=self.trials, notes=self.notes)


def search(
    *,
    site_likelihoods: Callable[[int, int, int], Sequence[SiteLikelihoods]],
    features: BamFeatures,
    reference_path,
    snp_heterozygosity: float,
    max_alternate_alleles: int,
    num_targets: float = DEFAULT_NUM_TARGETS,
    start: Optional[dict] = None,
    on_trial: Optional[Callable[[dict, List[dict]], None]] = None,
    log: Callable[[str], None] = print,
    max_pairhmm_runs: int = 24,
    budget_seconds: Optional[float] = None,
) -> SearchResult:
    """
    Nested coordinate descent over the six parameters, maximising expected ADV2.

    ``site_likelihoods(gcp, gmr, bqs)`` runs PairHMM with those values and
    returns ``gatk_hc.genotyping.collect_site_likelihoods`` of the result.
    ``on_trial(trial, records)`` is called once per combination tried.
    The search stops early after ``max_pairhmm_runs`` PairHMM settings or
    ``budget_seconds``; the best combination seen so far is returned.
    """
    begin = dict(START)
    begin.update(start or {})
    _check_bounds(begin)
    runner = _Search(
        site_likelihoods=site_likelihoods,
        features=features,
        reference_path=reference_path,
        snp_heterozygosity=snp_heterozygosity,
        max_alternate_alleles=max_alternate_alleles,
        num_targets=num_targets,
        on_trial=on_trial,
        log=log,
        max_pairhmm_runs=max_pairhmm_runs,
        budget_seconds=budget_seconds,
    )
    return runner.run(begin)
