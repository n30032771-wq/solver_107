"""
Pure-Python VCF generation from assembled haplotypes + PairHMM likelihoods.

No DumpHaplotypeCallerCalls / JVM in this module. Alleles come from the HC
EventMap port over **post-trim** PairHMM haplotypes; diploid GLs / QUAL / GT
are computed in Python from the PairHMM log10 likelihood matrix.
"""

from __future__ import annotations

import logging
import math
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pysam

from .assembly_regions import AssemblyRegionResult
from .events import Event, build_event_map, get_overlapping_events
from .haplotypes import HaplotypeAssemblyResult
from .pair_hmm import PairHMMRegionResult, PairHMMResult, TrimmedHaplotype
from .tempfiles import mkdtemp

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
EventKey = Tuple[str, int, str, str]  # chrom, pos_1based, ref, alt
SiteKey = Tuple[str, int]  # chrom, pos
SPAN_DEL = "*"


@dataclass
class GenotypeLikelihoodsResult:
    """Genotype-likelihood stage metadata (inputs for pure-Python emit)."""

    haplotypes: HaplotypeAssemblyResult
    lik_call: PairHMMResult
    sample_ploidy: int
    max_alternate_alleles: int
    n_likelihood_rows: int = 0

    @property
    def n_regions(self) -> int:
        return len(self.haplotypes.haplotypes_per_region)

    @property
    def n_nonempty(self) -> int:
        return sum(1 for r in self.lik_call.regions if r.log10_lik)


@dataclass
class SiteQualityPhredResult:
    """Site-quality/prior stage metadata (inputs for pure-Python emit)."""

    alleles: HaplotypeAssemblyResult
    lik_call: PairHMMResult
    snp_heterozygosity: float
    indel_heterozygosity: float
    n_likelihood_rows: int = 0

    @property
    def n_regions(self) -> int:
        return len(self.alleles.haplotypes_per_region)

    @property
    def n_nonempty(self) -> int:
        return sum(1 for r in self.lik_call.regions if r.log10_lik)


@dataclass
class CallRecordResult:
    """Per-region call records from pure-Python genotyping."""

    region_calls: List[List[dict[str, Any]]] = field(default_factory=list)
    vcf_path: Optional[Path] = None

    @property
    def n_regions(self) -> int:
        return len(self.region_calls)

    @property
    def n_nonempty(self) -> int:
        return sum(1 for calls in self.region_calls if calls)

    @property
    def n_likelihood_rows(self) -> int:
        return sum(len(calls) for calls in self.region_calls)


def genotype_from_haplotypes_per_region(
    haplotypes: HaplotypeAssemblyResult,
    lik_call: PairHMMResult,
    sample_ploidy: int,
    max_alternate_alleles: int,
) -> GenotypeLikelihoodsResult:
    """Package genotype-stage inputs (no recomputation)."""
    return GenotypeLikelihoodsResult(
        haplotypes=haplotypes,
        lik_call=lik_call,
        sample_ploidy=int(sample_ploidy),
        max_alternate_alleles=int(max_alternate_alleles),
        n_likelihood_rows=lik_call.n_likelihood_rows,
    )


def get_site_qual_phred_per_region(
    lik_call: PairHMMResult,
    snp_heterozygosity: float,
    indel_heterozygosity: float,
    alleles: HaplotypeAssemblyResult,
) -> SiteQualityPhredResult:
    """Package site-quality/prior stage inputs (no recomputation)."""
    return SiteQualityPhredResult(
        alleles=alleles,
        lik_call=lik_call,
        snp_heterozygosity=float(snp_heterozygosity),
        indel_heterozygosity=float(indel_heterozygosity),
        n_likelihood_rows=lik_call.n_likelihood_rows,
    )


def emit_call_record(
    site_per_region: SiteQualityPhredResult,
    gt_per_region: GenotypeLikelihoodsResult,
    standard_min_confidence_threshold_for_calling: float,
    emit_ref_confidence: Optional[str],
    chrom: str,
    pos: Sequence[AssemblyRegionResult],
    *,
    output_vcf: Optional[PathLike] = None,
    contamination_fraction_to_filter: float = 0.0,
    min_mapping_quality_score: int = 0,
) -> CallRecordResult:
    """Emit calls in pure Python from post-trim PairHMM haplotypes + likelihoods."""
    del emit_ref_confidence
    del chrom
    if site_per_region.alleles is not gt_per_region.haplotypes:
        raise ValueError("site_per_region and gt_per_region must reference same haplotypes")
    if site_per_region.lik_call is not gt_per_region.lik_call:
        raise ValueError("site_per_region and gt_per_region must reference same PairHMM call")

    if output_vcf is None:
        out_path = mkdtemp(prefix="gatk_hc_emit_") / "calls.vcf.gz"
    else:
        out_path = Path(output_vcf)

    output_vcf_path = _write_vcf_from_injected_likelihoods(
        haplotype_assembly=gt_per_region.haplotypes,
        pair_hmm_RH_per_region=gt_per_region.lik_call,
        reference_path=_resolve_reference_path(gt_per_region.lik_call),
        regions=list(pos),
        output_vcf=out_path,
        heterozygosity=site_per_region.snp_heterozygosity,
        indel_heterozygosity=site_per_region.indel_heterozygosity,
        stand_call_conf=float(standard_min_confidence_threshold_for_calling),
        contamination_fraction_to_filter=float(contamination_fraction_to_filter),
        max_alternate_alleles=int(gt_per_region.max_alternate_alleles),
        sample_ploidy=int(gt_per_region.sample_ploidy),
        min_mapping_quality_score=int(min_mapping_quality_score),
    )
    calls = _read_calls_grouped_by_region(Path(output_vcf_path), list(pos))
    return CallRecordResult(region_calls=calls, vcf_path=Path(output_vcf_path))


def generate_vcf_file(call: CallRecordResult, output_vcf: PathLike) -> str:
    """Publish the VCF produced by ``emit_call_record`` to ``output_vcf``."""
    if call.vcf_path is None or not call.vcf_path.is_file():
        raise ValueError(
            "call.vcf_path is missing; run emit_call_record before generate_vcf_file"
        )

    out = Path(output_vcf)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = call.vcf_path.resolve()
    dst = out.resolve()

    if src != dst:
        shutil.copy2(src, dst)
        src_tbi = Path(str(src) + ".tbi")
        dst_tbi = Path(str(dst) + ".tbi")
        if src_tbi.is_file():
            shutil.copy2(src_tbi, dst_tbi)
        elif str(dst).endswith(".gz"):
            try:
                pysam.tabix_index(str(dst), preset="vcf", force=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not index VCF %s: %s", dst, exc)

    call.vcf_path = dst
    return str(dst)


def _write_vcf_from_injected_likelihoods(
    haplotype_assembly: HaplotypeAssemblyResult,
    pair_hmm_RH_per_region: PairHMMResult,
    reference_path: PathLike,
    regions: Sequence[AssemblyRegionResult],
    output_vcf: PathLike,
    heterozygosity: float,
    indel_heterozygosity: float,
    stand_call_conf: float,
    contamination_fraction_to_filter: float,
    max_alternate_alleles: int,
    sample_ploidy: int,
    min_mapping_quality_score: int,
    reads: Sequence[pysam.AlignedSegment] = (),
) -> str:
    """
    Pure-Python VCF emit from post-trim PairHMM haplotypes + likelihood matrices.

    Does not invoke GATK / DumpHaplotypeCallerCalls.
    """
    del min_mapping_quality_score
    del reads
    del haplotype_assembly  # alleles come from PairHMM post-trim haplotypes

    out = Path(output_vcf)
    out.parent.mkdir(parents=True, exist_ok=True)
    ref = Path(reference_path)
    if not ref.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {ref}")

    # Match GATK Utils.resetRandomGenerator() so allele-biased contamination
    # draws are reproducible across a calling run.
    _reset_contam_rng()

    n = len(regions)
    if len(pair_hmm_RH_per_region.regions) != n:
        raise ValueError(
            "pair_hmm_RH_per_region must be aligned with regions "
            f"(pairhmm={len(pair_hmm_RH_per_region.regions)}, regions={n})"
        )

    records: List[dict[str, Any]] = []
    skipped = 0
    flg_cnt = 0
    total_hap_events_cnt = 0
    total_sub_records_cnt = 0
    with pysam.FastaFile(str(ref)) as fasta:
        for i, region in enumerate(regions):
            pm: PairHMMRegionResult = pair_hmm_RH_per_region.regions[i]
            lik_rows = pm.log10_lik
            if not lik_rows:
                continue
            n_hap = len(lik_rows[0])
            if any(len(row) != n_hap for row in lik_rows):
                skipped += 1
                continue
            trim_haps = list(pm.haplotypes)
            if len(trim_haps) != n_hap:
                skipped += 1
                logger.warning(
                    "region %d: post-trim haps=%d != PairHMM width=%d; skipping",
                    i,
                    len(trim_haps),
                    n_hap,
                )
                continue
            hap_events = _events_from_trimmed_haplotypes(trim_haps, fasta)
            hap_events_cnt = len(hap_events)
            sub_records = _genotype_region_python(
                region=region,          # known
                n_haplotypes=n_hap,     # known
                hap_events=hap_events,  # known
                log10_lik=lik_rows,
                read_starts=list(pm.read_starts),  # known
                read_ends=list(pm.read_ends),      # known
                snp_heterozygosity=float(heterozygosity),  # known
                indel_heterozygosity=float(indel_heterozygosity),
                stand_call_conf=float(stand_call_conf),
                contamination=float(contamination_fraction_to_filter),
                max_alternate_alleles=int(max_alternate_alleles),
                sample_ploidy=int(sample_ploidy),  # known
            )
            records.extend(
                sub_records
            )
            if len(sub_records) > hap_events_cnt:
                flg_cnt += 1
            total_hap_events_cnt += hap_events_cnt
            total_sub_records_cnt += len(sub_records)

    print(f"flg_cnt: {flg_cnt}")
    print(f"total_hap_events_cnt: {total_hap_events_cnt}")
    print(f"total_sub_records_cnt: {total_sub_records_cnt}")

    if skipped:
        logger.warning("Python genotyping skipped %d regions (hap/matrix mismatch)", skipped)

    records.sort(key=lambda r: (r["chrom"], r["pos"], r["ref"], ",".join(r["alts"])))
    if not records:
        _write_empty_vcf(out)
        return str(out.resolve())

    _write_variant_records_vcf(out, ref, records)
    logger.info(
        "Python genotyping emitted %d variants from %d regions -> %s",
        len(records),
        n,
        out,
    )
    return str(out.resolve())


def _events_from_trimmed_haplotypes(
    trim_haps: Sequence[TrimmedHaplotype],
    fasta: pysam.FastaFile,
) -> Dict[int, Dict[int, Event]]:
    """EventMap per post-trim haplotype (PairHMM column order), keyed by start."""
    out: Dict[int, Dict[int, Event]] = {}
    ref_cache: Dict[Tuple[str, int, int], str] = {}
    for hi, h in enumerate(trim_haps):
        out[hi] = {}
        if h.is_ref or h.ref_start < 1 or h.ref_end < h.ref_start or h.ref_contig in (".", ""):
            continue
        key = (h.ref_contig, h.ref_start, h.ref_end)
        ref_bases = ref_cache.get(key)
        if ref_bases is None:
            try:
                ref_bases = fasta.fetch(h.ref_contig, h.ref_start - 1, h.ref_end).upper()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ref fetch failed %s:%d-%d: %s",
                    h.ref_contig,
                    h.ref_start,
                    h.ref_end,
                    exc,
                )
                continue
            ref_cache[key] = ref_bases
        if h.align_start_hapwrt_ref < 0 or h.align_start_hapwrt_ref >= len(ref_bases):
            logger.warning(
                "hap %d: align_start=%d outside padded ref len=%d; skipping",
                hi,
                h.align_start_hapwrt_ref,
                len(ref_bases),
            )
            continue
        try:
            emap = build_event_map(
                hap_bases=h.bases.upper(),
                cigar=h.cigar,
                ref_bases=ref_bases,
                ref_loc_contig=h.ref_contig,
                ref_loc_start=h.ref_start,
                alignment_start_hapwrt_ref=h.align_start_hapwrt_ref,
                max_mnp_distance=0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "EventMap failed hap %d (ref=%s:%d-%d align=%d cigar=%s): %s",
                hi,
                h.ref_contig,
                h.ref_start,
                h.ref_end,
                h.align_start_hapwrt_ref,
                h.cigar,
                exc,
            )
            continue
        out[hi] = emap
    return out


def _merge_alleles_at_locus(events: Sequence[Event]) -> Tuple[str, List[str]]:
    """
    Simplified AssemblyBasedCallerUtils.makeMergedVariantContext allele merge:
    longest ref wins; shorter alts are padded with the leftover ref bases.
    """
    if not events:
        return "", []
    # Prefer the longest ref; ties keep first occurrence order.
    common_ref = max((e.ref for e in events), key=len)
    alts: List[str] = []
    seen = set()
    for e in events:
        if len(e.ref) == len(common_ref):
            alt = e.alt
        elif len(e.ref) < len(common_ref) and common_ref.startswith(e.ref):
            alt = e.alt + common_ref[len(e.ref) :]
        else:
            # Inconsistent refs — keep raw alt (rare; SW edge cases).
            alt = e.alt
        if alt != common_ref and alt not in seen:
            seen.add(alt)
            alts.append(alt)
    return common_ref, alts


def _log10sumexp(values: Sequence[float]) -> float:
    if not values:
        return -1.0e300
    m = max(values)
    if m < -1.0e200:
        return -1.0e300
    acc = sum(10.0 ** (v - m) for v in values)
    return m + math.log10(acc) if acc > 0.0 else -1.0e300


def _log10sumexp2(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if a < -1.0e200:
        return -1.0e300
    return a + math.log10(1.0 + 10.0 ** (b - a))


# GATK default heterozygosityStandardDeviation
_HET_STDDEV = 0.01
_AFC_CONVERGENCE = 0.1
_LOG10_2 = math.log10(2.0)
# Utils.GATK_RANDOM_SEED — contamination downsampling uses this stream.
_GATK_RANDOM_SEED = 47382911
_LOG10_INFORMATIVE_THRESHOLD = 0.2  # AlleleLikelihoods.LOG_10_INFORMATIVE_THRESHOLD
_contam_rng = random.Random(_GATK_RANDOM_SEED)


def _reset_contam_rng() -> None:
    """Match Utils.resetRandomGenerator() at the start of a calling run."""
    _contam_rng.seed(_GATK_RANDOM_SEED)


def _sample_indices_without_replacement(n: int, k: int) -> List[int]:
    """Approx. MathUtils.sampleIndicesWithoutReplacement (Fisher–Yates)."""
    if k <= 0:
        return []
    if k >= n:
        return list(range(n))
    idx = list(range(n))
    for i in range(k):
        j = _contam_rng.randrange(i, n)
        idx[i], idx[j] = idx[j], idx[i]
    return idx[:k]


def _target_allele_counts(allele_counts: Sequence[int], num_reads_to_remove: int) -> List[int]:
    """Port of AlleleBiasedDownsamplingUtils.targetAlleleCounts."""
    num_alleles = len(allele_counts)
    if num_alleles == 0 or num_reads_to_remove <= 0:
        return list(allele_counts)

    def score(counts: Sequence[int]) -> int:
        if len(counts) < 2:
            return 0
        ordered = sorted(counts)
        max_c = ordered[-1]
        next_c = ordered[-2]
        rem = sum(ordered) - max_c - next_c
        return min(max_c - next_c + rem, abs(next_c + rem))

    best = list(allele_counts)
    best_score = score(best)
    per = num_reads_to_remove // 2
    for i in range(num_alleles):
        for j in range(i, num_alleles):
            new_counts = list(allele_counts)
            if i == j:
                new_counts[i] = max(0, new_counts[i] - num_reads_to_remove)
            else:
                new_counts[i] = max(0, new_counts[i] - per)
                new_counts[j] = max(0, new_counts[j] - per)
            sc = score(new_counts)
            if sc < best_score:
                best_score = sc
                best = new_counts
    return best


def _apply_contamination_downsampling(
    read_allele_ll: List[List[float]], contamination: float
) -> List[List[float]]:
    """
    Port of AlleleLikelihoods.contaminationDownsampling + AlleleBiasedDownsamplingUtils.

    Assign informative reads to their best allele, then remove a contamination
    fraction in an allele-biased way. Uninformative reads are kept.
    """
    c = float(contamination)
    if c <= 0.0 or not read_allele_ll:
        return read_allele_ll
    if c >= 1.0:
        return []

    n_allele = len(read_allele_ll[0])
    by_allele: List[List[int]] = [[] for _ in range(n_allele)]
    keep_uninformative: List[int] = []
    for ri, ll in enumerate(read_allele_ll):
        best = max(range(n_allele), key=lambda a: ll[a])
        second = max((a for a in range(n_allele) if a != best), key=lambda a: ll[a], default=best)
        conf = ll[best] - ll[second] if best != second else 0.0
        if conf > _LOG10_INFORMATIVE_THRESHOLD:
            by_allele[best].append(ri)
        else:
            keep_uninformative.append(ri)

    total = sum(len(v) for v in by_allele)
    n_remove = int(total * c)
    if n_remove <= 0:
        return read_allele_ll

    counts = [len(v) for v in by_allele]
    targets = _target_allele_counts(counts, n_remove)
    remove: set[int] = set()
    for a in range(n_allele):
        n_drop = counts[a] - targets[a]
        if n_drop <= 0:
            continue
        picks = _sample_indices_without_replacement(counts[a], n_drop)
        for pi in picks:
            remove.add(by_allele[a][pi])

    return [ll for i, ll in enumerate(read_allele_ll) if i not in remove]


def _afc_pseudocounts(
    snp_heterozygosity: float, indel_heterozygosity: float
) -> Tuple[float, float, float]:
    """Port of AlleleFrequencyCalculator.makeCalculator(genotypeArgs)."""
    ref_pc = float(snp_heterozygosity) / (_HET_STDDEV * _HET_STDDEV)
    snp_pc = float(snp_heterozygosity) * ref_pc
    indel_pc = float(indel_heterozygosity) * ref_pc
    return ref_pc, snp_pc, indel_pc


def _diploid_gt_alleles(n_allele: int) -> List[Tuple[int, int]]:
    """VCF PL order for diploid: (0,0), (0,1), (1,1), (0,2), ..."""
    return [(i, j) for i in range(n_allele) for j in range(i, n_allele)]


def _diploid_gls_from_read_allele_ll(
    read_allele_ll: Sequence[Sequence[float]], n_allele: int
) -> List[float]:
    """
    Port of GenotypeLikelihoodCalculator for ploidy=2:
      P(reads|i/i) = prod_r P(r|i)
      P(reads|i/j) = prod_r (P(r|i)+P(r|j))/2
    """
    gt_alleles = _diploid_gt_alleles(n_allele)
    gls = [0.0] * len(gt_alleles)
    log10_half = -_LOG10_2
    for row_ll in read_allele_ll:
        for g_idx, (i, j) in enumerate(gt_alleles):
            if i == j:
                gls[g_idx] += row_ll[i]
            else:
                gls[g_idx] += _log10sumexp2(log10_half + row_ll[i], log10_half + row_ll[j])
    return gls


def _normalize_log10(values: Sequence[float]) -> List[float]:
    z = _log10sumexp(values)
    return [v - z for v in values]


def _log10_genotype_posteriors_diploid(
    log10_gls: Sequence[float], log10_allele_frequencies: Sequence[float]
) -> List[float]:
    """
    Port of AlleleFrequencyCalculator.log10NormalizedGenotypePosteriors for diploid.
    posterior ∝ comb(g) * GL(g) * prod_a AF[a]^count(a,g)
    """
    n_allele = len(log10_allele_frequencies)
    gt_alleles = _diploid_gt_alleles(n_allele)
    unnorm: List[float] = []
    for g_idx, (i, j) in enumerate(gt_alleles):
        if i == j:
            comb = 0.0
            af = 2.0 * log10_allele_frequencies[i]
        else:
            comb = _LOG10_2
            af = log10_allele_frequencies[i] + log10_allele_frequencies[j]
        unnorm.append(comb + log10_gls[g_idx] + af)
    return _normalize_log10(unnorm)


def _effective_allele_counts_diploid(
    log10_gls: Sequence[float], log10_allele_frequencies: Sequence[float]
) -> List[float]:
    """Port of AlleleFrequencyCalculator.effectiveAlleleCounts for one diploid sample."""
    n_allele = len(log10_allele_frequencies)
    posts = _log10_genotype_posteriors_diploid(log10_gls, log10_allele_frequencies)
    gt_alleles = _diploid_gt_alleles(n_allele)
    log10_counts = [-1.0e300] * n_allele
    for g_idx, (i, j) in enumerate(gt_alleles):
        p = posts[g_idx]
        if i == j:
            log10_counts[i] = _log10sumexp2(log10_counts[i], p + _LOG10_2)  # count=2
        else:
            log10_counts[i] = _log10sumexp2(log10_counts[i], p)  # count=1
            log10_counts[j] = _log10sumexp2(log10_counts[j], p)
    return [10.0 ** x if x > -1.0e200 else 0.0 for x in log10_counts]


def _allele_frequency_calculator_diploid(
    log10_gls: Sequence[float],
    allele_ref_lengths: Sequence[int],
    ref_pseudocount: float,
    snp_pseudocount: float,
    indel_pseudocount: float,
    span_del_index: Optional[int] = None,
) -> Tuple[float, List[float], List[float]]:
    """
    Port of AlleleFrequencyCalculator.calculate for a single diploid sample.

    Returns:
      log10_p_no_variant,
      log10_p_allele_absent[allele] (index 0 unused / ref),
      mle_allele_counts (all alleles including ref)
    """
    n_allele = len(allele_ref_lengths)
    ref_len = allele_ref_lengths[0]
    prior_pc = []
    for a, alen in enumerate(allele_ref_lengths):
        if a == 0:
            prior_pc.append(ref_pseudocount)
        elif a == span_del_index or alen != ref_len:
            prior_pc.append(indel_pseudocount)
        else:
            prior_pc.append(snp_pseudocount)

    flat = -math.log10(n_allele)
    log10_af = [flat] * n_allele
    allele_counts = [0.0] * n_allele

    # EM: first iteration uses flat AF (avoids local minimum); then Dirichlet mean.
    for _ in range(100):
        new_counts = _effective_allele_counts_diploid(log10_gls, log10_af)
        delta = max(abs(a - b) for a, b in zip(allele_counts, new_counts))
        allele_counts = new_counts
        post_pc = [p + c for p, c in zip(prior_pc, allele_counts)]
        s = sum(post_pc)
        if s <= 0.0:
            break
        log10_af = [math.log10(max(x / s, 1e-300)) for x in post_pc]
        if delta <= _AFC_CONVERGENCE:
            break

    posts = _log10_genotype_posteriors_diploid(log10_gls, log10_af)
    gt_alleles = _diploid_gt_alleles(n_allele)

    # With SPAN_DEL, non-variant genotypes are those using only ref and/or *.
    if span_del_index is None:
        log10_p_no_variant = min(0.0, posts[0])
    else:
        nonvar = [
            posts[g]
            for g, (i, j) in enumerate(gt_alleles)
            if i in (0, span_del_index) and j in (0, span_del_index)
        ]
        log10_p_no_variant = min(0.0, _log10sumexp(nonvar))

    # Allele-absent posteriors.
    log10_absent = [-1.0e300] * n_allele
    if n_allele == 2 and span_del_index is None:
        log10_absent[1] = log10_p_no_variant
    else:
        for g_idx, (i, j) in enumerate(gt_alleles):
            present = {i, j}
            for a in range(n_allele):
                if a not in present:
                    log10_absent[a] = _log10sumexp2(log10_absent[a], posts[g_idx])
        log10_absent = [min(0.0, x) for x in log10_absent]
        if n_allele == 2 and span_del_index is None:
            log10_absent[1] = log10_p_no_variant

    return log10_p_no_variant, log10_absent, allele_counts


def _subset_diploid_gls(
    log10_gls: Sequence[float], n_allele: int, keep_indices: Sequence[int]
) -> Tuple[List[float], List[Tuple[int, int]], List[int]]:
    """Subset diploid GLs to a subset of allele indices (ref must be keep_indices[0]==0)."""
    old_gts = _diploid_gt_alleles(n_allele)
    old_index = {gt: k for k, gt in enumerate(old_gts)}
    new_n = len(keep_indices)
    new_gts = _diploid_gt_alleles(new_n)
    new_gls: List[float] = []
    for ni, nj in new_gts:
        oi, oj = keep_indices[ni], keep_indices[nj]
        if oi > oj:
            oi, oj = oj, oi
        new_gls.append(log10_gls[old_index[(oi, oj)]])
    return new_gls, new_gts, list(keep_indices)


def _most_likely_alt_indices(
    log10_gls: Sequence[float], n_allele: int, max_alt: int
) -> List[int]:
    """
    Port of AlleleSubsettingUtils.calculateMostLikelyAlleles scoring:
    likelihood sum for alt a = GL(best genotype containing a) - GL(hom-ref),
    when that best genotype contains a.
    """
    if n_allele <= 2 or max_alt >= n_allele - 1:
        return list(range(n_allele))

    gt_alleles = _diploid_gt_alleles(n_allele)
    best = max(range(len(gt_alleles)), key=lambda k: log10_gls[k])
    # Prefer non-ref best for ranking when hom-ref is globally best.
    best_nonref = max(range(1, len(gt_alleles)), key=lambda k: log10_gls[k])
    use = best if not (gt_alleles[best] == (0, 0)) else best_nonref
    gl_diff = abs(log10_gls[use] - log10_gls[0])
    bi, bj = gt_alleles[use]
    scores = [0.0] * n_allele
    for a in range(1, n_allele):
        if a == bi or a == bj:
            scores[a] = gl_diff
        else:
            # Fallback: best genotype that includes allele a vs hom-ref.
            best_a = max(
                (
                    k
                    for k, (i, j) in enumerate(gt_alleles)
                    if i == a or j == a
                ),
                key=lambda k: log10_gls[k],
            )
            scores[a] = abs(log10_gls[best_a] - log10_gls[0])

    ranked = sorted(range(1, n_allele), key=lambda a: scores[a], reverse=True)
    keep_alts = sorted(ranked[:max_alt])
    return [0] + keep_alts


# HC --informative-read-overlap-margin default
_INFORMATIVE_READ_OVERLAP_MARGIN = 2


@dataclass
class SiteLikelihoods:
    """Per-read allele likelihoods at one locus. Depends on the PairHMM matrix only."""

    chrom: str
    pos: int
    ref: str
    alts: List[str]  # candidate alts before allele subsetting; may hold SPAN_DEL
    read_allele_ll: List[List[float]]  # reads overlapping the site x (ref + alts)


@dataclass
class SiteGenotypeLikelihoods:
    """Diploid GLs at one locus after contamination downsampling and allele subsetting."""

    alts: List[str]
    read_allele_ll: List[List[float]]
    gls: List[float]
    span_del_index: Optional[int]
    allele_lengths: List[int]


def _region_site_likelihoods(
    *,
    region: AssemblyRegionResult,
    n_haplotypes: int,
    hap_events: Dict[int, Dict[int, Event]],
    log10_lik: Sequence[Sequence[float]],
    max_alternate_alleles: int,
    read_starts: Optional[Sequence[int]] = None,
    read_ends: Optional[Sequence[int]] = None,
) -> List[SiteLikelihoods]:
    """
    Candidate loci of one assembly region with their read x allele likelihoods.

    EventMap alleles -> overlap-filter reads -> marginalize hap LLs. Nothing
    here depends on the genotyping priors, the calling threshold or the
    contamination fraction.
    """
    # Collect event-start loci and per-haplotype EventMaps.
    hap_maps: Dict[int, Dict[int, Event]] = {
        hi: (hap_events.get(hi) or {}) for hi in range(n_haplotypes)
    }
    loci: Dict[SiteKey, str] = {}  # (chrom, pos) -> contig confirmed
    for emap in hap_maps.values():
        for ev in emap.values():
            loci[(ev.contig, ev.start)] = ev.contig

    if not loci:
        return []

    out: List[SiteLikelihoods] = []
    active_start = int(region.active_start)
    active_end = int(region.active_end)

    n_reads = len(log10_lik)
    starts = list(read_starts) if read_starts is not None else []
    ends = list(read_ends) if read_ends is not None else []
    have_spans = len(starts) == n_reads and len(ends) == n_reads and n_reads > 0

    for (chrom, pos) in sorted(loci.keys(), key=lambda x: (x[0], x[1])):
        if chrom != region.chrom or pos < active_start or pos > active_end:
            continue

        # Events that START at this locus (candidate alts), plus spanning-del support.
        starting: List[Event] = []
        allele_hap_map: Dict[str, List[int]] = defaultdict(list)  # alt or SPAN_DEL -> haps
        ref_haps: List[int] = []
        for hi, emap in hap_maps.items():
            overlapping = get_overlapping_events(emap, pos)
            if not overlapping:
                ref_haps.append(hi)
                continue
            starts_here = [e for e in overlapping if e.start == pos]
            if starts_here:
                starting.extend(starts_here)
                # Hap will be assigned after allele merge/padding.
            else:
                # Event starts upstream and covers loc → spanning deletion.
                allele_hap_map[SPAN_DEL].append(hi)

        if not starting and SPAN_DEL not in allele_hap_map:
            continue

        ref_a, merged_alts = _merge_alleles_at_locus(starting) if starting else ("", [])
        # Assign haplotypes whose events start here to the padded alt alleles.
        for hi, emap in hap_maps.items():
            overlapping = get_overlapping_events(emap, pos)
            starts_here = [e for e in overlapping if e.start == pos]
            if not starts_here:
                continue
            for e in starts_here:
                if not ref_a:
                    continue
                if len(e.ref) == len(ref_a):
                    alt = e.alt
                elif len(e.ref) < len(ref_a) and ref_a.startswith(e.ref):
                    alt = e.alt + ref_a[len(e.ref) :]
                else:
                    alt = e.alt
                if alt != ref_a:
                    allele_hap_map[alt].append(hi)

        # If locus only has spanning dels (no local alt), skip — HC does not emit lone *.
        local_alts = [a for a in merged_alts if a in allele_hap_map]
        # Also keep any alt that was mapped even if merge missed it.
        for a in list(allele_hap_map.keys()):
            if a != SPAN_DEL and a not in local_alts and a != ref_a:
                local_alts.append(a)
        has_span = bool(allele_hap_map.get(SPAN_DEL))
        if not local_alts and not has_span:
            continue
        if not local_alts and has_span:
            continue  # only *
        if not ref_a and local_alts:
            # Should not happen if starting events exist; defensive.
            continue

        # Variant span on ref, expanded by informativeReadOverlapMargin (HC default 2).
        var_end = int(pos) + len(ref_a) - 1
        ov_start = int(pos) - _INFORMATIVE_READ_OVERLAP_MARGIN
        ov_end = var_end + _INFORMATIVE_READ_OVERLAP_MARGIN
        if have_spans:
            site_rows = [
                log10_lik[i]
                for i in range(n_reads)
                if starts[i] <= ov_end and ends[i] >= ov_start
            ]
        else:
            site_rows = list(log10_lik)
        if not site_rows:
            continue

        # Rank local alts by marginalized support; always consider SPAN_DEL last if present.
        alt_scores: List[Tuple[float, str, List[int]]] = []
        for alt_a in local_alts:
            uniq = sorted(set(allele_hap_map.get(alt_a, [])))
            if not uniq:
                continue
            score = sum(_log10sumexp([row[h] for h in uniq]) for row in site_rows)
            alt_scores.append((score, alt_a, uniq))
        alt_scores.sort(reverse=True)
        pre_cap = max(int(max_alternate_alleles) * 2, int(max_alternate_alleles))
        pre = alt_scores[:pre_cap]
        if has_span:
            span_hs = sorted(set(allele_hap_map[SPAN_DEL]))
            if span_hs and all(a != SPAN_DEL for _, a, _ in pre):
                # Reserve one slot for * if we still have room after local alts.
                if len(pre) >= pre_cap:
                    pre = pre[: max(0, pre_cap - 1)]
                pre.append((0.0, SPAN_DEL, span_hs))
        if not pre:
            continue

        # Ref = haplotypes with no overlapping event at loc (already collected).
        # Do NOT fall back to alt haplotypes as ref — that poisons ref LLs.
        alts = [a for _, a, _ in pre]
        allele_hap_lists: List[List[int]] = [list(ref_haps)] + [
            sorted(set(hs)) for _, _, hs in pre
        ]

        # Marginalize PairHMM hap LLs → allele LLs.
        # Empty hap lists (no support) → -inf, matching HC empty alleleMapper entries.
        read_allele_ll: List[List[float]] = []
        for row in site_rows:
            read_allele_ll.append(
                [
                    _log10sumexp([row[h] for h in hap_list]) if hap_list else -1.0e300
                    for hap_list in allele_hap_lists
                ]
            )

        out.append(
            SiteLikelihoods(
                chrom=chrom,
                pos=int(pos),
                ref=ref_a,
                alts=alts,
                read_allele_ll=read_allele_ll,
            )
        )
    return out


def _site_genotype_likelihoods(
    site: SiteLikelihoods,
    contamination: float,
    max_alternate_alleles: int,
) -> Optional[SiteGenotypeLikelihoods]:
    """
    Contamination downsampling, diploid GLs and max-alt-allele subsetting.

    Sites must be passed in emit order: the downsampling draws from one shared
    random stream (see ``_reset_contam_rng``).
    """
    read_allele_ll = site.read_allele_ll
    alts = list(site.alts)
    n_allele = len(alts) + 1

    # HC: contaminationDownsampling after marginalize + overlap filter.
    if contamination > 0.0:
        read_allele_ll = _apply_contamination_downsampling(read_allele_ll, contamination)
        if not read_allele_ll:
            return None

    gls = _diploid_gls_from_read_allele_ll(read_allele_ll, n_allele)

    # Subset to max_alternate_alleles using HC likelihood-sum ranking.
    keep = _most_likely_alt_indices(gls, n_allele, int(max_alternate_alleles))
    if len(keep) != n_allele:
        gls, _, keep = _subset_diploid_gls(gls, n_allele, keep)
        alts = [alts[i - 1] for i in keep[1:]]
        read_allele_ll = [[row[i] for i in keep] for row in read_allele_ll]

    span_del_index: Optional[int] = None
    for ai, alt in enumerate(alts):
        if alt == SPAN_DEL:
            span_del_index = ai + 1  # +1 for ref at 0
            break

    allele_lengths = [len(site.ref)] + [0 if a == SPAN_DEL else len(a) for a in alts]
    return SiteGenotypeLikelihoods(
        alts=alts,
        read_allele_ll=read_allele_ll,
        gls=gls,
        span_del_index=span_del_index,
        allele_lengths=allele_lengths,
    )


def _minimal_alleles(pos: int, ref: str, alts: Sequence[str]) -> tuple[int, str, List[str]]:
    """Left/right-trim shared flanks, keeping one REF anchor base (VCF minimal form)."""
    alleles = [ref, *[a for a in alts]]
    if len(alleles) < 2 or any(not a or a == SPAN_DEL for a in alleles):
        return pos, ref, list(alts)

    # Right-trim shared suffix first (does not move POS).
    while min(len(a) for a in alleles) > 1 and all(a[-1] == alleles[0][-1] for a in alleles):
        alleles = [a[:-1] for a in alleles]

    # Left-trim shared prefix down to a single anchor base.
    trim = 0
    while min(len(a) for a in alleles) - trim > 1 and all(
        a[trim] == alleles[0][trim] for a in alleles
    ):
        trim += 1
    if trim:
        pos += trim
        alleles = [a[trim:] for a in alleles]

    return pos, alleles[0], alleles[1:]


def _site_call_record(
    site: SiteLikelihoods,
    site_gls: SiteGenotypeLikelihoods,
    log10_p_ref: float,
    log10_absent: Sequence[float],
    stand_call_conf: float,
) -> Optional[dict[str, Any]]:
    """Apply the calling threshold to one site's allele posteriors; None when not emitted."""
    call_thr = float(stand_call_conf)
    # QualityUtils.qualToErrorProbLog10(Q) = -Q/10; allele passes if log10P(absent) < -Q/10
    log10_call_err = -call_thr / 10.0
    gls = site_gls.gls
    alts = site_gls.alts
    read_allele_ll = site_gls.read_allele_ll
    span_del_index = site_gls.span_del_index
    n_allele = len(alts) + 1

    # Keep alt alleles that pass stand_call_conf (allele-specific QUAL).
    kept_alt_local: List[int] = []
    for a in range(1, n_allele):
        if log10_absent[a] + 1e-10 < log10_call_err:
            kept_alt_local.append(a)
    # Drop lone spanning-deletion sites (HC GenotypingEngine).
    if span_del_index is not None and kept_alt_local == [span_del_index]:
        return None
    if not kept_alt_local:
        return None  # siteIsMonomorphic

    # Site QUAL = -10 * log10 P(only ref exists)
    qual = 0.0 if log10_p_ref >= 0.0 else min(10000.0, -10.0 * log10_p_ref)
    if qual < call_thr:
        return None

    # Remap to emitted alleles only (ref + kept alts).
    emit_keep = [0] + kept_alt_local
    if emit_keep != list(range(n_allele)):
        gls, gt_alleles, _ = _subset_diploid_gls(gls, n_allele, emit_keep)
        alts = [alts[i - 1] for i in kept_alt_local]
        read_allele_ll = [[row[i] for i in emit_keep] for row in read_allele_ll]
        n_allele = len(emit_keep)
    else:
        gt_alleles = _diploid_gt_alleles(n_allele)

    # GenotypeAssignmentMethod.USE_PLS_TO_ASSIGN
    best = max(range(len(gt_alleles)), key=lambda k: gls[k])
    best_i, best_j = gt_alleles[best]
    if best_i == 0 and best_j == 0:
        return None
    # Prefer not to emit genotypes that only involve ref and/or * (non-variant).
    if alts and (
        (best_i == 0 or alts[best_i - 1] == SPAN_DEL)
        and (best_j == 0 or alts[best_j - 1] == SPAN_DEL)
    ):
        return None

    best_gl = gls[best]
    pls = [int(round(min(9999.0, max(0.0, 10.0 * (best_gl - gl))))) for gl in gls]
    ad = _estimate_allele_depth(read_allele_ll, n_allele)
    dp = int(sum(ad))
    gq = min(99, pls[0] if best != 0 else (min(pls[1:]) if len(pls) > 1 else 0))

    # hap.py 0.3.15 (validator image) does not accept the symbolic spanning-
    # deletion allele ``*``. A record like ALT=C,* / GT=1/2 / AD=0,14,9 is
    # rewritten during left-alignment so hap.py expects max_ad=2 but still
    # sees 3 AD fields → "too many AD fields" and no summary CSV. Drop ``*``
    # from the emitted alleles; a genotype copy that used ``*`` is treated as
    # REF for the emit (keeps the concrete ALT call, which hap.py can score).
    if SPAN_DEL in alts:
        span_i = alts.index(SPAN_DEL) + 1
        keep = [i for i in range(n_allele) if i != span_i]
        if len(keep) <= 1:
            return None
        alts = [alts[i - 1] for i in keep if i > 0]
        ad = [ad[i] for i in keep]
        gls, gt_alleles, _ = _subset_diploid_gls(gls, n_allele, keep)
        remap = {old: new for new, old in enumerate(keep)}
        remap[span_i] = 0  # * → REF for the emitted genotype
        best_i, best_j = remap[int(best_i)], remap[int(best_j)]
        if best_i > best_j:
            best_i, best_j = best_j, best_i
        if best_i == 0 and best_j == 0:
            return None
        best = gt_alleles.index((best_i, best_j))
        best_gl = gls[best]
        pls = [int(round(min(9999.0, max(0.0, 10.0 * (best_gl - gl))))) for gl in gls]
        dp = int(sum(ad))
        gq = min(99, pls[0] if best != 0 else (min(pls[1:]) if len(pls) > 1 else 0))
        n_allele = len(keep)

    # Also drop unused concrete ALTs so AD length matches alleles hap.py keeps
    # after GT-based allele selection (max_ad = max(GT) + 1).
    used = sorted({0, int(best_i), int(best_j)})
    if used != list(range(n_allele)):
        alts = [alts[i - 1] for i in used if i > 0]
        ad = [ad[i] for i in used]
        gls, gt_alleles, _ = _subset_diploid_gls(gls, n_allele, used)
        remap = {old: new for new, old in enumerate(used)}
        best_i, best_j = remap[int(best_i)], remap[int(best_j)]
        if best_i > best_j:
            best_i, best_j = best_j, best_i
        best = gt_alleles.index((best_i, best_j))
        best_gl = gls[best]
        pls = [int(round(min(9999.0, max(0.0, 10.0 * (best_gl - gl))))) for gl in gls]
        dp = int(sum(ad))
        gq = min(99, pls[0] if best != 0 else (min(pls[1:]) if len(pls) > 1 else 0))
        n_allele = len(used)

    if not alts or len(ad) != 1 + len(alts):
        raise RuntimeError(
            f"AD/ALT length mismatch at {site.chrom}:{int(site.pos)}: "
            f"ad={ad!r} alts={alts!r}"
        )

    # Minimal representation: drop shared prefix (keep 1 anchor base) and
    # shared suffix so hap.py does not warn about multi-base REF padding.
    pos, ref, alts = _minimal_alleles(int(site.pos), site.ref, alts)

    return {
        "chrom": site.chrom,
        "pos": pos,
        "ref": ref,
        "alts": alts,
        "qual": float(qual),
        "filter": "PASS",
        "gt": (best_i, best_j),
        "pl": pls,
        "ad": ad,
        "dp": dp,
        "gq": int(gq),
    }


def _genotype_region_python(
    *,
    region: AssemblyRegionResult,
    n_haplotypes: int,
    hap_events: Dict[int, Dict[int, Event]],
    log10_lik: Sequence[Sequence[float]],
    snp_heterozygosity: float,
    indel_heterozygosity: float,
    stand_call_conf: float,
    contamination: float,
    max_alternate_alleles: int,
    sample_ploidy: int,
    read_starts: Optional[Sequence[int]] = None,
    read_ends: Optional[Sequence[int]] = None,
) -> List[dict[str, Any]]:
    """
    Genotype one assembly region (pure Python port of HC genotyping + AFC).

    Flow mirrors HaplotypeCallerGenotypingEngine.assignGenotypeLikelihoods /
    GenotypingEngine.calculateGenotypes for a single diploid sample:
      EventMap alleles → overlap-filter reads → marginalize hap LLs →
      diploid GLs → AFC QUAL → emit.

    The stages are separate functions so a parameter search can reuse the ones
    its parameters do not touch: ``_region_site_likelihoods`` (PairHMM only),
    ``_site_genotype_likelihoods`` (+ contamination), the AFC (+ heterozygosity
    priors) and ``_site_call_record`` (+ calling threshold).
    """
    if sample_ploidy != 2:
        raise ValueError(f"Python genotyping supports ploidy=2 only, got {sample_ploidy}")

    sites = _region_site_likelihoods(
        region=region,
        n_haplotypes=n_haplotypes,
        hap_events=hap_events,
        log10_lik=log10_lik,
        max_alternate_alleles=max_alternate_alleles,
        read_starts=read_starts,
        read_ends=read_ends,
    )
    if not sites:
        return []

    c = min(max(float(contamination), 0.0), 0.5)
    ref_pc, snp_pc, indel_pc = _afc_pseudocounts(snp_heterozygosity, indel_heterozygosity)

    out: List[dict[str, Any]] = []
    for site in sites:
        site_gls = _site_genotype_likelihoods(site, c, max_alternate_alleles)
        if site_gls is None:
            continue
        log10_p_ref, log10_absent, _mle = _allele_frequency_calculator_diploid(
            site_gls.gls,
            site_gls.allele_lengths,
            ref_pc,
            snp_pc,
            indel_pc,
            span_del_index=site_gls.span_del_index,
        )
        record = _site_call_record(
            site, site_gls, log10_p_ref, log10_absent, stand_call_conf
        )
        if record is not None:
            out.append(record)
    return out


def collect_site_likelihoods(
    pair_hmm_RH_per_region: PairHMMResult,
    regions: Sequence[AssemblyRegionResult],
    *,
    max_alternate_alleles: int,
    reference_path: Optional[PathLike] = None,
) -> List[SiteLikelihoods]:
    """
    Every candidate locus of a PairHMM result, in the order the emit step visits them.

    Same region walk as ``_write_vcf_from_injected_likelihoods``; the result is
    all a ``StagedGenotyper`` needs, so the PairHMM matrices can be dropped.
    """
    ref = Path(reference_path) if reference_path else _resolve_reference_path(pair_hmm_RH_per_region)
    if len(pair_hmm_RH_per_region.regions) != len(regions):
        raise ValueError(
            "pair_hmm_RH_per_region must be aligned with regions "
            f"(pairhmm={len(pair_hmm_RH_per_region.regions)}, regions={len(regions)})"
        )
    sites: List[SiteLikelihoods] = []
    with pysam.FastaFile(str(ref)) as fasta:
        for i, region in enumerate(regions):
            pm: PairHMMRegionResult = pair_hmm_RH_per_region.regions[i]
            lik_rows = pm.log10_lik
            if not lik_rows:
                continue
            n_hap = len(lik_rows[0])
            if any(len(row) != n_hap for row in lik_rows):
                continue
            trim_haps = list(pm.haplotypes)
            if len(trim_haps) != n_hap:
                continue
            sites.extend(
                _region_site_likelihoods(
                    region=region,
                    n_haplotypes=n_hap,
                    hap_events=_events_from_trimmed_haplotypes(trim_haps, fasta),
                    log10_lik=lik_rows,
                    max_alternate_alleles=int(max_alternate_alleles),
                    read_starts=list(pm.read_starts),
                    read_ends=list(pm.read_ends),
                )
            )
    return sites


class StagedGenotyper:
    """
    Genotype one set of site likelihoods many times, redoing only what changed.

    ``contamination_fraction_to_filter`` reruns downsampling and the GLs,
    ``indel_heterozygosity`` reruns the allele-frequency model on cached GLs,
    and ``stand_call_conf`` only re-applies the threshold. Records are the ones
    ``_genotype_region_python`` produces for the same parameters.
    """

    def __init__(
        self,
        sites: Sequence[SiteLikelihoods],
        *,
        snp_heterozygosity: float,
        max_alternate_alleles: int,
    ) -> None:
        self.sites = list(sites)
        self.snp_heterozygosity = float(snp_heterozygosity)
        self.max_alternate_alleles = int(max_alternate_alleles)
        self._gls_key: Optional[float] = None
        self._gls: List[Optional[SiteGenotypeLikelihoods]] = []
        self._afc_key: Optional[Tuple[float, float]] = None
        self._afc: List[Optional[Tuple[float, List[float]]]] = []

    def _site_gls(self, contamination: float) -> List[Optional[SiteGenotypeLikelihoods]]:
        c = min(max(float(contamination), 0.0), 0.5)
        if self._gls_key != c:
            # One random stream per calling run, drawn in site order.
            _reset_contam_rng()
            self._gls = [
                _site_genotype_likelihoods(site, c, self.max_alternate_alleles)
                for site in self.sites
            ]
            self._gls_key = c
            self._afc_key = None
        return self._gls

    def _site_afc(
        self, contamination: float, indel_heterozygosity: float
    ) -> List[Optional[Tuple[float, List[float]]]]:
        site_gls = self._site_gls(contamination)
        key = (self._gls_key, float(indel_heterozygosity))
        if self._afc_key != key:
            ref_pc, snp_pc, indel_pc = _afc_pseudocounts(
                self.snp_heterozygosity, indel_heterozygosity
            )
            afc: List[Optional[Tuple[float, List[float]]]] = []
            for g in site_gls:
                if g is None:
                    afc.append(None)
                    continue
                log10_p_ref, log10_absent, _mle = _allele_frequency_calculator_diploid(
                    g.gls,
                    g.allele_lengths,
                    ref_pc,
                    snp_pc,
                    indel_pc,
                    span_del_index=g.span_del_index,
                )
                afc.append((log10_p_ref, log10_absent))
            self._afc = afc
            self._afc_key = key
        return self._afc

    def calls(
        self,
        *,
        indel_heterozygosity: float,
        contamination_fraction_to_filter: float,
        stand_call_conf: float,
    ) -> List[Tuple[int, dict[str, Any]]]:
        """Emitted ``(site index, record)`` pairs, in site order."""
        afc = self._site_afc(contamination_fraction_to_filter, indel_heterozygosity)
        out: List[Tuple[int, dict[str, Any]]] = []
        for idx, (site, g, post) in enumerate(zip(self.sites, self._gls, afc)):
            if g is None or post is None:
                continue
            record = _site_call_record(site, g, post[0], post[1], stand_call_conf)
            if record is not None:
                out.append((idx, record))
        return out


def write_call_records_vcf(
    records: Sequence[dict[str, Any]],
    output_vcf: PathLike,
    reference_path: PathLike,
) -> str:
    """Write genotyped records the way ``emit_call_record`` does (sorted, bgzipped, indexed)."""
    out = Path(output_vcf)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r["chrom"], r["pos"], r["ref"], ",".join(r["alts"])))
    if not ordered:
        _write_empty_vcf(out)
    else:
        _write_variant_records_vcf(out, Path(reference_path), ordered)
    return str(out.resolve())


def _estimate_allele_depth(
    read_allele_ll: Sequence[Sequence[float]], n_allele: int
) -> List[int]:
    counts = [0] * n_allele
    for ll in read_allele_ll:
        best = max(range(n_allele), key=lambda a: ll[a])
        counts[best] += 1
    return counts


def _write_variant_records_vcf(
    out: Path, reference_fasta: Path, records: Sequence[dict[str, Any]]
) -> None:
    sample = "sample"
    contig_lines: List[str] = []
    fai = Path(str(reference_fasta) + ".fai")
    if fai.is_file():
        with fai.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split("\t")
                if len(parts) >= 2:
                    contig_lines.append(
                        f"##contig=<ID={parts[0]},length={int(parts[1])}>"
                    )
    if not contig_lines:
        seen = sorted({r["chrom"] for r in records})
        contig_lines = [f"##contig=<ID={c},length=1>" for c in seen]

    header = "\n".join(
        [
            "##fileformat=VCFv4.2",
            "##source=gatk_hc_python_genotyper",
            *contig_lines,
            '##FILTER=<ID=PASS,Description="All filters passed">',
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
            '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
            '##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">',
            '##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled genotype likelihoods">',
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}",
        ]
    )

    plain = Path(str(out)[:-3]) if str(out).endswith(".vcf.gz") else out
    with plain.open("w", encoding="utf-8") as fh:
        fh.write(header + "\n")
        for r in records:
            alts_list = list(r["alts"])
            ad_list = list(r["ad"])
            # Final guard: hap.py requires len(AD) == 1 + len(ALT).
            if len(ad_list) != 1 + len(alts_list):
                n = 1 + len(alts_list)
                if len(ad_list) > n:
                    ad_list = ad_list[:n]
                else:
                    ad_list = ad_list + [0] * (n - len(ad_list))
            alts = ",".join(alts_list)
            gt = f"{r['gt'][0]}/{r['gt'][1]}"
            ad = ",".join(str(x) for x in ad_list)
            pl = ",".join(str(x) for x in r["pl"])
            qual = f"{r['qual']:.2f}"
            fh.write(
                f"{r['chrom']}\t{r['pos']}\t.\t{r['ref']}\t{alts}\t{qual}\t"
                f"{r['filter']}\t.\tGT:AD:DP:GQ:PL\t"
                f"{gt}:{ad}:{r['dp']}:{r['gq']}:{pl}\n"
            )

    if str(out).endswith(".gz"):
        pysam.tabix_compress(str(plain), str(out), force=True)
        plain.unlink(missing_ok=True)
        try:
            pysam.tabix_index(str(out), preset="vcf", force=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not index VCF %s: %s", out, exc)
    elif plain != out:
        plain.replace(out)


def _resolve_reference_path(pair_hmm_RH_per_region: PairHMMResult) -> Path:
    ref = pair_hmm_RH_per_region.reference_path
    if ref is None:
        raise ValueError(
            "pair_hmm_RH_per_region.reference_path is missing; "
            "re-run calculate_pair_hmm_RH_per_region"
        )
    return Path(ref)


def _read_calls_grouped_by_region(
    vcf_path: Path, regions: Sequence[AssemblyRegionResult]
) -> List[List[dict[str, Any]]]:
    out: List[List[dict[str, Any]]] = [[] for _ in regions]
    with pysam.VariantFile(str(vcf_path)) as vf:
        sample_name = next(iter(vf.header.samples), "SAMPLE")
        for rec in vf.fetch():
            for i, r in enumerate(regions):
                if rec.contig == r.chrom and int(r.active_start) <= rec.pos <= int(r.active_end):
                    gt = rec.samples[sample_name].get("GT")
                    out[i].append(
                        {
                            "chrom": rec.contig,
                            "pos": rec.pos,
                            "ref": rec.ref,
                            "alt": list(rec.alts or []),
                            "qual": rec.qual,
                            "filter": tuple(rec.filter.keys()),
                            "gt": gt,
                        }
                    )
                    break
    return out


def _write_empty_vcf(out: Path, reads: Sequence[pysam.AlignedSegment] = ()) -> None:
    sample = "SAMPLE"
    contig_lines = ["##contig=<ID=unknown,length=1>"]
    if reads:
        bam_header = reads[0].header
        if bam_header is not None and bam_header.nreferences:
            contig_lines = [
                f"##contig=<ID={bam_header.references[i]},length={int(bam_header.lengths[i])}>"
                for i in range(bam_header.nreferences)
            ]
    header_text = "\n".join(
        [
            "##fileformat=VCFv4.2",
            *contig_lines,
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\n",
        ]
    )
    plain = Path(str(out)[:-3]) if str(out).endswith(".vcf.gz") else out
    plain.write_text(header_text, encoding="utf-8")
    if str(out).endswith(".gz"):
        pysam.tabix_compress(str(plain), str(out), force=True)
        plain.unlink(missing_ok=True)
        try:
            pysam.tabix_index(str(out), preset="vcf", force=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not index empty VCF %s: %s", out, exc)
