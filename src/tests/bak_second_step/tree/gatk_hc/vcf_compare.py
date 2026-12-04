"""VCF concordance helpers (truth vs HC output)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Set, Tuple

import pysam

SiteKey = Tuple[str, int, str, Tuple[str, ...]]  # chrom, pos, ref, alts


@dataclass
class CompareResult:
    truth_n: int
    output_n: int
    tp: int
    fp: int
    fn: int
    gt_match: int
    gt_mismatch: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def _normalize_alts(alts: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not alts:
        return tuple()
    return tuple(sorted(alts))


def _site_key(rec: pysam.VariantRecord) -> SiteKey:
    return (rec.contig, int(rec.pos), rec.ref, _normalize_alts(rec.alts))


def _genotype_tuple(rec: pysam.VariantRecord, sample: str) -> Optional[Tuple]:
    if sample not in rec.samples:
        return None
    gt = rec.samples[sample].get("GT")
    if gt is None:
        return None
    alleles = tuple(None if a is None else int(a) for a in gt)
    if all(a is not None for a in alleles):
        return tuple(sorted(alleles))
    return alleles


def _resolve_index(vcf_path: str, index_path: Optional[str]) -> Optional[str]:
    if index_path:
        idx = Path(index_path)
        if not idx.is_file():
            raise FileNotFoundError(f"VCF index not found: {index_path}")
        return str(idx)
    path = Path(vcf_path)
    for suffix in (".tbi", ".csi"):
        cand = Path(str(path) + suffix)
        if cand.is_file():
            return str(cand)
    # Also accept sibling stem.tbi for foo.vcf.gz → foo.vcf.gz.tbi already covered.
    return None


def _load_site_map(
    vcf_path: str,
    index_path: Optional[str],
) -> Tuple[Dict[SiteKey, dict], list]:
    """Load variant fields keyed by site (plain dicts; safe after file close)."""
    path = Path(vcf_path)
    if not path.is_file():
        raise FileNotFoundError(f"VCF not found: {vcf_path}")
    kwargs = {}
    resolved = _resolve_index(vcf_path, index_path)
    if resolved:
        kwargs["index_filename"] = resolved

    sites: Dict[SiteKey, dict] = {}
    samples: list = []
    with pysam.VariantFile(str(path), **kwargs) as vf:
        samples = list(vf.header.samples)
        sample = samples[0] if samples else None
        for rec in vf:
            if rec.alts and any(str(a).startswith("<") for a in rec.alts):
                continue
            key = _site_key(rec)
            entry = {
                "chrom": rec.contig,
                "pos": int(rec.pos),
                "ref": rec.ref,
                "alts": _normalize_alts(rec.alts),
                "qual": rec.qual,
                "filter": tuple(rec.filter.keys()) if rec.filter is not None else tuple(),
                "gt": _genotype_tuple(rec, sample) if sample else None,
            }
            sites.setdefault(key, entry)
    return sites, samples


def compare_truth_vs_output_vcf(
    truth_vcf: str,
    truth_vcf_index: str,
    output_vcf: str,
    output_vcf_index: Optional[str] = None,
    *,
    require_exact: bool = False,
) -> CompareResult:
    """
    Compare truth vs output VCF at site level (CHROM/POS/REF/ALT) and GT.

    ``output_vcf_index`` is optional; ``.tbi`` / ``.csi`` next to the VCF is used
    when present.
    """
    truth_sites, truth_samples = _load_site_map(truth_vcf, truth_vcf_index)
    output_sites, output_samples = _load_site_map(output_vcf, output_vcf_index)

    truth_keys: Set[SiteKey] = set(truth_sites)
    output_keys: Set[SiteKey] = set(output_sites)

    tp_keys = sorted(truth_keys & output_keys)
    fp_keys = sorted(output_keys - truth_keys)
    fn_keys = sorted(truth_keys - output_keys)

    gt_match = 0
    gt_mismatch = 0
    for key in tp_keys:
        if truth_sites[key]["gt"] == output_sites[key]["gt"]:
            gt_match += 1
        else:
            gt_mismatch += 1

    result = CompareResult(
        truth_n=len(truth_keys),
        output_n=len(output_keys),
        tp=len(tp_keys),
        fp=len(fp_keys),
        fn=len(fn_keys),
        gt_match=gt_match,
        gt_mismatch=gt_mismatch,
    )

    print("=== VCF concordance: truth vs output ===")
    print(f"truth:  {truth_vcf}")
    print(f"output: {output_vcf}")
    print(f"samples truth={truth_samples}  output={output_samples}")
    print(f"truth sites:  {result.truth_n}")
    print(f"output sites: {result.output_n}")
    print(f"TP: {result.tp}   FP: {result.fp}   FN: {result.fn}")
    print(
        f"precision={result.precision:.6f}  recall={result.recall:.6f}  F1={result.f1:.6f}"
    )
    print(f"GT match among TP: {result.gt_match}  mismatch: {result.gt_mismatch}")

    if require_exact:
        assert result.fp == 0 and result.fn == 0, (
            f"Site sets differ: FP={result.fp} FN={result.fn}"
        )
        assert result.gt_mismatch == 0, f"GT mismatches: {result.gt_mismatch}"
        print("EXACT MATCH")
    elif result.fp == 0 and result.fn == 0 and result.gt_mismatch == 0:
        print("EXACT MATCH")
    else:
        print("NOT exact match")

    return result


# Alias matching the test call name.
_compare_truthVCF_vs_outputVCF = compare_truth_vs_output_vcf
