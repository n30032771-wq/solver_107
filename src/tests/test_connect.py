"""Connect tests to gatk_hc helpers."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python test_gatk.py` from tests/ without installing the package.
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from gatk_hc.activity import calculate_active_probability
from gatk_hc.assembly_regions import (
    AssemblyRegionResult,
    contig_length_from_fasta,
    cut_assembly_regions,
)
from gatk_hc.genotyping import (
    CallRecordResult,
    GenotypeLikelihoodsResult,
    SiteQualityPhredResult,
    emit_call_record,
    generate_vcf_file,
    genotype_from_haplotypes_per_region,
    get_site_qual_phred_per_region,
    _events_from_trimmed_haplotypes,
)
from gatk_hc.haplotypes import (
    AssembledHaplotype,
    HaplotypeAssemblyResult,
    _check_haplotypes_per_region,
    check_haplotypes_per_region,
    subset_haplotype_assembly,
)
from gatk_hc.bam_io import load_detached_reads
from gatk_hc.pair_hmm import (
    PairHMMRegionResult,
    PairHMMResult,
    TrimmedHaplotype,
    calculate_pair_hmm_RH_per_region,
    from_AssembledHaplotype_to_TrimmedHaplotype,
)
from gatk_hc.read_filter import (
    clip_reads_by_soft_clipped_bases,
    filter_reads_by_mapq_and_mrpas,
    load_clipped_reads,
    start_clip_bam,
)
from gatk_hc.scoring import adv2_scoring_machine
from gatk_hc.vcf_compare import (
    CompareResult,
    _compare_truthVCF_vs_outputVCF,
    compare_truth_vs_output_vcf,
)

__all__ = [
    "filter_reads_by_mapq_and_mrpas",
    "load_detached_reads",
    "calculate_active_probability",
    "clip_reads_by_soft_clipped_bases",
    "start_clip_bam",
    "load_clipped_reads",
    "cut_assembly_regions",
    "contig_length_from_fasta",
    "AssemblyRegionResult",
    "AssembledHaplotype",
    "HaplotypeAssemblyResult",
    "check_haplotypes_per_region",
    "_check_haplotypes_per_region",
    "subset_haplotype_assembly",
    "PairHMMRegionResult",
    "PairHMMResult",
    "TrimmedHaplotype",
    "calculate_pair_hmm_RH_per_region",
    "from_AssembledHaplotype_to_TrimmedHaplotype",
    "GenotypeLikelihoodsResult",
    "SiteQualityPhredResult",
    "CallRecordResult",
    "genotype_from_haplotypes_per_region",
    "get_site_qual_phred_per_region",
    "emit_call_record",
    "generate_vcf_file",
    "CompareResult",
    "compare_truth_vs_output_vcf",
    "_compare_truthVCF_vs_outputVCF",
    "adv2_scoring_machine",
    "_events_from_trimmed_haplotypes",
]
