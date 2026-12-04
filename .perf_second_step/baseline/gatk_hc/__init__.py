"""
Exact GATK 4.5.0.0 HaplotypeCaller via the official Broad release.

This package does not re-implement HC heuristics. It invokes the official
GATK 4.5.0.0 HaplotypeCaller binary/JAR so algorithms, parameters, and
outputs match Broad's release.
"""

__version__ = "4.5.0.0"
GATK_VERSION = "4.5.0.0"
TOOL_NAME = "HaplotypeCaller"

from .activity import calculate_active_probability  # noqa: E402
from .assembly_regions import (  # noqa: E402
    AssemblyRegionResult,
    contig_length_from_fasta,
    cut_assembly_regions,
)
from .genotyping import (  # noqa: E402
    CallRecordResult,
    GenotypeLikelihoodsResult,
    SiteQualityPhredResult,
    emit_call_record,
    generate_vcf_file,
    genotype_from_haplotypes_per_region,
    get_site_qual_phred_per_region,
)
from .haplotypes import (  # noqa: E402
    AssembledHaplotype,
    HaplotypeAssemblyResult,
    _check_haplotypes_per_region,
    check_haplotypes_per_region,
    subset_haplotype_assembly,
)
from .pair_hmm import (  # noqa: E402
    PairHMMRegionResult,
    PairHMMResult,
    calculate_pair_hmm_RH_per_region,
)
from .read_filter import (  # noqa: E402
    clip_reads_by_soft_clipped_bases,
    filter_reads_by_mapq_and_mrpas,
)
from .scoring import adv2_scoring_machine  # noqa: E402
from .vcf_compare import (  # noqa: E402
    CompareResult,
    _compare_truthVCF_vs_outputVCF,
    compare_truth_vs_output_vcf,
)

__all__ = [
    "GATK_VERSION",
    "TOOL_NAME",
    "filter_reads_by_mapq_and_mrpas",
    "calculate_active_probability",
    "clip_reads_by_soft_clipped_bases",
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
    "calculate_pair_hmm_RH_per_region",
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
]
