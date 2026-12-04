from test_connect import (
    filter_reads_by_mapq_and_mrpas,
    load_detached_reads,
    calculate_active_probability,
    clip_reads_by_soft_clipped_bases,
    cut_assembly_regions,
    contig_length_from_fasta,
    _check_haplotypes_per_region,
    subset_haplotype_assembly,
    _events_from_trimmed_haplotypes,
    from_AssembledHaplotype_to_TrimmedHaplotype,
    calculate_pair_hmm_RH_per_region,
    emit_call_record,
    genotype_from_haplotypes_per_region,
    get_site_qual_phred_per_region,
    generate_vcf_file,
    _compare_truthVCF_vs_outputVCF,
    adv2_scoring_machine,
)
from test_method import (
    get_count_of_events, get_region_cnt, get_region_and_padding,
    get_candidated_positions,
    get_quality_of_act_prob,
    rebuild_candidated_positions,
    calculate_quality_of_events,
    events_filtering_in_region,
    control_parameters,
    get_quality_score_of_removed_events,
    get_stand_call_conf,
    
    )
from truth import (
    TruthVariant,
    intersect_haplotype_events_per_region as _intersect_haplotype_events_per_region,
)
import numpy as np
from pathlib import Path
import shutil
import time
import pysam

from gatk_hc.tempfiles import cleanup_registered, mkdtemp


def main(round_input_data_path: dict):
    try:
        _run_pipeline(round_input_data_path)
    finally:
        # Only removes dirs registered by this process (gatk_hc_* owned paths).
        cleanup_registered()


def _run_pipeline(round_input_data_path: dict):
    # # ======== configurational Parameters ========
    # min_mapping_quality_score=60   # MAPQ
    # max_reads_per_alignment_start=3 # MRPAS
    # dont_use_soft_clipped_bases=True
    # min_base_quality_score=30
    # heterozygosity=0.01
    # active_probability_threshold=0.0204
    # assembly_region_padding=275
    # max_assembly_region_size=600
    # min_assembly_region_size=50
    # min_pruning=2
    # recover_all_dangling_branches=False
    # min_dangling_branch_length=20
    # max_num_haplotypes_in_population=100
    # ------------------------------------------------------
    # ======== configurational Parameters ========
    min_mapping_quality_score=60   # MAPQ
    max_reads_per_alignment_start=5 # MRPAS
    dont_use_soft_clipped_bases=True
    min_base_quality_score=23
    heterozygosity=0.005
    active_probability_threshold=0.0204
    assembly_region_padding=275
    max_assembly_region_size=600
    min_assembly_region_size=250
    min_pruning=2
    recover_all_dangling_branches=False
    min_dangling_branch_length=20
    max_num_haplotypes_in_population=50
    # 15g / 12c: 8×1g SerialGC; defer loading reads until after activity (more RAM for JVMs).
    activity_workers=10
    activity_java_options="-Xmx1024m -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
    haplotype_chunk_size=2500
    haplotype_workers=7
    haplotype_java_options="-Xmx2g -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
    base_quality_score_threshold=27
    pcr_indel_model="AGGRESSIVE"
    # --- ADV2 five knobs ---
    # indel_het=0.00025 → ADV2 86.28 (core↑ but +23 FP). Back to stock 0.0002.
    pair_hmm_gap_continuation_penalty=1
    phred_scaled_global_read_mismapping_rate=45
    indel_heterozygosity=0.00001
    stand_call_conf=42.0
    max_alternate_alleles=4
    contamination_fraction_to_filter=0.0
    sample_ploidy=2
    #==========================================

    # =========== read truth vcf file ===========
    truth_variant = TruthVariant(
        truth_path=round_input_data_path["truth_vcf"], 
        region=round_input_data_path["region"]
    )

    # ======== filter reads from bam file using MAPQ and MRPAS ========
    region = round_input_data_path["region"]
    interval = f"{region['chr']}:{region['start']}-{region['end']}"
    # Keep filtered BAM; defer materializing reads until after activity (frees ~1.5g RAM).
    filtered_bam = mkdtemp(prefix="gatk_hc_filt_") / "filtered.bam"
    filter_reads_by_mapq_and_mrpas(
        round_input_data_path["bam_path"],
        round_input_data_path["bam_bai_path"],
        min_mapping_quality_score,
        max_reads_per_alignment_start,
        intervals=[interval],
        output_bam=filtered_bam,
        materialize_reads=False,
    )
   
    # ── Load filtered reads (deferred so activity JVMs had more RAM) ──
    reads = load_detached_reads(filtered_bam)
    print(f"reads: {len(reads)}")

    start_time = time.time()
    candidated_positions = get_candidated_positions(
        reads=reads,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        min_base_quality_score=20,
        heterozygosity=heterozygosity,
    )

    bef = -1
    cand_set = set()
    for pos in candidated_positions:
        if pos == bef + 1:
            continue
        else :
            bef = pos
            cand_set.add(pos)

    truth_variant.check_start_positions(cand_set)

    candidated_positions = get_candidated_positions(
        reads=reads,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        min_base_quality_score=25,
        heterozygosity=heterozygosity,
    )

    bef = -1
    cand_set = set()
    for pos in candidated_positions:
        if pos == bef + 1:
            continue
        else :
            bef = pos
            cand_set.add(pos)

    truth_variant.check_start_positions(cand_set)


    candidated_positions = get_candidated_positions(
        reads=reads,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        min_base_quality_score=30,
        heterozygosity=heterozygosity,
    )

    bef = -1
    cand_set = set()
    for pos in candidated_positions:
        if pos == bef + 1:
            continue
        else :
            bef = pos
            cand_set.add(pos)
    truth_variant.check_start_positions(cand_set)
    print(f"time: {time.time() - start_time:.2f}s")


def get_round_input_data_path(round_id: str):
    data_path = Path(f"/home/trong/PC/SN_107_test/round_logs/round_data/{round_id}")
    region = data_path / "region.txt"
    with open(region, "r") as f:
        region = f.read().strip()
        
    bam_path = data_path / "input.bam"
    bambai_path = data_path / "input.bam.bai"
    
    region = {
        "chr": region.split(":")[0], 
        "start": int(region.split(":")[1].split("-")[0]), 
        "end": int(region.split(":")[1].split("-")[1])
    }
    reference_path = f"/home/trong/PC/SN_107_test/datasets/reference/{region['chr']}/{region['chr']}.fa"
    reference_fa_path = f"/home/trong/PC/SN_107_test/datasets/reference/{region['chr']}/{region['chr']}.fa.fai"
    truth_vcf = f"/home/trong/PC/SN_107_test/round_logs/round_data/{round_id}/truth.vcf.gz"
    truth_vcf_index = f"/home/trong/PC/SN_107_test/round_logs/round_data/{round_id}/truth.vcf.gz.tbi"

    round_input_data_path = {
        "bam_path": bam_path,
        "bam_bai_path": bambai_path,
        "reference_path": reference_path,
        "reference_fa_path": reference_fa_path,
        "truth_vcf": truth_vcf,
        "truth_vcf_index": truth_vcf_index,
        "region": region,
    }
    return round_input_data_path

if __name__ == "__main__":
    round_ids = [
        "round_180cf0d68bb83a79_86.80",
        # "2026-10-11T044200_0000_87.96",
        "2026-10-20T130600_0000_89.43",
        "2026-10-27T143400_0000_87.61",
        # "2026-10-27T154600_0000_92.32",
        "2026-10-31T132200_0000_81.09",
        "2026-10-31T143400_0000_84.89",
        # "2026-10-27T181000_0000_83.81",
        # "2026-10-27T214600_0000_87.68",
        # "2026-10-28T023400_0000_92.48",
        # "2026-10-28T034600_0000_83.21",
        # "2026-10-28T061000_0000_83.58",
        # "2026-10-28T072200_0000_83.22",
        # "2026-10-28T083400_0000_90.11",
        # "2026-10-28T094600_0000_84.40",
        # "2026-10-28T121000_0000_86.24",
        # "2026-10-28T132200_0000_84.94",
        # "2026-10-28T203400_0000_87.87",
        # "2026-10-29T061000_0000_83.50",
    ]
    for round_id in round_ids:
        print(f"======== Running round {round_id} =========")
        round_input_data_path = get_round_input_data_path(round_id)
        main(round_input_data_path)
        print(f"Round {round_id} completed")
        # break
