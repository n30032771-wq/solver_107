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
    adv2_scoring_machine,
)
from test_method import (
    get_count_of_events, get_region_cnt, get_region_and_padding,
    get_candidated_positions,
    get_quality_of_act_prob,
    rebuild_candidated_positions,
    events_filtering_in_region,
)
from truth import (
    TruthVariant,
    intersect_haplotype_events_per_region as _intersect_haplotype_events_per_region,
)
from datetime import datetime, timezone
from pathlib import Path
import time
import pysam
from gatk_hc.tempfiles import cleanup_by_prefixes, cleanup_registered, mkdtemp

# Ephemeral temps created inside the gcp/gmr/bqs/scc search. Keep
# gatk_hc_filt_* (filtered BAM) and gatk_hc_haps_* (assembly TSVs).
_LOOP_TEMP_PREFIXES = (
    "gatk_hc_pairhmm_",
    "gatk_hc_emit_",
    "gatk_hc_adv2_",
)

# Persistent search log (not under gatk_hc_* so cleanup_registered leaves it).
_SEARCH_LOG_PATH = Path(__file__).resolve().parent / "logs" / "param_search.log"


def remove_no_needed_temp_files() -> int:
    """
    Free disk from one search iteration without killing shared pipeline state.

    Removes PairHMM / emit-VCF / ADV2-scoring temp dirs registered by this
    process. Leaves filtered BAM and haplotype-assembly dirs in place so the
    next PairHMM / genotype cycle can reuse them.
    """
    return cleanup_by_prefixes(_LOOP_TEMP_PREFIXES)


def save_log(
    *,
    gcp: float,
    gmr: float,
    bqs: int,
    stand_call_conf: float,
    score: float,
    log_path: Path = _SEARCH_LOG_PATH,
) -> Path:
    """
    Append one fixed-format record for a new best ADV2 configuration.

    Survives temp cleanup: written outside ``gatk_hc_*`` temp dirs.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = (
        f"{ts}\t"
        f"score={float(score):.6f}\t"
        f"gcp={float(gcp):.4g}\t"
        f"gmr={float(gmr):.4g}\t"
        f"bqs={int(bqs)}\t"
        f"stand_call_conf={float(stand_call_conf):.4g}\n"
    )
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    return log_path


def main(round_input_data_path: dict):
    try:
        _run_pipeline(round_input_data_path)
    finally:
        # Only removes dirs registered by this process (gatk_hc_* owned paths),
        # including PairHMM / haplotype / emit / ADV2 scoring temps.
        removed = cleanup_registered()
        print(f"cleaned {removed} temporary path(s)", flush=True)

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
    min_mapping_quality_score=40   # MAPQ
    max_reads_per_alignment_start=5 # MRPAS
    dont_use_soft_clipped_bases=True
    min_base_quality_score=30

    heterozygosity=0.01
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
    haplotype_java_options="-Xmx1g -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
    base_quality_score_threshold=20
    pcr_indel_model="AGGRESSIVE"
    # --- ADV2 five knobs ---
    # indel_het=0.00025 → ADV2 86.28 (core↑ but +23 FP). Back to stock 0.0002.
    pair_hmm_gap_continuation_penalty=2
    phred_scaled_global_read_mismapping_rate=60
    indel_heterozygosity=0.001
    # Match gatk_std.conf (the GATK reference run on this round).
    stand_call_conf=20.0
    max_alternate_alleles=2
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

    # =========== search candidated positions for assembly regions===========
    candidated_positions = get_candidated_positions(
        reads=reads,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        min_base_quality_score=30,
        heterozygosity=0.01,
    )

    if len(candidated_positions) < 10000:
        candidated_positions = get_candidated_positions(
            reads=reads,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            min_base_quality_score=15,
            heterozygosity=0.01,
        )


    start_time = time.time()

    def first_step(mbq):

        # =========== active_probability ===========
        # Soft clips must still be present here: stock HC propagates HQ soft clips
        # into the activity profile before assembly-time hard-clipping.
        active_probability = calculate_active_probability(
            min_base_quality_score=mbq,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            heterozygosity=heterozygosity,
            num_workers=activity_workers,
            java_options=activity_java_options,
            bam_path=filtered_bam,
            min_mapping_quality=min_mapping_quality_score,
            max_reads_per_alignment_start=max_reads_per_alignment_start,
        )

        # =========== active probability threshold ===========
        cycle_cnt = 20
        act_prob_start = 0.015
        act_prob_end = 0.04
        flag = 0

        std_prob_quality = 0.9800

        active_probs = sorted(active_probability["probs"].items(), key=lambda x: x[0])
        while cycle_cnt > 0:
            cycle_cnt -= 1
            act_prob = (act_prob_start + act_prob_end) / 2
            region_cnt = get_region_cnt(active_probs, act_prob)
            quality_of_act_prob = get_quality_of_act_prob(active_probs, candidated_positions, act_prob)
            if region_cnt < 10000 or quality_of_act_prob < std_prob_quality:
                act_prob_end = act_prob
            else:
                flag = 1
                act_prob_start = act_prob
        
        active_probability.clear()
        
        return act_prob_start, active_probs, candidated_positions, flag

    active_probability_threshold, active_probs, candidated_positions,flag = first_step(min_base_quality_score)
    if flag == 0:
        print("No variant found, reducing base quality score")
        min_base_quality_score = 15
        min_dangling_branch_length = 4
        active_probability_threshold, active_probs, candidated_positions, flag = first_step(min_base_quality_score, )

    print(f"original active probability threshold: {active_probability_threshold}")
    # active_probability_threshold = 0.0204
    truth_variant.check_positions(active_probs, threshold=active_probability_threshold, candidated_positions=candidated_positions)
    candidated_positions, active_probability_threshold = rebuild_candidated_positions(candidated_positions, active_probability_threshold, active_probs)
    region_cnt = get_region_cnt(active_probs, active_probability_threshold)
    print(f"Active probability threshold: {active_probability_threshold}, region count: {region_cnt}")
    print(f"time: {time.time() - start_time:.2f}s")

    # ── Clipped reads using dont_use_soft_clipped_bases (assembly-time) ──
    reads = clip_reads_by_soft_clipped_bases(
        reads=reads,
        dont_use_soft_clipped_bases=dont_use_soft_clipped_bases,
    )

    # Sparse map for cut_assembly_regions; sorted items list stays for threshold helpers.
    probs_map = dict(active_probs)

    region_and_padding = get_region_and_padding(active_probs, active_probability_threshold)
    max_assembly_region_size = region_and_padding["max_region_size"]
    min_assembly_region_size = region_and_padding["min_region_size"]
    assembly_region_padding = region_and_padding["padding"]
    print(f"max_assembly_region_size: {max_assembly_region_size}, min_assembly_region_size: {min_assembly_region_size}, assembly_region_padding: {assembly_region_padding}")

    # ── active assembly regions ──────────────────────────────
    # Pass sparse {pos: prob} map (not values-only list) so missing loci densify to 0.
    # Pad against full contig length (HC AssemblyRegion), not just -L end.
    contig_len = contig_length_from_fasta(
        round_input_data_path["reference_path"], region["chr"]
    )

    def second_step(padding: int):
        # Padding only expands each region's padded span; active cuts stay identical.
        active_regions = cut_assembly_regions(
            region=region,
            probs=probs_map,
            threshold=active_probability_threshold,
            min_region_size=min_assembly_region_size,
            max_region_size=max_assembly_region_size,
            padding=padding,
            contig_length=contig_len,
        )
        print(f"active_regions: {len(active_regions)}")
        haplotype_assembly = _check_haplotypes_per_region(
            reads=reads,
            active_regions=active_regions,
            full_region=region,
            reference_path=round_input_data_path["reference_path"],
            min_base_quality_score=min_base_quality_score,
            
            pruning=min_pruning,
            recover_all_dangling_branches=recover_all_dangling_branches,
            min_dangling_branch_length=min_dangling_branch_length,
            max_num_haplotypes_in_population=max_num_haplotypes_in_population,

            region_chunk_size=haplotype_chunk_size,
            num_workers=haplotype_workers,
            java_options=haplotype_java_options,
        )

        haplotype_events_per_region = []
        removed_events = set()

        with pysam.FastaFile(str(round_input_data_path["reference_path"])) as fasta:
            for i, ar in enumerate(active_regions):
                
                haplotypes = from_AssembledHaplotype_to_TrimmedHaplotype(
                    haplotype_assembly.haplotypes_per_region[i],
                    ar,
                    contig_length=fasta.get_reference_length(ar.chrom),
                )
                events = _events_from_trimmed_haplotypes(haplotypes, fasta)
                n_hap = len(haplotypes)

                filtered_events = events_filtering_in_region(
                    region=ar,
                    n_haplotypes=n_hap,
                    hap_events=events,
                )
                # Truth check expects Dict[hap_index, Dict[start, Event]].
                region_maps: dict = {}
                for hi, event in enumerate(filtered_events):
                    if int(event.start) - 1 not in candidated_positions:
                        removed_events.add(event)
                    region_maps[hi] = {int(event.start): event}
                haplotype_events_per_region.append(region_maps)

        # count indel_events and snp_events in removed_events
        indel_events_truth = 0
        indel_events_false = 0
        snp_events_truth = 0
        snp_events_false = 0
        for event in removed_events:
            chk = truth_variant.check_truth_event(event)
            if event.is_snp:
                if chk:
                    snp_events_truth += 1
                else:
                    snp_events_false += 1
            else:
                if chk:
                    indel_events_truth += 1
                else:
                    indel_events_false += 1

        print(f"    indel events truth: {indel_events_truth}, indel events false: {indel_events_false}")
        print(f"    snp events truth: {snp_events_truth}, snp events false: {snp_events_false}")
        print(f"    removed events truth: {indel_events_truth+snp_events_truth}, removed events false: {indel_events_false+snp_events_false}")
        print(f"    removed events: {len(removed_events)}")

        summary_removed_events = (indel_events_false, indel_events_truth, snp_events_false, snp_events_truth)
        return haplotype_events_per_region, removed_events, active_regions, haplotype_assembly, summary_removed_events

    haplotype_events_per_region, removed_events, active_regions, haplotype_assembly, summary_removed_events = second_step(
        padding=assembly_region_padding
    )
    
    print(f"time: {time.time() - start_time:.2f}s")

    print("======= haplotype events per region =======")
    truth_variant.check_haplotype_events_vs_truth(haplotype_events_per_region, None)
    print("=" * 60)

    # ── PairHMM → genotype → VCF → hap.py / ADV2 (same metric as GATK image) ──
    def third_step():
        return calculate_pair_hmm_RH_per_region(
            haplotype_assembly=haplotype_assembly,
            reads=reads,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            min_mapping_quality_score=min_mapping_quality_score,
            pair_hmm_gap_continuation_penalty=pair_hmm_gap_continuation_penalty,
            pcr_indel_model=pcr_indel_model,
            phred_scaled_global_read_mismapping_rate=phred_scaled_global_read_mismapping_rate,
            base_quality_score_threshold=base_quality_score_threshold,
            region_chunk_size=haplotype_chunk_size,
            num_workers=haplotype_workers,
            java_options=haplotype_java_options,
        )

    def fourth_step(stand_call_conf: float, pair_hmm_RH_per_subregion: dict):
        gt_per_region = genotype_from_haplotypes_per_region(
            haplotypes=haplotype_assembly,
            lik_call=pair_hmm_RH_per_subregion,
            sample_ploidy=sample_ploidy,
            max_alternate_alleles=max_alternate_alleles,
        )
        site_per_region = get_site_qual_phred_per_region(
            lik_call=pair_hmm_RH_per_subregion,
            snp_heterozygosity=heterozygosity,
            indel_heterozygosity=indel_heterozygosity,
            alleles=haplotype_assembly,
        )
        # emit_call_record already writes a temp VCF under a registered gatk_hc_*
        # dir; hap.py needs that file on disk, but we do not publish a permanent
        # out/calls.vcf.gz. cleanup_registered() removes the temp tree on exit.
        call = emit_call_record(
            site_per_region,
            gt_per_region,
            standard_min_confidence_threshold_for_calling=stand_call_conf,
            emit_ref_confidence=None,
            chrom=region["chr"],
            pos=active_regions,
            contamination_fraction_to_filter=contamination_fraction_to_filter,
            min_mapping_quality_score=min_mapping_quality_score,
        )
        if call.vcf_path is None or not call.vcf_path.is_file():
            raise RuntimeError("emit_call_record did not produce a temp VCF")

        score_dir = mkdtemp(prefix="gatk_hc_adv2_")
        evidence = adv2_scoring_machine(
            str(call.vcf_path),
            round_input_data_path["truth_vcf"],
            round_input_data_path["truth_vcf_index"],
            work_dir=score_dir,
        )
        # ADV2 TP/FP/FN are printed by AdvancedScorer (full hap.py classes).
        # evidence["SNP"/"INDEL"] are mutations.vcf-filtered only — do not print
        # them as the round score breakdown.
        return float(evidence["ADV"]["advanced_score"])

    max_score = 0.0
    for gcp in range(2, 3):
        pair_hmm_gap_continuation_penalty = gcp
        for gmr in range(60, 61, 3):
            phred_scaled_global_read_mismapping_rate = gmr
            print(f"new-start: gcp-> {gcp}, gmr-> {gmr}")
            for bqs in range(10, 11):
                base_quality_score_threshold = bqs
                pair_hmm_RH_per_subregion = third_step()
                for i in range(30, 50, 2):
                    score = fourth_step(
                        stand_call_conf=i,
                        pair_hmm_RH_per_subregion=pair_hmm_RH_per_subregion,
                    )
                    # Drop emit/ADV2 temps every scc trial (largest per-iter disk use).
                    remove_no_needed_temp_files()
                    print(f"score: {score}")
                    if score < 86.3:
                        break
                    if score > max_score:
                        max_score = score
                        print(f"======= new Max Score: {max_score:.6f} ======= ")
                        print(f"gcp: {gcp}, gmr: {gmr}, bqs: {bqs}, stand_call_conf: {i}")
                        save_log(gcp=gcp, gmr=gmr, bqs=bqs, stand_call_conf=i, score=max_score)
                # for i in range(50, 101, 10):
                #     score = fourth_step(
                #         stand_call_conf=i,
                #         pair_hmm_RH_per_subregion=pair_hmm_RH_per_subregion,
                #     )
                #     # Drop emit/ADV2 temps every scc trial (largest per-iter disk use).
                #     remove_no_needed_temp_files()
                #     if score < 86.3:
                #         break
                #     if score > max_score:
                #         max_score = score
                #         print(f"======= new Max Score: {max_score:.6f} ======= ")
                #         print(f"gcp: {gcp}, gmr: {gmr}, bqs: {bqs}, stand_call_conf: {i}")
                #         save_log(gcp=gcp, gmr=gmr, bqs=bqs, stand_call_conf=i, score=max_score)
                # # Also drop this iteration's PairHMM work dir before the next bqs.
                # remove_no_needed_temp_files()
                del pair_hmm_RH_per_subregion

    # print(f"============ final configuration parameters =============")
    # print(f"min_mapping_quality_score: {min_mapping_quality_score}")
    # print(f"max_reads_per_alignment_start: {max_reads_per_alignment_start}")
    # print(f"dont_use_soft_clipped_bases: {dont_use_soft_clipped_bases}")
    # print(f"min_base_quality_score: {min_base_quality_score}")
    # print(f"heterozygosity: {heterozygosity}")
    # print(f"active_probability_threshold: {active_probability_threshold}")
    # print(f"assembly_region_padding: {assembly_region_padding}")
    # print(f"max_assembly_region_size: {max_assembly_region_size}")
    # print(f"min_assembly_region_size: {min_assembly_region_size}")
    # print(f"min_pruning: {min_pruning}")
    # print(f"recover_all_dangling_branches: {recover_all_dangling_branches}")
    # print(f"min_dangling_branch_length: {min_dangling_branch_length}")
    # print(f"max_num_haplotypes_in_population: {max_num_haplotypes_in_population}")
    # print(f"base_quality_score_threshold: {base_quality_score_threshold}")
    # print(f"pcr_indel_model: {pcr_indel_model}")
    # print(f"pair_hmm_gap_continuation_penalty: {pair_hmm_gap_continuation_penalty}")
    # print(f"phred_scaled_global_read_mismapping_rate: {phred_scaled_global_read_mismapping_rate}")
    # print(f"indel_heterozygosity: {indel_heterozygosity}")
    # print(f"stand_call_conf: {stand_call_conf}")
    # print(f"max_alternate_alleles: {max_alternate_alleles}")
    # print(f"contamination_fraction_to_filter: {contamination_fraction_to_filter}")
    # print(f"sample_ploidy: {sample_ploidy}")
    # print(f"============ final configuration parameters =============")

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
        # "2026-10-20T130600_0000_89.43",
        # "2026-10-27T143400_0000_87.61",
        # "2026-10-27T154600_0000_92.32", #--
        # "2026-10-31T132200_0000_81.09",
        # "2026-10-31T143400_0000_84.89",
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
        break
