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
    get_region_cnt, get_region_and_padding,
    get_candidated_positions,
    get_quality_of_act_prob,
    rebuild_candidated_positions,
    calculate_quality_of_events,
    events_filtering_in_region,
    control_parameters,
    )
from truth import (
    TruthVariant,
    intersect_haplotype_events_per_region as _intersect_haplotype_events_per_region,
)
import numpy as np
from pathlib import Path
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
    min_mapping_quality_score=40   # MAPQ
    max_reads_per_alignment_start=3 # MRPAS
    dont_use_soft_clipped_bases=True
    min_base_quality_score=30
    heterozygosity=0.001
    active_probability_threshold=0.0204
    assembly_region_padding=275
    max_assembly_region_size=600
    min_assembly_region_size=50
    min_pruning=2
    recover_all_dangling_branches=False
    min_dangling_branch_length=20
    max_num_haplotypes_in_population=20
    # 15g / 12c: 8×1g SerialGC; defer loading reads until after activity (more RAM for JVMs).
    activity_workers=8
    activity_java_options="-Xmx1024m -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
    haplotype_chunk_size=2000
    haplotype_workers=4
    haplotype_java_options="-Xmx2g -XX:+UseG1GC -XX:+UseStringDeduplication"
    base_quality_score_threshold=27
    pcr_indel_model="AGGRESSIVE"
    # --- ADV2 five knobs ---
    # indel_het=0.00025 → ADV2 86.28 (core↑ but +23 FP). Back to stock 0.0002.
    pair_hmm_gap_continuation_penalty=1
    phred_scaled_global_read_mismapping_rate=45
    indel_heterozygosity=0.0002
    stand_call_conf=42.0
    max_alternate_alleles=4
    contamination_fraction_to_filter=0.05
    sample_ploidy=2
    #==========================================

    # =========== read truth vcf file ===========
    truth_variant = TruthVariant(
        truth_path=round_input_data_path["truth_vcf"], 
        region=round_input_data_path["region"]
    )

    # ======== filter reads from bam file using MAPQ and MRPAS ========
    start_time = time.time()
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

    def first_step(mbq):

        # =========== active_probability ===========
        # Soft clips must still be present here: stock HC propagates HQ soft clips
        # into the activity profile before assembly-time hard-clipping.
        active_probability = calculate_active_probability(
            reads=[],
            min_base_quality_score=mbq,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            heterozygosity=heterozygosity,
            num_workers=activity_workers,
            java_options=activity_java_options,
            bam_path=filtered_bam,
            min_mapping_quality=0,
            max_reads_per_alignment_start=0,
        )

        # =========== search candidated positions for assembly regions===========
        candidated_positions = get_candidated_positions(
            reads=reads,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            min_base_quality_score=min_base_quality_score,
            heterozygosity=heterozygosity,
        )

        # =========== active probability threshold ===========
        cycle_cnt = 10
        act_prob_start = 0.015
        act_prob_end = 0.04
        flag = 0

        std_prob_quality = 0.99701
        if mbq < 30:
            std_prob_quality = 0.99801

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
        
        return act_prob, active_probs, candidated_positions, flag
        # return active_probability_threshold, active_probs, candidated_positions, 1

    active_probability_threshold, active_probs, candidated_positions,flag = first_step(min_base_quality_score)
    if flag == 0:
        print("No variant found, reducing base quality score")
        min_base_quality_score = 15
        min_dangling_branch_length = 4
        active_probability_threshold, active_probs, candidated_positions, flag = first_step(min_base_quality_score, )

    truth_variant.check_positions(active_probs, threshold=active_probability_threshold, candidated_positions=candidated_positions)
    region_cnt = get_region_cnt(active_probs, active_probability_threshold)
    print(f"Active probability threshold: {active_probability_threshold}, region count: {region_cnt}")

    candidated_positions = rebuild_candidated_positions(candidated_positions, active_probability_threshold, active_probs)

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
    # # assembly_region_padding = region_and_padding["padding"]
    assembly_region_padding = 50
    print(f"Max assembly region size: {max_assembly_region_size}, min assembly region size: {min_assembly_region_size}, assembly region padding: {assembly_region_padding}")


    # ── active assembly regions ──────────────────────────────
    # Pass sparse {pos: prob} map (not values-only list) so missing loci densify to 0.
    # Pad against full contig length (HC AssemblyRegion), not just -L end.
    contig_len = contig_length_from_fasta(
        round_input_data_path["reference_path"], region["chr"]
    )

    start_time = time.time()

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
        haplotype_assembly = _check_haplotypes_per_region(
            reads=reads,
            active_regions=active_regions,
            pruning=min_pruning,
            min_base_quality_score=min_base_quality_score,
            full_region=region,
            reference_path=round_input_data_path["reference_path"],
            recover_all_dangling_branches=recover_all_dangling_branches,
            min_dangling_branch_length=min_dangling_branch_length,
            max_num_haplotypes_in_population=max_num_haplotypes_in_population,
            region_chunk_size=haplotype_chunk_size,
            num_workers=haplotype_workers,
            java_options=haplotype_java_options,
        )

        phmm_per_region = calculate_pair_hmm_RH_per_region(
            haplotype_assembly=haplotype_assembly,
            reads=reads,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            min_mapping_quality_score=min_mapping_quality_score,
            pair_hmm_gap_continuation_penalty=pair_hmm_gap_continuation_penalty, # parameters
            pcr_indel_model=pcr_indel_model,
            phred_scaled_global_read_mismapping_rate=phred_scaled_global_read_mismapping_rate, # parameters
            base_quality_score_threshold=base_quality_score_threshold,
            region_chunk_size=haplotype_chunk_size,
            num_workers=haplotype_workers,
            java_options=haplotype_java_options,
        )

        focus_regions = set()
        haplotype_events_per_region = []
        removed_events = set()

        with pysam.FastaFile(str(round_input_data_path["reference_path"])) as fasta:
            for i, ar in enumerate(active_regions):
                pm = phmm_per_region.regions[i]
                # Prefer PairHMM post-trim haplotypes (column-aligned with log10_lik).
                if pm.haplotypes:
                    events = _events_from_trimmed_haplotypes(pm.haplotypes, fasta)
                    n_hap = len(pm.haplotypes)
                else:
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
                    log10_lik=pm.log10_lik,
                    read_starts=pm.read_starts,
                    read_ends=pm.read_ends,
                )
                # Truth check expects Dict[hap_index, Dict[start, Event]].
                region_maps: dict = {}
                for hi, ev in enumerate(filtered_events):
                    flg = 0
                    for pos in range(ev.start-1, ev.end):
                        if pos not in candidated_positions:
                            flg = 1
                            break
                    if not flg:
                        region_maps[hi] = {int(ev.start): ev}
                        # focus_regions.add(i)
                    else:
                        removed_events.add(ev)
                        focus_regions.add(i)
                haplotype_events_per_region.append(region_maps)

        # count indel_events and snp_events in removed_events
        indel_events = sum(1 for ev in removed_events if not ev.is_snp)
        snp_events = sum(1 for ev in removed_events if ev.is_snp)
        # Genomic order required by DumpPairHMMLikelihoods' forward read cursor.
        focus_regions = sorted(
            focus_regions,
            key=lambda i: (
                str(active_regions[i].chrom),
                int(active_regions[i].padded_start),
                int(active_regions[i].padded_end),
                i,
            ),
        )
        print(f"    indel events: {indel_events}")
        print(f"    snp events: {snp_events}")
        print(f"    removed events: {len(removed_events)}")
        print(f"    focus regions: {len(focus_regions)}")
        return haplotype_events_per_region, removed_events, active_regions, haplotype_assembly, focus_regions

    haplotype_events_per_region, removed_events, active_regions, haplotype_assembly, focus_regions = second_step(
        padding=assembly_region_padding
    )

    # print(f"intersected_events: {len(intersected_events)}")
    print(f"time: {time.time() - start_time:.2f}s")

    print("======= haplotype events per region =======")
    print(f"- if remove events for focus regions:")
    truth_variant.check_haplotype_events_vs_truth(haplotype_events_per_region, focus_regions)
    print(f"- if not remove events for focus regions:")
    truth_variant.check_haplotype_events_vs_truth(haplotype_events_per_region, None)
    print("=" * 100)

    # Subset existing assembly to regions that still need focus (no re-assemble).
    focus_haplotype_assembly = subset_haplotype_assembly(
        haplotype_assembly=haplotype_assembly,
        focus_regions=focus_regions,
    )
    print(
        f"Focus haplotypes: regions={focus_haplotype_assembly.n_regions} "
        f"nonempty={focus_haplotype_assembly.n_nonempty} "
        f"total={focus_haplotype_assembly.n_haplotypes}"
    )

    start_time = time.time()
    def third_step(gcp, gmr, indel_heter, cff, max_aa, heter):
        # Must pass the full reads list: focus_haplotype_assembly.read_ids_per_region
        # still indexes into the original reads[]. PairHMM subsets the BAM itself.
        pair_hmm_RH_per_subregion = calculate_pair_hmm_RH_per_region(
            haplotype_assembly=focus_haplotype_assembly,
            reads=reads,
            reference_path=round_input_data_path["reference_path"],
            region=region,
            min_mapping_quality_score=min_mapping_quality_score,
            pair_hmm_gap_continuation_penalty=gcp, # parameters
            pcr_indel_model=pcr_indel_model,
            phred_scaled_global_read_mismapping_rate=gmr, # parameters
            base_quality_score_threshold=base_quality_score_threshold,
            region_chunk_size=haplotype_chunk_size,
            num_workers=haplotype_workers,
            java_options=haplotype_java_options,
        )

        # ── allele QUAL on focus regions (PairHMM-aligned EventMaps) ──
        events_quality = []
        src_idxs = list(
            focus_haplotype_assembly._extra.get("source_region_indices", focus_regions)
        )
        # src_idxs = sorted(src_idxs)
        total_events = 0
        total_haplotypes = 0
        with pysam.FastaFile(str(round_input_data_path["reference_path"])) as fasta:
            for local_i, src_i in enumerate(src_idxs):
                pm = pair_hmm_RH_per_subregion.regions[local_i]
                if not pm.log10_lik:
                    continue
                # Events must share PairHMM column order.
                if pm.haplotypes:
                    hap_events = _events_from_trimmed_haplotypes(pm.haplotypes, fasta)
                    n_hap = len(pm.haplotypes)
                else:
                    hap_events = haplotype_events_per_region[src_i]
                    n_hap = pm.n_haplotypes or (
                        len(pm.log10_lik[0]) if pm.log10_lik else 0
                    )
                total_haplotypes += n_hap
                total_events += len(hap_events)
                events_quality.extend(
                    calculate_quality_of_events(
                        region=active_regions[src_i],
                        n_haplotypes=n_hap,
                        hap_events=hap_events,
                        log10_lik=pm.log10_lik,
                        contamination=cff,
                        max_alternate_alleles=max_aa,
                        snp_heterozygosity=heter,
                        indel_heterozygosity=indel_heter,
                        read_starts=list(pm.read_starts),
                        read_ends=list(pm.read_ends),
                    )
                )
        
        # print(f"Total haplotypes: {total_haplotypes}")
        # print(f"Total events: {total_events}")
        # print(f"Focus event qualities: {len(events_quality)}")
        # print(f"Time: {time.time() - start_time:.2f}s")

        # Join from removed_events → QUAL (not the other way). QUAL alleles may
        # be merged/padded relative to EventMap alleles.
        def _allele_key(ev) -> tuple:
            return (
                str(ev.contig),
                int(ev.start),
                str(ev.ref).upper(),
                str(ev.alt).upper(),
            )

        qual_by_key: dict = {}
        # qual_by_locus: dict = {}
        for obj in events_quality:
            key = _allele_key(obj["event"])
            q = float(obj["quality"])
            prev = qual_by_key.get(key)
            if prev is None or q > prev:
                qual_by_key[key] = q
            # qual_by_locus.setdefault((key[0], key[1]), []).append(
            #     (key[2], key[3], q, key)
            # )

        truth_events_cnt = 0
        no_truth_events_cnt = 0
        quality_of_removed_events = []
        quality_of_unremoved_events = []
        # removed_without_quality = []
        for ev in removed_events:
            rk = _allele_key(ev)
            q = qual_by_key.get(rk)
            if q is not None:
                okay = truth_variant.check_truth_event(ev)
                quality_of_removed_events.append((q, okay))
                if okay:
                    truth_events_cnt += 1
                else:
                    no_truth_events_cnt += 1
        
        # for obj in events_quality:
        #     if obj["event"] not in removed_events:
        #         rk = _allele_key(obj["event"])
        #         q = qual_by_key.get(rk)
        #         if q is not None:
        #             okay = truth_variant.check_truth_event(obj["event"])
        #             quality_of_unremoved_events.append((q, okay))
        #             if okay:
        #                 truth_events_cnt += 1
        #             else:
        #                 no_truth_events_cnt += 1

        quality_of_removed_events.sort(key=lambda x: x[0])
        # quality_of_unremoved_events.sort(key=lambda x: x[0])

        # print(f"events: {len(events_quality)}, Truth events: {truth_events_cnt}, no truth events: {no_truth_events_cnt}")

        return (
            # events_quality,
            quality_of_removed_events,
            # quality_of_unremoved_events,
        )

    def _removed_quality_stats(
        qevs: list,
        high_qual_threshold: float = 100.0,
    ) -> dict:
        """Cycle objective: favor high-Q non-truth removals, penalize truth removals."""
        n = len(qevs)
        if n == 0:
            return {
                "n": 0,
                "top": 0,
                "top_truth": 0,
                "top_nontruth": 0,
                "truth": 0,
                "top_ratio": 0.0,
                "top_truth_ratio": 0.0,
                "top_nontruth_ratio": 0.0,
                "truth_ratio": 0.0,
                "q50": 0.0,
                "q90": 0.0,
                "score": float("-inf"),
            }
        qs = np.array([float(q) for q, _ok in qevs], dtype=float)
        oks = np.array([bool(ok) for _q, ok in qevs], dtype=bool)
        top_mask = qs >= float(high_qual_threshold)

        top = int(np.sum(top_mask))
        top_truth = int(np.sum(top_mask & oks))
        truth = int(np.sum(oks))
        top_nontruth = top - top_truth

        top_ratio = top / n
        top_truth_ratio = top_truth / n
        top_nontruth_ratio = top_nontruth / n
        truth_ratio = truth / n

        # Same direction as control_parameters objective.
        score = (
            5.0 * top_nontruth_ratio
            - 8.0 * top_truth_ratio
            - 1.0 * truth_ratio
            + 0.5 * top_ratio
        )
        return {
            "n": n,
            "top": top,
            "top_truth": top_truth,
            "top_nontruth": top_nontruth,
            "truth": truth,
            "top_ratio": top_ratio,
            "top_truth_ratio": top_truth_ratio,
            "top_nontruth_ratio": top_nontruth_ratio,
            "truth_ratio": truth_ratio,
            "q50": float(np.percentile(qs, 50)),
            "q90": float(np.percentile(qs, 90)),
            "score": float(score),
        }

    limit_cycle_cnt = 20
    patience = 4
    min_score_delta = 0.002
    high_qual_threshold = 100.0

    cycle_cnt = 0
    no_improve_cnt = 0
    best_score = float("-inf")
    best_stats = None
    best_params = (
        pair_hmm_gap_continuation_penalty,
        phred_scaled_global_read_mismapping_rate,
        indel_heterozygosity,
        contamination_fraction_to_filter,
        max_alternate_alleles,
        heterozygosity,
    )

    while True:
        cycle_cnt += 1
        if cycle_cnt > limit_cycle_cnt:
            print("Stop tuning: reached cycle limit.")
            break
        (
            # events_quality,
            quality_of_removed_events,
            # quality_of_unremoved_events,
        ) = third_step(
            pair_hmm_gap_continuation_penalty,
            phred_scaled_global_read_mismapping_rate,
            indel_heterozygosity,
            contamination_fraction_to_filter,
            max_alternate_alleles,
            heterozygosity,
        )

        stats = _removed_quality_stats(
            quality_of_removed_events, high_qual_threshold=high_qual_threshold
        )
        score = float(stats["score"])
        improved = score > (best_score + min_score_delta)
        if improved:
            best_score = score
            best_stats = stats
            no_improve_cnt = 0
            best_params = (
                pair_hmm_gap_continuation_penalty,
                phred_scaled_global_read_mismapping_rate,
                indel_heterozygosity,
                contamination_fraction_to_filter,
                max_alternate_alleles,
                heterozygosity,
            )
        else:
            no_improve_cnt += 1

        print(
            f"--- cycle: {cycle_cnt} "
            f"events={stats['n']} top@{int(high_qual_threshold)}={stats['top']} "
            f"top_nontruth={stats['top_nontruth']} top_truth={stats['top_truth']} "
            f"q50={stats['q50']:.2f} q90={stats['q90']:.2f} "
            f"score={score:.4f} best={best_score:.4f} "
            f"improved={improved} stale={no_improve_cnt}/{patience} ---"
        )
        print(f"\tgcp: {pair_hmm_gap_continuation_penalty}")
        print(f"\tgmr: {phred_scaled_global_read_mismapping_rate}")
        print(f"\tindel_heterozygosity: {indel_heterozygosity}")
        print(f"\tcff: {contamination_fraction_to_filter}")
        print(f"\tmax_aa: {max_alternate_alleles}")
        print(f"\theter: {heterozygosity}")

        if stats["n"] == 0:
            print("Stop tuning: no removed-event QUAL left to optimize.")
            break
        if no_improve_cnt >= patience:
            print("Stop tuning: score plateaued.")
            break

        (
            pair_hmm_gap_continuation_penalty,
            phred_scaled_global_read_mismapping_rate,
            indel_heterozygosity,
            contamination_fraction_to_filter,
            max_alternate_alleles,
            heterozygosity
        ) = control_parameters(
            gcp=pair_hmm_gap_continuation_penalty,
            gmr=phred_scaled_global_read_mismapping_rate,
            indel_heter=indel_heterozygosity,
            cff=contamination_fraction_to_filter,
            aa=max_alternate_alleles,
            het=heterozygosity,
            quality_of_removed_events=quality_of_removed_events,
            high_qual_threshold=high_qual_threshold,
        )

    (
        pair_hmm_gap_continuation_penalty,
        phred_scaled_global_read_mismapping_rate,
        indel_heterozygosity,
        contamination_fraction_to_filter,
        max_alternate_alleles,
        heterozygosity,
    ) = best_params

    if best_stats is not None:
        print(
            f"Best tuning score={best_score:.4f} "
            f"(events={best_stats['n']}, top={best_stats['top']}, "
            f"top_nontruth={best_stats['top_nontruth']}, "
            f"top_truth={best_stats['top_truth']}, "
            f"q50={best_stats['q50']:.2f}, q90={best_stats['q90']:.2f})"
        )

    print(f"pair_hmm_gap_continuation_penalty: {pair_hmm_gap_continuation_penalty}")
    print(f"phred_scaled_global_read_mismapping_rate: {phred_scaled_global_read_mismapping_rate}")
    print(f"indel_heterozygosity: {indel_heterozygosity}")
    print(f"contamination_fraction_to_filter: {contamination_fraction_to_filter}")
    print(f"max_alternate_alleles: {max_alternate_alleles}")
    print(f"heterozygosity: {heterozygosity}")
    
    # # ── calculate PairHMM scores of read_ids * haplotypes per region ──
    # start_time = time.time()
    # pair_hmm_RH_per_region = calculate_pair_hmm_RH_per_region(
    #     haplotype_assembly=haplotype_assembly,
    #     reads=reads,
    #     reference_path=round_input_data_path["reference_path"],
    #     region=region,
    #     min_mapping_quality_score=min_mapping_quality_score,
    #     pair_hmm_gap_continuation_penalty=pair_hmm_gap_continuation_penalty, # parameters
    #     pcr_indel_model=pcr_indel_model,
    #     phred_scaled_global_read_mismapping_rate=phred_scaled_global_read_mismapping_rate, # parameters
    #     base_quality_score_threshold=base_quality_score_threshold,
    #     region_chunk_size=haplotype_chunk_size,
    #     num_workers=haplotype_workers,
    #     java_options=haplotype_java_options,
    # )

    # # for idx, region in enumerate(active_regions_01):
    # #     phmm = pair_hmm_RH_per_region.regions[idx]
    # #     variant_calling_sites_in_region(
    # #         region=region,
    # #         n_haplotypes=len(phmm.log10_lik),
    # #         hap_events=haplotype_events_per_region_01[idx],
    # #         log10_lik=phmm.log10_lik,
    # #         contamination=contamination_fraction_to_filter,
    # #         max_alternate_alleles=max_alternate_alleles,
    # #         sample_ploidy=sample_ploidy,
    # #         read_starts=list(phmm.read_starts),
    # #         read_ends=list(phmm.read_ends),
    # #     )

    # print(
    #     f"PairHMM: regions={pair_hmm_RH_per_region.n_regions} "
    #     f"nonempty={pair_hmm_RH_per_region.n_nonempty} "
    #     f"lik_rows={pair_hmm_RH_per_region.n_likelihood_rows} "
    #     f"| time={time.time() - start_time:.2f}s"
    # )

    # # ── get genotype likelihoods ──
    # gt_per_region = genotype_from_haplotypes_per_region(
    #     haplotypes=haplotype_assembly,
    #     lik_call=pair_hmm_RH_per_region,
    #     sample_ploidy=sample_ploidy,
    #     max_alternate_alleles=max_alternate_alleles,
    # )

    # print(f"Genotype likelihoods: regions={gt_per_region.n_regions} "
    #     f"nonempty={gt_per_region.n_nonempty} "
    #     f"lik_rows={gt_per_region.n_likelihood_rows} "
    #     f"| time={time.time() - start_time:.2f}s"
    # )

    # site_per_region = get_site_qual_phred_per_region(
    #     lik_call=pair_hmm_RH_per_region,
    #     snp_heterozygosity=heterozygosity,
    #     indel_heterozygosity=indel_heterozygosity,
    #     alleles=haplotype_assembly
    # )

    # print(f"Site quality phred: regions={site_per_region.n_regions} "
    #     f"nonempty={site_per_region.n_nonempty} "
    #     f"lik_rows={site_per_region.n_likelihood_rows} "
    #     f"| time={time.time() - start_time:.2f}s"
    # )

    # call = emit_call_record(
    #     site_per_region,
    #     gt_per_region,
    #     standard_min_confidence_threshold_for_calling=stand_call_conf,
    #     emit_ref_confidence=None,
    #     chrom=region["chr"],
    #     pos=active_regions,
    #     contamination_fraction_to_filter=contamination_fraction_to_filter,
    #     min_mapping_quality_score=min_mapping_quality_score,
    # )

    # print(f"Call: regions={call.n_regions} "
    #     f"nonempty={call.n_nonempty} "
    #     f"lik_rows={call.n_likelihood_rows} "
    #     f"| time={time.time() - start_time:.2f}s"
    # )

    # # =========== generate vcf file ===========
    # # Publish HC calls from emit_call_record (no re-genotyping).
    # start_time = time.time()
    # output_vcf = f"/home/trong/PC/solver/gatk_hc_python/out/output.vcf.gz"
    # output_vcf = generate_vcf_file(
    #     call=call,
    #     output_vcf=output_vcf,
    # )
    # print(f"Generated VCF {output_vcf} in {time.time() - start_time:.2f} seconds")

    # _compare_truthVCF_vs_outputVCF(
    #     round_input_data_path["truth_vcf"],
    #     round_input_data_path["truth_vcf_index"],
    #     output_vcf,
    # )

    # adv2_scoring_machine(output_vcf, round_input_data_path["truth_vcf"], round_input_data_path["truth_vcf_index"])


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
        break
