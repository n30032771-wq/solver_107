"""
Offline end-to-end check of one assembly setting (never run by the miner).

    python adv2_check.py ROUND_ID PAD:PRUNE:DANGLE [PAD:PRUNE:DANGLE ...]

Needs ``python indel_grid.py prep ROUND_ID`` first. For each setting it runs
the rest of ``new_test._run_pipeline`` on the cached round (assembly, PairHMM,
genotyping, hap.py / ADV2) with the miner's other parameters untouched, and
prints the ADV2 score at each ``stand_call_conf`` in ``SCC``.

``PAD`` may be ``base`` (what ``get_region_and_padding`` gives); ``auto`` or
``auto-pad`` as the whole setting takes ``assembly_tuning``'s choice, the
second one with the dangling length left at the miner's value.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import test_connect  # noqa: F401  (puts the package on sys.path)
import assembly_tuning as at
import indel_grid as ig
import new_test as nt
from gatk_hc.tempfiles import cleanup_registered, mkdtemp

SCC = (30, 40)


def _setting(spec: str, state: dict, round_dir: Path, round_id: str):
    if spec in ("auto", "auto-pad"):
        choice = at.choose_assembly_params(
            bam_path=round_dir / "filtered.bam",
            reference_path=state["reference_path"],
            region=state["region"],
            candidate_positions=state["candidates"],
            mutations_path=nt.get_round_input_data_path(round_id)["bam_path"].with_name(
                "mutations.vcf.gz"
            ),
            min_base_quality_score=state["mbq"],
            max_assembly_region_size=state["sizes"]["max_region_size"],
            max_num_haplotypes_in_population=ig.MAX_HAPLOTYPES,
            min_dangling_branch_length=ig.MIN_DANGLING,
            tune_dangling=spec == "auto",
        )
        return choice.assembly_region_padding, choice.min_pruning, choice.min_dangling_branch_length
    pad_s, prune_s, dangle_s = spec.split(":")
    padding = state["sizes"]["padding"] if pad_s == "base" else int(pad_s)
    return padding, int(prune_s), int(dangle_s)


def run(round_id: str, specs) -> None:
    state = ig._state(round_id)
    round_dir = ig.CACHE / round_id
    paths = nt.get_round_input_data_path(round_id)
    region, ref, sizes = state["region"], state["reference_path"], state["sizes"]
    reads = nt.load_detached_reads(round_dir / "clipped.bam")
    probs_map = dict(state["active_probs"])

    for spec in specs:
        padding, pruning, dangling = _setting(spec, state, round_dir, round_id)
        t0 = time.time()
        regions = nt.cut_assembly_regions(
            region=region, probs=probs_map, threshold=state["threshold"],
            min_region_size=sizes["min_region_size"], max_region_size=sizes["max_region_size"],
            padding=padding, contig_length=state["contig_len"],
        )
        assembly = nt._check_haplotypes_per_region(
            reads=reads, active_regions=regions, full_region=region, reference_path=ref,
            min_base_quality_score=state["mbq"], pruning=pruning,
            recover_all_dangling_branches=ig.RECOVER_ALL_DANGLING,
            min_dangling_branch_length=dangling,
            max_num_haplotypes_in_population=ig.MAX_HAPLOTYPES,
            region_chunk_size=500, num_workers=ig.WORKERS, java_options=ig.JOPTS,
            bam_path=round_dir / "clipped.bam",
        )
        t_asm = time.time() - t0
        t1 = time.time()
        pair = nt.calculate_pair_hmm_RH_per_region(
            haplotype_assembly=assembly, reads=reads, reference_path=ref, region=region,
            min_mapping_quality_score=ig.MAPQ, pair_hmm_gap_continuation_penalty=2,
            pcr_indel_model="AGGRESSIVE", phred_scaled_global_read_mismapping_rate=60,
            base_quality_score_threshold=10, region_chunk_size=500,
            num_workers=ig.WORKERS, java_options=ig.JOPTS,
        )
        t_hmm = time.time() - t1
        for scc in SCC:
            gt = nt.genotype_from_haplotypes_per_region(
                haplotypes=assembly, lik_call=pair, sample_ploidy=2, max_alternate_alleles=2,
            )
            site = nt.get_site_qual_phred_per_region(
                lik_call=pair, snp_heterozygosity=0.01, indel_heterozygosity=0.001,
                alleles=assembly,
            )
            call = nt.emit_call_record(
                site, gt, standard_min_confidence_threshold_for_calling=scc,
                emit_ref_confidence=None, chrom=region["chr"], pos=regions,
                contamination_fraction_to_filter=0.0, min_mapping_quality_score=ig.MAPQ,
            )
            print(f"@@ {round_id} pad={padding} prune={pruning} dangle={dangling} scc={scc}", flush=True)
            evidence = nt.adv2_scoring_machine(
                str(call.vcf_path), paths["truth_vcf"], paths["truth_vcf_index"],
                work_dir=mkdtemp(prefix="gatk_hc_adv2_"),
            )
            print(
                f"@@ RESULT {round_id} pad={padding} prune={pruning} dangle={dangling} "
                f"scc={scc} adv2={float(evidence['ADV']['advanced_score']):.4f} "
                f"assembly={t_asm:.0f}s pairhmm={t_hmm:.0f}s haps={assembly.n_haplotypes}",
                flush=True,
            )
            nt.remove_no_needed_temp_files()
        del pair, assembly
        cleanup_registered()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
