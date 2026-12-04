from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pysam

# Same layout as src/tests/*.py: tests/ on path first, then test_connect
# inserts src/ so `gatk_hc` imports resolve when run from the repo root.
_TESTS_DIR = Path(__file__).resolve().parent / "src" / "tests"
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_connect import (  # noqa: E402
    filter_reads_by_mapq_and_mrpas,
    load_detached_reads,
    calculate_active_probability,
    clip_reads_by_soft_clipped_bases,
    start_clip_bam,
    load_clipped_reads,
    cut_assembly_regions,
    contig_length_from_fasta,
    _check_haplotypes_per_region,
    subset_haplotype_assembly,
    _events_from_trimmed_haplotypes,
    from_AssembledHaplotype_to_TrimmedHaplotype,
    calculate_pair_hmm_RH_per_region,
    adv2_scoring_machine,
)
from test_method import (  # noqa: E402
    get_count_of_events,
    get_region_cnt,
    get_candidated_positions,
    get_quality_of_act_prob,
    rebuild_candidated_positions,
    events_filtering_in_region,
)
from gatk_hc.haplotypes import HaplotypeAssemblyResult  # noqa: E402
from gatk_hc.genotyping import (  # noqa: E402
    StagedGenotyper,
    collect_site_likelihoods,
    write_call_records_vcf,
)
from gatk_hc.tempfiles import (  # noqa: E402
    cleanup_by_prefixes,
    cleanup_registered,
    mkdtemp,
)
from truth import (  # noqa: E402
    TruthVariant,
    intersect_haplotype_events_per_region as _intersect_haplotype_events_per_region,
)
import adaptive_stages  # noqa: E402
import downstream_params  # noqa: E402
import joint_params  # noqa: E402


# Ephemeral temps created inside the gcp/gmr/bqs/scc search. Keep
# gatk_hc_filt_* (filtered BAM) and gatk_hc_haps_* (assembly TSVs).
_LOOP_TEMP_PREFIXES = (
    "gatk_hc_pairhmm_",
    "gatk_hc_emit_",
    "gatk_hc_adv2_",
)

# All run-created scratch (temps, JVM tmp, search/downstream logs) lives here.
_BIN_DIR = Path(__file__).resolve().parent / "bin"
_SEARCH_LOG_PATH = _BIN_DIR / "param_search.log"
_DOWNSTREAM_LOG_DIR = _BIN_DIR / "downstream_params"


def _clear_bin_contents() -> None:
    """Delete every file/dir under ``bin/``, leaving the directory itself."""
    if not _BIN_DIR.is_dir():
        return
    for child in _BIN_DIR.iterdir():
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except OSError:
            pass


def _prepare_bin() -> Path:
    """
    Ensure ``bin/`` exists, start empty, and point Python/JVM temps at it.
    """
    _BIN_DIR.mkdir(parents=True, exist_ok=True)
    _clear_bin_contents()
    bin_path = str(_BIN_DIR)
    os.environ["TMPDIR"] = bin_path
    os.environ["TEMP"] = bin_path
    os.environ["TMP"] = bin_path
    return _BIN_DIR


def _java_tmpdir_flag() -> str:
    return f"-Djava.io.tmpdir={_BIN_DIR}"


def remove_all_created_files() -> None:
    """Remove everything this run wrote under ``bin/``."""
    cleanup_registered(ignore_errors=True)
    _clear_bin_contents()


def _derive_downstream_params(
    bam_path, reference_path, region: dict, snp_heterozygosity: float, max_alternate_alleles: int
):
    """
    Worker-process entry: the six downstream parameters from the filtered BAM.

    The leak guard is installed for the whole worker, so opening a truth or
    mutation file in here raises instead of influencing the result.
    """
    import leak_guard

    leak_guard.install()
    started = time.time()
    choice = downstream_params.choose_downstream_params(
        bam_path,
        reference_path,
        region,
        snp_heterozygosity=snp_heterozygosity,
        max_alternate_alleles=max_alternate_alleles,
    )
    return choice, time.time() - started


def _derive_assembly_params(**kwargs):
    """Worker-process entry: padding / min_pruning under the same leak guard."""
    import leak_guard
    from assembly_tuning import choose_assembly_params

    leak_guard.install()
    return choose_assembly_params(**kwargs)


def _merge_haplotype_assemblies(
    active_regions,
    parts: list,
) -> HaplotypeAssemblyResult:
    """
    Merge batched per-stack assemblies into one genomic-order result.

    ``parts`` is a list of ``(global_indices, HaplotypeAssemblyResult)`` where
    each result's region_index 0..k-1 maps to ``global_indices``.
    """
    from gatk_hc.haplotypes import _filter_remap_tsv

    n = len(active_regions)
    haps = [[] for _ in range(n)]
    read_ids = [[] for _ in range(n)]
    work_dir = mkdtemp(prefix="gatk_hc_haps_merge_", dir=_BIN_DIR)
    merged_haps = work_dir / "haplotypes_all.tsv"
    merged_events = work_dir / "events_all.tsv"
    hap_header = (
        "region_index\tgraph_index\tstatus\tkmer_size\t"
        "haplotype_bases\tcigar\tscore\tis_ref\n"
    )
    evt_header = (
        "region_index\thap_index\tis_ref\tref_loc_contig\tref_loc_start\t"
        "ref_loc_end\talign_start_hapwrt_ref\tevent_start\tevent_ref\tevent_alt\n"
    )
    with merged_haps.open("w", encoding="utf-8") as fh:
        fh.write(hap_header)
    with merged_events.open("w", encoding="utf-8") as fh:
        fh.write(evt_header)

    for global_indices, asm in parts:
        for local_i, global_i in enumerate(global_indices):
            haps[global_i] = list(asm.haplotypes_per_region[local_i])
            read_ids[global_i] = list(asm.read_ids_per_region[local_i])
        old_to_new = {local_i: int(global_i) for local_i, global_i in enumerate(global_indices)}
        if asm.haplotypes_tsv is not None and Path(asm.haplotypes_tsv).is_file():
            tmp = work_dir / f"haps_part_{id(asm)}.tsv"
            _filter_remap_tsv(Path(asm.haplotypes_tsv), tmp, old_to_new, header=hap_header)
            with merged_haps.open("a", encoding="utf-8") as out, tmp.open("r", encoding="utf-8") as inp:
                next(inp, None)  # skip header
                for line in inp:
                    out.write(line)
        if asm.events_tsv is not None and Path(asm.events_tsv).is_file():
            tmp = work_dir / f"evts_part_{id(asm)}.tsv"
            _filter_remap_tsv(Path(asm.events_tsv), tmp, old_to_new, header=evt_header)
            with merged_events.open("a", encoding="utf-8") as out, tmp.open("r", encoding="utf-8") as inp:
                next(inp, None)
                for line in inp:
                    out.write(line)

    return HaplotypeAssemblyResult(
        haplotypes_per_region=haps,
        read_ids_per_region=read_ids,
        haplotypes_tsv=merged_haps,
        events_tsv=merged_events,
        work_dir=work_dir,
        active_regions=list(active_regions),
    )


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


# Stop callbacks for work a round left running beside the main thread (the GATK
# clip process, the thread loading its reads). Run before temp cleanup so
# nothing is still writing into a directory that is being removed.
_BACKGROUND_JOBS: list = []


def _stop_background_jobs() -> None:
    while _BACKGROUND_JOBS:
        stop = _BACKGROUND_JOBS.pop()
        try:
            stop()
        except Exception as exc:  # noqa: BLE001 - cleanup must not mask the real error
            print(f"background cleanup failed: {exc}", flush=True)


def main(round_input_data_path: dict):
    try:
        return _run_pipeline(round_input_data_path)
    finally:
        _stop_background_jobs()
        # Only removes dirs registered by this process (gatk_hc_* owned paths),
        # including PairHMM / haplotype / emit / ADV2 scoring temps.
        removed = cleanup_registered()
        print(f"cleaned {removed} temporary path(s)", flush=True)

def _run_pipeline(round_input_data_path: dict):

    # ======== configurational Parameters ========
    min_mapping_quality_score=60   # MAPQ
    max_reads_per_alignment_start=3 # MRPAS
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

    jvm_workers = max(1, (os.cpu_count() or 1) * 2 // 3)
    activity_workers=jvm_workers
    activity_java_options=(
        "-Xmx768m -XX:+UseSerialGC -XX:ActiveProcessorCount=1 "
        + _java_tmpdir_flag()
    )
    # Smallest chunk worth a JVM start; regions are split evenly over the workers.
    haplotype_chunk_size=500
    haplotype_workers=jvm_workers
    haplotype_java_options=(
        "-Xmx768m -XX:+UseSerialGC -XX:ActiveProcessorCount=1 "
        + _java_tmpdir_flag()
    )
    pcr_indel_model="AGGRESSIVE"
    max_alternate_alleles=10
    sample_ploidy=2

    # --- The six downstream parameters ---
    # With tune_downstream on, all six are replaced per round by
    # downstream_params.choose_downstream_params: each is measured on this
    # round's filtered BAM (no truth or mutation file, no PairHMM run), and
    # gcp / gmr / stand_call_conf are kept inside downstream_params.EXPECTED
    # (gcp below 5, gmr above 30, stand_call_conf above 40). It runs in a
    # worker process beside the candidate search, so it adds no wall time.
    # With tune_downstream off, the values below are used as they stand.
    pair_hmm_gap_continuation_penalty=2            # 1-10
    phred_scaled_global_read_mismapping_rate=60    # 10-60
    base_quality_score_threshold=20                # 10-50 (validator limit)
    indel_heterozygosity=0.001                     # 1e-5 - 1e-3
    contamination_fraction_to_filter=0.0           # 0.0-0.5
    stand_call_conf=20.0                           # 0-100
    tune_downstream=True
    #==========================================

    start_time = time.time()
    region = round_input_data_path["region"]

    # ── Stage 1: initial selection (MAPQ / MRPAS / soft / provisional MBQ) ──
    early = joint_params.choose_early_stack(
        round_input_data_path["bam_path"],
        round_input_data_path["reference_path"],
        region,
    )
    round_features = early.features
    recipe = early.recipe
    min_mapping_quality_score = int(recipe.min_mapping_quality_score)
    dont_use_soft_clipped_bases = bool(recipe.dont_use_soft_clipped_bases)
    max_reads_per_alignment_start = int(recipe.max_reads_per_alignment_start)
    min_base_quality_score = int(recipe.min_base_quality_score)
    # Round-default assembly knobs (overridden per region after active cuts).
    min_pruning = 2
    min_dangling_branch_length = 20
    recover_all_dangling_branches = False
    # Soft-rich / indel-heavy rounds start at maxhap 64; SNP-crowded at 32.
    if (
        round_features.quality_entropy < joint_params.BINNED_ENTROPY
        and round_features.soft_clip_rate >= joint_params.SOFT_RICH_RATE
    ):
        max_num_haplotypes_in_population = 64
    elif (
        round_features.quality_entropy >= joint_params.BINNED_ENTROPY
        and round_features.snp_density >= 2.0e-3
        and round_features.indel_density < 4.5e-4
    ):
        max_num_haplotypes_in_population = 32
    else:
        # Match legacy joint recipes: full_default / binned_drop → 50 even when
        # indel density is moderately high (1434 stayed at 50 offline).
        max_num_haplotypes_in_population = 50
    print(early.note)

    interval = f"{region['chr']}:{region['start']}-{region['end']}"
    # Keep filtered BAM; defer materializing reads until after activity (frees ~1.5g RAM).
    filtered_bam = mkdtemp(prefix="gatk_hc_filt_", dir=_BIN_DIR) / "filtered.bam"
    filter_reads_by_mapq_and_mrpas(
        round_input_data_path["bam_path"],
        round_input_data_path["bam_bai_path"],
        min_mapping_quality_score,
        max_reads_per_alignment_start,
        intervals=[interval],
        output_bam=filtered_bam,
        materialize_reads=False,
    )

    downstream_job = None
    if tune_downstream:
        downstream_pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        _BACKGROUND_JOBS.append(lambda: downstream_pool.shutdown(wait=False, cancel_futures=True))
        downstream_job = downstream_pool.submit(
            _derive_downstream_params,
            str(filtered_bam),
            str(round_input_data_path["reference_path"]),
            dict(region),
            heterozygosity,
            max_alternate_alleles,
        )

    clipped_bam = filtered_bam.with_name("clipped.bam")
    clip_job = None
    if dont_use_soft_clipped_bases:
        clip_job = start_clip_bam(filtered_bam, clipped_bam)
        _BACKGROUND_JOBS.append(clip_job.cancel)

    # ── Load filtered reads ──
    reads = load_detached_reads(filtered_bam)
    print(f"reads: {len(reads)}")

    # ── min_base_quality_score + call-mode activity/candidate knobs ──
    # Downstream worker measured these on the filtered BAM (no truth).
    activity_quality_target = 0.9800
    activity_min_regions = 10000
    candidate_heterozygosity = 2e-07
    call_mode = "balanced"
    pileup_site_density = 0.0
    indel_site_density = 0.0
    if downstream_job is not None:
        choice, _ = downstream_job.result()
        min_base_quality_score = int(choice.params["mbq"])
        activity_quality_target = float(choice.activity_quality_target)
        activity_min_regions = int(choice.activity_min_regions)
        candidate_heterozygosity = float(choice.candidate_heterozygosity)
        call_mode = str(choice.call_mode)
        pileup_site_density = float(choice.pileup_site_density)
        indel_site_density = float(getattr(choice, "indel_site_density", 0.0) or 0.0)
        # Stage 1b: jointly revise assembly knobs now that call_mode is known.
        asm_rev = adaptive_stages.revise_assembly_from_call_mode(
            call_mode=call_mode,
            max_num_haplotypes_in_population=max_num_haplotypes_in_population,
            min_pruning=min_pruning,
            min_dangling_branch_length=min_dangling_branch_length,
            recover_all_dangling_branches=recover_all_dangling_branches,
            indel_site_density=indel_site_density,
            soft_clips_kept=not bool(dont_use_soft_clipped_bases),
        )
        max_num_haplotypes_in_population = asm_rev.max_num_haplotypes_in_population
        min_pruning = asm_rev.min_pruning
        min_dangling_branch_length = asm_rev.min_dangling_branch_length
        recover_all_dangling_branches = asm_rev.recover_all_dangling_branches
        # May override Stage-0 soft-clip policy (recall keeps clips for indel8).
        dont_use_soft_clipped_bases = not bool(asm_rev.keep_soft_clipped_bases)
        if dont_use_soft_clipped_bases is False and clip_job is not None:
            # Drop the in-flight clip; assembly will use the unclipped BAM/reads.
            try:
                clip_job.cancel()
            except Exception:
                pass
            clip_job = None

    # =========== search candidated positions for assembly regions===========
    candidated_positions = get_candidated_positions(
        reads=reads,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        min_base_quality_score=min_base_quality_score,
        heterozygosity=candidate_heterozygosity,
    )
    region_length = max(1, int(region["end"]) - int(region["start"]) + 1)

    # ── Stage 2: heterozygosity from candidates (revises activity prior) ──
    het_choice = adaptive_stages.choose_heterozygosity_from_candidates(
        n_candidates=len(candidated_positions),
        region_length=region_length,
        call_mode=call_mode,
        provisional=float(heterozygosity),
    )
    heterozygosity = float(het_choice.heterozygosity)

    # ── Stage 3 prep: revise activity knobs from candidate density ──
    activity_rev = adaptive_stages.revise_activity_from_candidates(
        n_candidates=len(candidated_positions),
        region_length=region_length,
        provisional_quality_target=activity_quality_target,
        provisional_min_regions=activity_min_regions,
        call_mode=call_mode,
        pileup_site_density=pileup_site_density,
    )
    activity_quality_target = activity_rev.activity_quality_target
    activity_min_regions = activity_rev.activity_min_regions

    # Optional BAM/reference padding prior (run beside activity JVMs). Geometry
    # Stage 4 still owns max/min size + padding after the threshold is known;
    # this prior only soft-revises padding when crowding features are strong.
    assembly_job = None
    if downstream_job is not None:
        assembly_job = downstream_pool.submit(
            _derive_assembly_params,
            bam_path=str(filtered_bam),
            reference_path=str(round_input_data_path["reference_path"]),
            region=dict(region),
            candidate_positions=[int(p) for p in candidated_positions],
            mutations_path=None,
            min_base_quality_score=min_base_quality_score,
            max_assembly_region_size=None,
            max_num_haplotypes_in_population=max_num_haplotypes_in_population,
            min_dangling_branch_length=min_dangling_branch_length,
            tune_dangling=False,
        )

    # ── Swap the unclipped reads for the clipped ones during the activity JVMs ──
    # Nothing below reads the unclipped list again. Dropping it first keeps one
    # read list in memory instead of two; the clipped one then loads on a side
    # thread while this thread only waits on the activity JVMs.
    clipped_reads_job = None
    if clip_job is not None:
        reads = None
        background = ThreadPoolExecutor(max_workers=1)
        _BACKGROUND_JOBS.append(lambda: background.shutdown(wait=True, cancel_futures=True))
        clipped_reads_job = background.submit(load_clipped_reads, clip_job)

    active_probability = calculate_active_probability(
        min_base_quality_score=min_base_quality_score,
        reference_path=round_input_data_path["reference_path"],
        region=region,
        heterozygosity=heterozygosity,
        num_workers=activity_workers,
        java_options=activity_java_options,
        bam_path=filtered_bam,
        min_mapping_quality=min_mapping_quality_score,
        max_reads_per_alignment_start=max_reads_per_alignment_start,
    )

    def first_step():

        # =========== active probability threshold ===========
        # Quality target and region floor come from the call-mode policy
        # (recall loosens them; precision tightens them).
        cycle_cnt = 20
        act_prob_start = 0.015
        act_prob_end = 0.04

        std_prob_quality = activity_quality_target
        min_regions = activity_min_regions

        active_probs = sorted(active_probability["probs"].items(), key=lambda x: x[0])
        while cycle_cnt > 0:
            cycle_cnt -= 1
            act_prob = (act_prob_start + act_prob_end) / 2
            region_cnt = get_region_cnt(active_probs, act_prob)
            quality_of_act_prob = get_quality_of_act_prob(active_probs, candidated_positions, act_prob)
            if region_cnt < min_regions or quality_of_act_prob < std_prob_quality:
                act_prob_end = act_prob
            else:
                act_prob_start = act_prob
        
        
        return act_prob_start, active_probs

    active_probability_threshold, active_probs = first_step()
    active_probability.clear()
   
    candidated_positions = rebuild_candidated_positions(candidated_positions, active_probability_threshold, active_probs)

    if clipped_reads_job is not None:
        reads = clipped_reads_job.result()
    else:
        reads = clip_reads_by_soft_clipped_bases(
            reads=reads,
            dont_use_soft_clipped_bases=dont_use_soft_clipped_bases,
        )

    # Sparse map for cut_assembly_regions; sorted items list stays for threshold helpers.
    probs_map = dict(active_probs)

    # ── Stage 4: assembly-region geometry from activity-span features ──
    geometry = joint_params.choose_assembly_region_geometry(
        active_probs,
        active_probability_threshold,
        candidate_positions=candidated_positions,
        call_mode=call_mode,
        region_length=region_length,
    )
    max_assembly_region_size = int(geometry["max_assembly_region_size"])
    min_assembly_region_size = int(geometry["min_assembly_region_size"])
    assembly_region_padding = int(geometry["assembly_region_padding"])

    # Padding: BAM/reference prior is the validated ~80–90 band on these rounds.
    # Geometry owns max/min region size; padding uses the prior when present.
    if assembly_job is not None:
        assembly_choice = assembly_job.result()
        prior_pad = int(assembly_choice.assembly_region_padding)
        assembly_region_padding = int(max(30, min(500, prior_pad)))
        print(
            f"stage4 padding: bam prior → {assembly_region_padding} "
            f"(geometry had {int(geometry['assembly_region_padding'])}); "
            + "; ".join(assembly_choice.notes)
        )

    # ── Downstream + PCR parameters of this round (provisional for stages 6–7) ──
    if downstream_job is not None:
        choice, _ = downstream_job.result()
        pair_hmm_gap_continuation_penalty = choice.params["gcp"]
        phred_scaled_global_read_mismapping_rate = choice.params["gmr"]
        base_quality_score_threshold = choice.params["bqs"]
        indel_heterozygosity = choice.params["indel_het"]
        contamination_fraction_to_filter = choice.params["cff"]
        stand_call_conf = choice.params["scc"]
        pcr_indel_model = choice.pcr_indel_model
        log_path = _DOWNSTREAM_LOG_DIR / f"{Path(round_input_data_path['bam_path']).parent.name}.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(asdict(choice), indent=1) + "\n")

    # ── Stage 5: cut regions → per-region assembly knobs → batched assemble ──
    contig_len = contig_length_from_fasta(
        round_input_data_path["reference_path"], region["chr"]
    )

    def second_step(padding: int):
        active_regions = cut_assembly_regions(
            region=region,
            probs=probs_map,
            threshold=active_probability_threshold,
            min_region_size=min_assembly_region_size,
            max_region_size=max_assembly_region_size,
            padding=padding,
            contig_length=contig_len,
        )

        # Round call_mode floors/ceils from Stage 1b feed the per-region chooser.
        # Balanced inherits the round default as a floor so soft/indel-heavy
        # maxhap=64 rounds do not split into a maxhap-50 majority batch.
        maxhap_floor = 32
        maxhap_ceil = 64
        if call_mode == "recall":
            maxhap_floor = max(64, int(max_num_haplotypes_in_population))
        elif call_mode == "precision":
            maxhap_ceil = min(40, int(max_num_haplotypes_in_population))
        else:
            maxhap_floor = max(32, min(64, int(max_num_haplotypes_in_population)))
            maxhap_ceil = max(maxhap_floor, maxhap_ceil)

        per_region = joint_params.choose_per_region_assembly_params(
            active_regions,
            probs_map=probs_map,
            candidate_positions=candidated_positions,
            round_features=round_features,
            call_mode=call_mode,
            provisional_bqs=int(base_quality_score_threshold),
            round_maxhap_floor=maxhap_floor,
            round_maxhap_ceil=maxhap_ceil,
        )

        # Dominant stack becomes the reported round-level assembly knobs.
        dom = per_region.dominant
        nonlocal_update = {
            "min_pruning": dom.min_pruning,
            "min_dangling_branch_length": dom.min_dangling_branch_length,
            "recover_all_dangling_branches": dom.recover_all_dangling_branches,
            "max_num_haplotypes_in_population": dom.max_num_haplotypes_in_population,
        }

        bam_for_asm = (
            clipped_bam
            if (dont_use_soft_clipped_bases and clipped_bam.is_file())
            else None
        )

        # Group regions by identical assembly stack (≤3 stacks in practice).
        # Coalesce tiny minority stacks into the dominant one so we do not pay
        # for a second GATK dump that often fails on <1% leftover regions.
        from collections import defaultdict, Counter

        groups = defaultdict(list)
        for idx, rp in enumerate(per_region.params):
            groups[joint_params.assembly_param_key(rp)].append(idx)
        if len(groups) > 1:
            dom_key = max(groups.keys(), key=lambda k: len(groups[k]))
            n_reg = len(active_regions)
            for key in list(groups.keys()):
                if key == dom_key:
                    continue
                if len(groups[key]) < max(20, int(0.02 * n_reg)):
                    groups[dom_key].extend(groups.pop(key))

        parts = []
        for key, idxs in groups.items():
            # Keep genomic order inside each batch for PairHMM cursor safety.
            idxs_sorted = sorted(
                idxs,
                key=lambda i: (
                    str(active_regions[i].chrom),
                    int(active_regions[i].padded_start),
                    int(active_regions[i].padded_end),
                    i,
                ),
            )
            sub = [active_regions[i] for i in idxs_sorted]
            prune, dangle, recover, maxhap = key
            asm = _check_haplotypes_per_region(
                reads=reads,
                active_regions=sub,
                full_region=region,
                reference_path=round_input_data_path["reference_path"],
                min_base_quality_score=min_base_quality_score,
                pruning=prune,
                recover_all_dangling_branches=recover,
                min_dangling_branch_length=dangle,
                max_num_haplotypes_in_population=maxhap,
                region_chunk_size=haplotype_chunk_size,
                num_workers=haplotype_workers,
                java_options=haplotype_java_options,
                bam_path=bam_for_asm,
            )
            parts.append((idxs_sorted, asm))

        if len(parts) == 1 and len(parts[0][0]) == len(active_regions):
            # Fast path: single stack covering every region in genomic order.
            haplotype_assembly = parts[0][1]
            # Ensure active_regions alignment (already genomic).
            if list(parts[0][0]) != list(range(len(active_regions))):
                haplotype_assembly = _merge_haplotype_assemblies(active_regions, parts)
        else:
            haplotype_assembly = _merge_haplotype_assemblies(active_regions, parts)

        return active_regions, haplotype_assembly, nonlocal_update, per_region

    active_regions, haplotype_assembly, asm_update, per_region_choice = second_step(
        padding=assembly_region_padding
    )
    min_pruning = int(asm_update["min_pruning"])
    min_dangling_branch_length = int(asm_update["min_dangling_branch_length"])
    recover_all_dangling_branches = bool(asm_update["recover_all_dangling_branches"])
    max_num_haplotypes_in_population = int(asm_update["max_num_haplotypes_in_population"])

    # Stage 5→6: revise gcp/gmr/bqs once from assembly emptiness (before PairHMM).
    phmm_rev = adaptive_stages.revise_pairhmm_from_assembly(
        haplotype_assembly=haplotype_assembly,
        gcp=int(pair_hmm_gap_continuation_penalty),
        gmr=int(phred_scaled_global_read_mismapping_rate),
        bqs=int(base_quality_score_threshold),
        call_mode=call_mode,
    )
    pair_hmm_gap_continuation_penalty = phmm_rev.pair_hmm_gap_continuation_penalty
    phred_scaled_global_read_mismapping_rate = (
        phmm_rev.phred_scaled_global_read_mismapping_rate
    )
    base_quality_score_threshold = phmm_rev.base_quality_score_threshold
    # Prefer the majority per-region BQS hint when it differs mildly.
    if per_region_choice.params:
        from collections import Counter

        bqs_hint = Counter(
            p.base_quality_score_threshold for p in per_region_choice.params
        ).most_common(1)[0][0]
        if abs(int(bqs_hint) - int(base_quality_score_threshold)) <= 4:
            base_quality_score_threshold = int(bqs_hint)

    print(f"time: {time.time() - start_time:.2f}s")

    params_dict = {
        "min_base_quality_score": min_base_quality_score,
        "base_quality_score_threshold": base_quality_score_threshold,
        "indel_heterozygosity": indel_heterozygosity,
        "heterozygosity": heterozygosity,
        "active_probability_threshold": active_probability_threshold,
        "dont_use_soft_clipped_bases": dont_use_soft_clipped_bases,
        "min_pruning": min_pruning,
        "min_dangling_branch_length": min_dangling_branch_length,
        "recover_all_dangling_branches": recover_all_dangling_branches,
        "pair_hmm_gap_continuation_penalty": pair_hmm_gap_continuation_penalty,
        "phred_scaled_global_read_mismapping_rate": phred_scaled_global_read_mismapping_rate,
        "standard_min_confidence_threshold_for_calling": stand_call_conf,
        "contamination_fraction_to_filter": contamination_fraction_to_filter,
        "max_num_haplotypes_in_population": max_num_haplotypes_in_population,
        "max_alternate_alleles": max_alternate_alleles,
        "pcr_indel_model": pcr_indel_model,
        "min_mapping_quality_score": min_mapping_quality_score,
        "max_reads_per_alignment_start": max_reads_per_alignment_start,
        "max_assembly_region_size": max_assembly_region_size,
        "min_assembly_region_size": min_assembly_region_size,
        "assembly_region_padding": assembly_region_padding,
    }

    return params_dict


def solver_per_round(round_id: str, region: dict):
    data_path = Path(f"/home/trong/PC/SN_107_test/round_logs/round_data/{round_id}")
    _prepare_bin()

    try:
        bam_path = data_path / "input.bam"
        bambai_path = data_path / "input.bam.bai"

        reference_path = f"/home/trong/PC/SN_107_test/datasets/reference/{region['chr']}/{region['chr']}.fa"
        reference_fa_path = f"/home/trong/PC/SN_107_test/datasets/reference/{region['chr']}/{region['chr']}.fa.fai"

        round_input_data_path = {
            "bam_path": bam_path,
            "bam_bai_path": bambai_path,
            "reference_path": reference_path,
            "reference_fa_path": reference_fa_path,
            "region": region,
        }

        return main(round_input_data_path)
    except Exception:
        return None
    finally:
        remove_all_created_files()

if __name__ == "__main__":
    round_id = "round_180cf0d68bb83a79_86.80"
    region = {
        "chr": "chr12",
        "start": 79387001,
        "end": 89424000,
    }
    params_dict = solver_per_round(round_id, region)
    print(params_dict)
