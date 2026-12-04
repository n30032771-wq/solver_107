"""
Offline harness for the downstream-parameter search (never run by the miner).

    python opt_downstream.py prep   ROUND_ID [ROUND_ID ...]
    python opt_downstream.py verify ROUND_ID
    python opt_downstream.py search ROUND_ID [ROUND_ID ...]

``prep`` caches the front of ``new_test._run_pipeline`` (through assembly) under
``logs/opt_downstream/ROUND_ID``. ``search`` runs ``downstream_tuning.search``
on it: every combination tried is appended to ``trials.jsonl`` and its VCF is
kept under ``vcf/``; the selected one goes to ``chosen.json``. ``verify`` checks
that the staged genotyper the search uses emits the miner's VCF byte for byte.

This script runs under ``leak_guard``: it cannot open a truth or mutation file.
``opt_downstream_eval.py`` is the only script that scores what this one writes.
"""

from __future__ import annotations

import leak_guard

leak_guard.install()

import json
import pickle
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import test_connect  # noqa: F401  (puts the package on sys.path)
import assembly_tuning as at
import downstream_tuning as dt
import indel_grid as ig
from gatk_hc import genotyping as gt
from gatk_hc.bam_io import load_detached_reads
from gatk_hc.tempfiles import cleanup_by_prefixes, cleanup_registered

CACHE = Path(__file__).resolve().parent / "logs" / "opt_downstream"

# The settings new_test._run_pipeline holds fixed while the six parameters move.
SNP_HETEROZYGOSITY = 0.01
MAX_ALTERNATE_ALLELES = 2
PCR_INDEL_MODEL = "AGGRESSIVE"
REGION_CHUNK = 500


@dataclass
class RoundContext:
    round_id: str
    dir: Path
    state: dict
    assembly: object
    reads: list

    @property
    def reference(self) -> str:
        return self.state["reference_path"]

    @property
    def region(self) -> dict:
        return self.state["region"]


def standard_score(round_id: str) -> float:
    """The round's standard ADV2 score, encoded as the round id suffix."""
    return float(round_id.rsplit("_", 1)[1])


# ── prep ─────────────────────────────────────────────────────────────────────

def prep(round_id: str) -> None:
    out = CACHE / round_id
    if (out / "assembly.pkl").is_file():
        print(f"{round_id}: assembly cached", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    ig.prep(round_id)
    state = ig._state(round_id)
    front = ig.CACHE / round_id
    region, ref, sizes = state["region"], state["reference_path"], state["sizes"]

    choice = at.choose_assembly_params(
        bam_path=front / "filtered.bam",
        reference_path=ref,
        region=region,
        candidate_positions=state["candidates_rebuilt"],
        mutations_path=None,
        min_base_quality_score=state["mbq"],
        max_assembly_region_size=sizes["max_region_size"],
        max_num_haplotypes_in_population=ig.MAX_HAPLOTYPES,
        min_dangling_branch_length=ig.MIN_DANGLING,
        tune_dangling=False,
    )
    t0 = time.time()
    regions = test_connect.cut_assembly_regions(
        region=region,
        probs=dict(state["active_probs"]),
        threshold=state["threshold"],
        min_region_size=sizes["min_region_size"],
        max_region_size=sizes["max_region_size"],
        padding=choice.assembly_region_padding,
        contig_length=state["contig_len"],
    )
    reads = load_detached_reads(front / "clipped.bam")
    assembly = test_connect._check_haplotypes_per_region(
        reads=reads,
        active_regions=regions,
        full_region=region,
        reference_path=ref,
        min_base_quality_score=state["mbq"],
        pruning=choice.min_pruning,
        recover_all_dangling_branches=ig.RECOVER_ALL_DANGLING,
        min_dangling_branch_length=choice.min_dangling_branch_length,
        max_num_haplotypes_in_population=ig.MAX_HAPLOTYPES,
        region_chunk_size=REGION_CHUNK,
        num_workers=ig.WORKERS,
        java_options=ig.JOPTS,
        bam_path=front / "clipped.bam",
    )
    for attr, name in (("haplotypes_tsv", "haplotypes.tsv"), ("events_tsv", "events.tsv")):
        shutil.copy2(getattr(assembly, attr), out / name)
        setattr(assembly, attr, out / name)
    assembly.work_dir = out
    with open(out / "assembly.pkl", "wb") as fh:
        pickle.dump(assembly, fh, protocol=pickle.HIGHEST_PROTOCOL)
    (out / "assembly.json").write_text(
        json.dumps(
            {
                "assembly_region_padding": choice.assembly_region_padding,
                "min_pruning": choice.min_pruning,
                "min_dangling_branch_length": choice.min_dangling_branch_length,
                "active_regions": len(regions),
                "haplotypes": assembly.n_haplotypes,
                "seconds": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n"
    )
    cleanup_registered()
    print(
        f"{round_id}: regions={len(regions)} haps={assembly.n_haplotypes} "
        f"pad={choice.assembly_region_padding} prune={choice.min_pruning} "
        f"in {time.time() - t0:.0f}s",
        flush=True,
    )


def load_round(round_id: str) -> RoundContext:
    out = CACHE / round_id
    with open(out / "assembly.pkl", "rb") as fh:
        assembly = pickle.load(fh)
    return RoundContext(
        round_id=round_id,
        dir=out,
        state=ig._state(round_id),
        assembly=assembly,
        reads=load_detached_reads(ig.CACHE / round_id / "clipped.bam"),
    )


# ── PairHMM stage (gcp, gmr, bqs) ────────────────────────────────────────────

def _pair_hmm(ctx: RoundContext, gcp: int, gmr: int, bqs: int):
    return test_connect.calculate_pair_hmm_RH_per_region(
        haplotype_assembly=ctx.assembly,
        reads=ctx.reads,
        reference_path=ctx.reference,
        region=ctx.region,
        min_mapping_quality_score=ig.MAPQ,
        pair_hmm_gap_continuation_penalty=int(gcp),
        pcr_indel_model=PCR_INDEL_MODEL,
        phred_scaled_global_read_mismapping_rate=int(gmr),
        base_quality_score_threshold=int(bqs),
        region_chunk_size=REGION_CHUNK,
        num_workers=ig.WORKERS,
        java_options=ig.JOPTS,
    )


def site_likelihoods(ctx: RoundContext, gcp: int, gmr: int, bqs: int) -> List[gt.SiteLikelihoods]:
    """Site likelihoods of one PairHMM setting, cached on disk."""
    path = ctx.dir / f"sites_g{int(gcp)}_m{int(gmr)}_b{int(bqs)}.pkl"
    if path.is_file():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t0 = time.time()
    pair = _pair_hmm(ctx, gcp, gmr, bqs)
    sites = gt.collect_site_likelihoods(
        pair,
        ctx.assembly.active_regions,
        max_alternate_alleles=MAX_ALTERNATE_ALLELES,
        reference_path=ctx.reference,
    )
    del pair
    cleanup_by_prefixes(("gatk_hc_pairhmm_",))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(sites, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    print(
        f"   pairhmm gcp={gcp} gmr={gmr} bqs={bqs}: {len(sites)} sites in {time.time() - t0:.0f}s",
        flush=True,
    )
    return sites


# ── verify ───────────────────────────────────────────────────────────────────

def verify(round_id: str) -> None:
    """The staged genotyper must write exactly the VCF the miner's emit path writes."""
    import gzip

    ctx = load_round(round_id)
    pair = _pair_hmm(ctx, 2, 60, 20)
    regions = ctx.assembly.active_regions
    sites = gt.collect_site_likelihoods(
        pair, regions, max_alternate_alleles=MAX_ALTERNATE_ALLELES, reference_path=ctx.reference
    )
    staged = gt.StagedGenotyper(
        sites, snp_heterozygosity=SNP_HETEROZYGOSITY, max_alternate_alleles=MAX_ALTERNATE_ALLELES
    )
    work = ctx.dir / "verify"
    work.mkdir(exist_ok=True)
    # Deliberately out of order, so cached stages are reused and invalidated both ways.
    combos = [(0.001, 0.0, 20.0), (0.000125, 0.05, 42.0), (0.001, 0.0, 60.0), (0.00001, 0.2, 10.0), (0.001, 0.05, 30.0)]
    for n, (ih, cff, scc) in enumerate(combos):
        site = test_connect.get_site_qual_phred_per_region(
            lik_call=pair, snp_heterozygosity=SNP_HETEROZYGOSITY, indel_heterozygosity=ih,
            alleles=ctx.assembly,
        )
        geno = test_connect.genotype_from_haplotypes_per_region(
            haplotypes=ctx.assembly, lik_call=pair, sample_ploidy=2,
            max_alternate_alleles=MAX_ALTERNATE_ALLELES,
        )
        t0 = time.time()
        test_connect.emit_call_record(
            site, geno, standard_min_confidence_threshold_for_calling=scc,
            emit_ref_confidence=None, chrom=ctx.region["chr"], pos=regions,
            output_vcf=work / f"miner_{n}.vcf.gz", contamination_fraction_to_filter=cff,
            min_mapping_quality_score=ig.MAPQ,
        )
        t1 = time.time()
        records = [r for _, r in staged.calls(
            indel_heterozygosity=ih, contamination_fraction_to_filter=cff, stand_call_conf=scc
        )]
        gt.write_call_records_vcf(records, work / f"staged_{n}.vcf.gz", ctx.reference)
        t2 = time.time()
        with gzip.open(work / f"miner_{n}.vcf.gz", "rt") as a, gzip.open(work / f"staged_{n}.vcf.gz", "rt") as b:
            la, lb = a.read(), b.read()
        print(
            f"indel_het={ih} cff={cff} scc={scc}: records={len(records)} "
            f"identical={la == lb} miner={t1 - t0:.1f}s staged={t2 - t1:.1f}s",
            flush=True,
        )
        if la != lb:
            raise SystemExit("staged genotyper differs from the miner's emit path")
    shutil.rmtree(work)
    cleanup_registered()


# ── search ───────────────────────────────────────────────────────────────────

def search(round_id: str) -> None:
    ctx = load_round(round_id)
    vcf_dir = ctx.dir / "vcf"
    vcf_dir.mkdir(exist_ok=True)
    log_path = ctx.dir / "trials.jsonl"
    log_path.unlink(missing_ok=True)
    for old in vcf_dir.glob("*.vcf.gz*"):
        old.unlink()
    t0 = time.time()

    features = dt.collect_bam_features(
        ig.CACHE / round_id / "filtered.bam", ctx.reference, ctx.region
    )
    print(f"{round_id}: {features.describe()}", flush=True)

    seconds: dict = {}

    def on_trial(trial: dict, records) -> None:
        seconds[trial["trial"]] = round(time.time() - t0, 1)
        trial.update(round_id=round_id, seconds=seconds[trial["trial"]])
        gt.write_call_records_vcf(records, vcf_dir / f"{trial['trial']:04d}.vcf.gz", ctx.reference)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trial) + "\n")

    result = dt.search(
        site_likelihoods=lambda gcp, gmr, bqs: site_likelihoods(ctx, gcp, gmr, bqs),
        features=features,
        reference_path=ctx.reference,
        snp_heterozygosity=SNP_HETEROZYGOSITY,
        max_alternate_alleles=MAX_ALTERNATE_ALLELES,
        on_trial=on_trial,
        log=lambda msg: print(f"   {msg}", flush=True),
    )
    # Same trials, with every objective restated on the search's final scale.
    with log_path.open("w", encoding="utf-8") as fh:
        for trial in result.trials:
            fh.write(json.dumps(dict(trial, round_id=round_id, seconds=seconds[trial["trial"]])) + "\n")
    chosen = dict(result.best)
    chosen.update(
        round_id=round_id,
        n_trials=result.n_trials,
        seconds=round(time.time() - t0, 1),
        bam_features=features.as_dict(),
        notes=result.notes,
    )
    (ctx.dir / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(
        f"{round_id}: chose trial {chosen['trial']} {chosen['params']} "
        f"objective={chosen['objective']:.4f} after {result.n_trials} trials "
        f"in {time.time() - t0:.0f}s",
        flush=True,
    )
    cleanup_registered()


# ── coverage ─────────────────────────────────────────────────────────────────

def coverage(round_id: str) -> None:
    """
    Append a fixed factorial of indel_het x stand_call_conf to the trial log.

    The search only ever varies indel_het at the stand_call_conf it currently
    holds, so the interaction of the two is not covered by its trials. This
    design is fixed in advance (every grid value of both, at the miner's
    PairHMM setting, GATK's default one and the one the search chose); it is
    logged and scored like any other trial but never changes ``chosen.json``.
    """
    ctx = load_round(round_id)
    log_path = ctx.dir / "trials.jsonl"
    existing = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    chosen = json.loads((ctx.dir / "chosen.json").read_text())["params"]
    seen = {json.dumps(t["params"], sort_keys=True) for t in existing}
    vcf_dir = ctx.dir / "vcf"
    t0 = time.time()

    features = dt.collect_bam_features(
        ig.CACHE / round_id / "filtered.bam", ctx.reference, ctx.region
    )
    runner = dt._Search(
        site_likelihoods=lambda gcp, gmr, bqs: site_likelihoods(ctx, gcp, gmr, bqs),
        features=features,
        reference_path=ctx.reference,
        snp_heterozygosity=SNP_HETEROZYGOSITY,
        max_alternate_alleles=MAX_ALTERNATE_ALLELES,
        num_targets=dt.DEFAULT_NUM_TARGETS,
        on_trial=None,
        log=lambda msg: None,
        max_pairhmm_runs=0,
        budget_seconds=None,
    )
    runner.fit()
    runner.trials = list(existing)  # continue the numbering; drop the repeated model-fit trial

    def on_trial(trial: dict, records) -> None:
        trial.update(round_id=round_id, seconds=round(time.time() - t0, 1))
        gt.write_call_records_vcf(records, vcf_dir / f"{trial['trial']:04d}.vcf.gz", ctx.reference)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trial) + "\n")

    runner.on_trial = on_trial
    start, judge = dt.START, dt.JUDGE
    designs = [
        ((start["gcp"], start["gmr"], start["bqs"]), 0.0),
        ((judge["gcp"], judge["gmr"], judge["bqs"]), 0.0),
        ((chosen["gcp"], chosen["gmr"], chosen["bqs"]), chosen["cff"]),
    ]
    added = 0
    for outer, cff in dict.fromkeys(designs):
        runner._open_outer(outer)
        for indel_het in dt.INDEL_HET_GRID:
            for scc in dt.SCC_GRID:
                params = {
                    "gcp": outer[0], "gmr": outer[1], "bqs": outer[2],
                    "indel_het": float(indel_het), "cff": float(cff), "scc": float(scc),
                }
                if json.dumps(params, sort_keys=True) in seen:
                    continue
                runner._trial({"indel_het": indel_het, "cff": cff, "scc": scc}, "coverage")
                added += 1
    runner.support.close()
    cleanup_registered()
    print(f"{round_id}: {added} coverage trials added in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        for rid in args:
            prep(rid)
    elif cmd == "verify":
        verify(args[0])
    elif cmd == "search":
        for rid in args:
            search(rid)
    elif cmd == "coverage":
        for rid in args:
            coverage(rid)
    else:
        raise SystemExit(__doc__)
