#!/usr/bin/env python3
"""
ADV2 parameter sweep on a revealed SN107 round, using the validator's own code path:

    templates/gatk.py (broadinstitute/gatk:4.5.0.0 docker, whitelist-validated flags)
      -> utils.scoring.HappyScorer (hap.py 0.3.15 + vcfeval, full challenge region)
      -> parse_happy_vcf -> difficulty_class_counts -> AdvancedScorer.compute_score_v2

usage:
  sweep.py --round <round_dir> --plan first_pass [--parallel 4] [--cpus 3] [--only name1,name2]
  sweep.py --round <round_dir> --grid "pcr_indel_model=NONE,AGGRESSIVE;standard_min_confidence_threshold_for_calling=30,42,60"
  sweep.py --round <round_dir> --report

Results are cached per (round, job name) in runs/<round>/<name>/result.json, so re-running resumes.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SN107 = Path(os.environ.get("SN107_ROOT", "/home/trong/PC/SN_107_test"))
sys.path.insert(0, str(SN107))

from templates.gatk import variant_call  # noqa: E402
from templates.tool_params import GATK_QUALITY_PARAMS, validate_and_build_flags  # noqa: E402
from utils.scoring import (  # noqa: E402
    DIFFICULTY_WEIGHTS,
    AdvancedScorer,
    HappyScorer,
    difficulty_class_counts,
    parse_happy_vcf,
)

HERE = Path(__file__).resolve().parent
HAPPY_IMAGE = "genonet/hap-py:0.3.15"
_score_lock = threading.Lock()
OUT = sys.stdout  # real stdout; validator code prints while a worker has sys.stdout redirected

# Baseline = the miner's current command (gatk_hc_python/command.txt == configs/best_864330.conf).
BASELINE = {
    "min_base_quality_score": 30,
    "base_quality_score_threshold": 27,
    "indel_heterozygosity": 0.0002,
    "heterozygosity": 0.01,
    "active_probability_threshold": 0.0204,
    "dont_use_soft_clipped_bases": True,
    "min_pruning": 2,
    "min_dangling_branch_length": 20,
    "recover_all_dangling_branches": False,
    "pair_hmm_gap_continuation_penalty": 1,
    "phred_scaled_global_read_mismapping_rate": 45,
    "contamination_fraction_to_filter": 0.05,
    "standard_min_confidence_threshold_for_calling": 42.0,
    "max_num_haplotypes_in_population": 300,
    "max_alternate_alleles": 10,
    "adaptive_pruning_initial_error_rate": 0.001,
    "pruning_lod_threshold": 2.302585,
    "emit_ref_confidence": "NONE",
    "sample_ploidy": 2,
    "pcr_indel_model": "AGGRESSIVE",
    "max_reads_per_alignment_start": 3,
    "min_mapping_quality_score": 60,
    "min_assembly_region_size": 50,
    "max_assembly_region_size": 600,
    "assembly_region_padding": 275,
}

SHORT = {
    "min_base_quality_score": "mbq", "base_quality_score_threshold": "bqst", "indel_heterozygosity": "ihet",
    "heterozygosity": "het", "active_probability_threshold": "apt", "dont_use_soft_clipped_bases": "nosc",
    "min_pruning": "prune", "min_dangling_branch_length": "dangle", "recover_all_dangling_branches": "recall_dangle",
    "pair_hmm_gap_continuation_penalty": "gcp", "phred_scaled_global_read_mismapping_rate": "gmr",
    "contamination_fraction_to_filter": "contam", "standard_min_confidence_threshold_for_calling": "scc",
    "max_num_haplotypes_in_population": "maxhap", "max_alternate_alleles": "maxalt",
    "adaptive_pruning_initial_error_rate": "aper", "pruning_lod_threshold": "plod", "emit_ref_confidence": "erc",
    "sample_ploidy": "ploidy", "pcr_indel_model": "pcr", "max_reads_per_alignment_start": "mrpas",
    "min_mapping_quality_score": "mapq", "min_assembly_region_size": "minreg", "max_assembly_region_size": "maxreg",
    "assembly_region_padding": "pad",
}

# One-at-a-time first pass, ordered by how much the Step 1 data says each knob should matter.
FIRST_PASS = [
    {},
    {"standard_min_confidence_threshold_for_calling": 100.0},
    {"pcr_indel_model": "NONE"},
    {"pcr_indel_model": "CONSERVATIVE"},
    {"min_base_quality_score": 29},
    {"min_base_quality_score": 10},
    {"min_mapping_quality_score": 40},
    {"pair_hmm_gap_continuation_penalty": 3},
    {"phred_scaled_global_read_mismapping_rate": 30},
    {"base_quality_score_threshold": 18},
    {"max_reads_per_alignment_start": 50},
    {"dont_use_soft_clipped_bases": False},
    {"indel_heterozygosity": 0.001},
    {"heterozygosity": 0.001},
    {"contamination_fraction_to_filter": 0.0},
    {"active_probability_threshold": 0.002},
    {"min_pruning": 3},
    {"min_pruning": 1},
    {"min_dangling_branch_length": 4},
    {"assembly_region_padding": 100},
    {"standard_min_confidence_threshold_for_calling": 30.0},
    {"pcr_indel_model": "HOSTILE"},
    {"min_base_quality_score": 19},
    {"phred_scaled_global_read_mismapping_rate": 60},
    {"pair_hmm_gap_continuation_penalty": 10},
    {"min_mapping_quality_score": 20},
    {"base_quality_score_threshold": 10},
    {"min_base_quality_score": 9},
    {"indel_heterozygosity": 0.00005},
    {"recover_all_dangling_branches": True},
    {"max_assembly_region_size": 300},
    {"max_alternate_alleles": 3},
]


def job_name(overrides: dict) -> str:
    if not overrides:
        return "B0"
    parts = []
    for k in sorted(overrides):
        v = overrides[k]
        if isinstance(v, bool):
            v = "T" if v else "F"
        parts.append(f"{SHORT.get(k, k)}={v:g}" if isinstance(v, float) else f"{SHORT.get(k, k)}={v}")
    return "_".join(parts)


def coerce(key: str, raw: str):
    t = GATK_QUALITY_PARAMS[key]["type"]
    if t == "int":
        return int(raw)
    if t == "float":
        return float(raw)
    if t == "bool":
        return raw.lower() in ("1", "true", "t", "yes")
    return raw


def run_job(round_dir: Path, overrides: dict, cpus: int, mem_gb: float, base: dict) -> dict:
    region = (round_dir / "region.txt").read_text().strip()
    chrom = region.split(":")[0]
    ref = SN107 / "datasets" / "reference" / chrom / f"{chrom}.fa"
    sdf = SN107 / "datasets" / "reference" / chrom / f"{chrom}.sdf"
    # Some SDFs under datasets/reference were built from a truncated 1 MiB FASTA placeholder;
    # a complete rebuild in ./sdf/<chrom>.sdf takes precedence when present.
    if (HERE / "sdf" / f"{chrom}.sdf" / "done").is_file():
        sdf = HERE / "sdf" / f"{chrom}.sdf"
    name = job_name(overrides)
    work = HERE / "runs" / round_dir.name / name
    result_path = work / "result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text())
    work.mkdir(parents=True, exist_ok=True)
    os.chmod(work, 0o777)

    opts = {**base, **overrides}
    check = validate_and_build_flags("gatk", opts)
    if not check["valid"]:
        return {"name": name, "error": "; ".join(check["errors"])}

    out_vcf = work / "output.vcf.gz"
    t0 = time.time()
    if not out_vcf.is_file():
        res = variant_call(round_dir / "input.bam", ref, out_vcf, region,
                           {"threads": cpus, "memory_gb": mem_gb, "timeout": 2400, "gatk_options": opts})
        if not res.get("success"):
            return {"name": name, "error": f"gatk: {res.get('error')}"}
    t_call = time.time() - t0

    t1 = time.time()
    metrics = HappyScorer(docker_image=HAPPY_IMAGE).score_vcf(
        truth_vcf=str(round_dir / "truth.vcf.gz"), query_vcf=str(out_vcf), reference_fasta=str(ref),
        confident_bed=None, region=region, reference_sdf=str(sdf),
        mutations_vcf=str(round_dir / "mutations.vcf.gz"))
    t_score = time.time() - t1
    if metrics is None:
        return {"name": name, "error": "hap.py returned no metrics"}

    with _score_lock:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            recs = parse_happy_vcf(metrics["happy_vcf_path"], truth_vcf_path=None)
            cc = difficulty_class_counts(recs)
            adv2 = AdvancedScorer.compute_score_v2(metrics, cc)
            adv1 = AdvancedScorer.compute_advanced_score(metrics)

    f1 = {}
    acc = 0.0
    for k, w in DIFFICULTY_WEIGHTS.items():
        tp, fn, fp = cc[k]["tp"], cc[k]["fn"], cc[k]["fp"]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1[k] = 2 * p * r / (p + r) if p + r else 0.0
        acc += w * f1[k]
    fpt = float(metrics["fp_per_target"])
    result = {
        "name": name, "overrides": overrides, "adv2": adv2, "adv1": adv1,
        "core": acc, "germline": math.exp(-fpt / 8.0), "fp_per_target": fpt,
        "region_fp_snp": metrics.get("region_fp_snp"), "region_fp_indel": metrics.get("region_fp_indel"),
        "class_counts": cc, "class_f1": f1,
        "target_snp": [metrics.get("tp_snp"), metrics.get("fp_snp"), metrics.get("fn_snp")],
        "target_indel": [metrics.get("tp_indel"), metrics.get("fp_indel"), metrics.get("fn_indel")],
        "titv_query": metrics.get("titv_query_snp"), "hethom_query": metrics.get("hethom_query_snp"),
        "seconds_call": round(t_call, 1), "seconds_score": round(t_score, 1), "flags": check["flags"],
    }
    result_path.write_text(json.dumps(result, indent=1))
    # the big hap.py side products are not needed again
    for junk in work.glob("happy_*.roc.*"):
        with contextlib.suppress(OSError):
            junk.unlink()
    for junk in work.glob("happy_*.metrics.json.gz"):
        with contextlib.suppress(OSError):
            junk.unlink()
    return result


def fmt(r: dict, base: dict | None) -> str:
    if "error" in r:
        return f"{r['name']:40s} ERROR {r['error'][:200]}"
    cc = r["class_counts"]
    d = "" if base is None else f"{r['adv2'] - base['adv2']:+7.3f}"
    tp = sum(c["tp"] for c in cc.values())
    fn = sum(c["fn"] for c in cc.values())
    fp = sum(c["fp"] for c in cc.values())
    f = r["class_f1"]
    return (f"{r['name']:40s} {r['adv2']:8.4f} {d:>7s} | core {70 * r['core']:6.3f} germ {30 * r['germline']:6.3f} "
            f"| TP {tp:5d} FN {fn:4d} FP {fp:4d} (snp {int(r['region_fp_snp']):3d} indel {int(r['region_fp_indel']):3d}) "
            f"| F1 het {f['snp_het']:.4f} i1 {f['indel_1bp']:.4f} i2-3 {f['indel_2_3bp']:.4f} "
            f"i4-7 {f['indel_4_7bp']:.4f} i8+ {f['indel_8bp']:.4f} | {r['seconds_call']:.0f}s")


def report(round_dir: Path, ref_name: str = "B0") -> None:
    root = HERE / "runs" / round_dir.name
    rs = [json.loads(p.read_text()) for p in sorted(root.glob("*/result.json"))]
    base = next((r for r in rs if r["name"] == ref_name), None)
    print(f"round {round_dir.name}  ({len(rs)} runs; delta vs {ref_name})", file=OUT)
    print(f"{'job':40s} {'ADV2':>8s} {'delta':>7s}", file=OUT)
    for r in sorted(rs, key=lambda r: -r["adv2"]):
        print(fmt(r, base), file=OUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True, type=Path)
    ap.add_argument("--plan", choices=["first_pass"])
    ap.add_argument("--grid", help="'key=v1,v2;key2=v1,v2' full factorial on top of the baseline")
    ap.add_argument("--base", help="'key=v;key2=v' overrides applied to the baseline for every job")
    ap.add_argument("--only", help="comma-separated job names to run from the plan")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--cpus", type=int, default=3)
    ap.add_argument("--mem-gb", type=float, default=3.0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--ref", help="job name used as the reference for the delta column (default: the --base job)")
    a = ap.parse_args()
    round_dir = a.round.resolve()
    if a.report:
        report(round_dir, a.ref or "B0")
        return

    base = dict(BASELINE)
    base_over = {}
    if a.base:
        for item in a.base.split(";"):
            k, v = item.split("=")
            base_over[k.strip()] = coerce(k.strip(), v.strip())
    jobs = []
    if a.plan == "first_pass":
        jobs += FIRST_PASS
    if a.grid:
        axes = []
        for item in a.grid.split(";"):
            k, vs = item.split("=")
            axes.append([(k.strip(), coerce(k.strip(), v.strip())) for v in vs.split(",")])
        jobs += [dict(combo) for combo in itertools.product(*axes)]
    jobs = [{**base_over, **j} for j in jobs]  # a job's own value wins over --base
    # a grid point equal to the baseline is the baseline
    jobs = [{k: v for k, v in j.items() if BASELINE.get(k) != v} for j in jobs]
    seen = set()
    uniq = []
    for j in jobs:
        n = job_name(j)
        if n not in seen and (not a.only or n in a.only.split(",")):
            seen.add(n)
            uniq.append(j)

    print(f"{len(uniq)} jobs, {a.parallel} parallel x {a.cpus} cpus, round {round_dir.name}", file=OUT, flush=True)
    ref_path = HERE / "runs" / round_dir.name / (a.ref or job_name(base_over)) / "result.json"
    ref = json.loads(ref_path.read_text()) if ref_path.is_file() else None
    results = {}
    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        futs = {pool.submit(run_job, round_dir, j, a.cpus, a.mem_gb, base): job_name(j) for j in uniq}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                r = {"name": futs[fut], "error": repr(e)}
            results[r["name"]] = r
            print(fmt(r, ref), file=OUT, flush=True)
    print("\n== sorted ==", file=OUT)
    report(round_dir, a.ref or job_name(base_over))


if __name__ == "__main__":
    main()
