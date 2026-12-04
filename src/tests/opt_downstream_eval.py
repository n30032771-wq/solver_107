"""
Offline scoring of the combinations ``opt_downstream.py search`` tried.

    python opt_downstream_eval.py score  ROUND_ID [ROUND_ID ...]
    python opt_downstream_eval.py report ROUND_ID [ROUND_ID ...]

This is the only script of the search that opens a truth or mutation file. It
runs after the search has written ``trials.jsonl``, the VCFs and
``chosen.json``, reads them and writes ``scores.jsonl`` next to them. Nothing
it writes is read back by ``opt_downstream.py`` or ``downstream_tuning.py``.

``score`` runs hap.py + ADV2 (the validator's scorer) on every trial VCF.
``report`` prints each round's trials against its standard score.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "logs" / "opt_downstream"
ROUND_DATA = Path("/home/trong/PC/SN_107_test/round_logs/round_data")
WORKERS = 5


def standard_score(round_id: str) -> float:
    """The round's standard ADV2 score, encoded as the round id suffix."""
    return float(round_id.rsplit("_", 1)[1])


def _score_one(round_id: str, trial: int) -> dict:
    import test_connect  # noqa: F401  (puts the package on sys.path)
    from gatk_hc.scoring import adv2_scoring_machine
    from utils.scoring import difficulty_class_counts, parse_happy_vcf

    vcf = CACHE / round_id / "vcf" / f"{trial:04d}.vcf.gz"
    truth = ROUND_DATA / round_id / "truth.vcf.gz"
    work = Path(tempfile.mkdtemp(prefix=f"opt_eval_{trial:04d}_"))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            evidence = adv2_scoring_machine(
                str(vcf), str(truth), str(truth) + ".tbi", scoring_version="v2", work_dir=work
            )
            happy_vcf = evidence["artifacts"]["happy_vcf"]
            if not happy_vcf or not Path(happy_vcf).is_file():
                happy_vcf = next(
                    str(p) for p in sorted(work.glob("*.vcf.gz")) if p.name != vcf.name
                )
            classes = difficulty_class_counts(parse_happy_vcf(happy_vcf, truth_vcf_path=str(truth)))
        metrics = evidence["metrics"]
        return {
            "trial": trial,
            "adv2": float(evidence["ADV"]["advanced_score"]),
            "fp_total": metrics.get("region_fp_total"),
            "fp_per_target": metrics.get("fp_per_target"),
            "classes": classes,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _load(path: Path) -> list:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score(round_id: str) -> None:
    out = CACHE / round_id / "scores.jsonl"
    trials = [t["trial"] for t in _load(CACHE / round_id / "trials.jsonl")]
    done = {s["trial"] for s in _load(out)}
    todo = [t for t in trials if t not in done]
    print(f"{round_id}: {len(todo)} of {len(trials)} trials to score", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool, out.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(_score_one, round_id, t): t for t in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"   scored {n}/{len(todo)}", flush=True)


def _rank_correlation(xs, ys) -> float:
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2.0
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def report(round_id: str, *, full: bool = True) -> dict:
    std = standard_score(round_id)
    trials = _load(CACHE / round_id / "trials.jsonl")
    scores = {s["trial"]: s for s in _load(CACHE / round_id / "scores.jsonl")}
    chosen = json.loads((CACHE / round_id / "chosen.json").read_text())
    rows = [dict(t, **scores[t["trial"]]) for t in trials if t["trial"] in scores]
    start = next(
        r for r in rows
        if r["stage"] != "model-fit"
        and (r["params"]["gcp"], r["params"]["gmr"], r["params"]["bqs"]) == (2, 60, 20)
        and (r["params"]["indel_het"], r["params"]["cff"], r["params"]["scc"]) == (0.001, 0.0, 20.0)
    )
    pick = next(r for r in rows if r["trial"] == chosen["trial"])
    best = max(rows, key=lambda r: r["adv2"])

    print(f"\n## {round_id}   standard={std:.2f}   trials={len(rows)}")
    if full:
        print("trial  gcp gmr bqs indel_het    cff   scc  calls  expected   ADV2   margin   TP     FP    FN   stage")
        for r in rows:
            p = r["params"]
            tp = sum(c["tp"] for c in r["classes"].values())
            fn = sum(c["fn"] for c in r["classes"].values())
            mark = " <- chosen" if r["trial"] == chosen["trial"] else ""
            print(
                f"{r['trial']:5d}  {p['gcp']:3d} {p['gmr']:3d} {p['bqs']:3d} {p['indel_het']:9.3g} "
                f"{p['cff']:6.3f} {p['scc']:5.0f} {r['n_calls']:6d}  {r['objective']:8.4f} "
                f"{r['adv2']:7.3f} {r['adv2'] - std:+7.3f} {tp:6d} {int(r['fp_total']):5d} {fn:5d}   "
                f"{r['stage']}{mark}"
            )
    rho = _rank_correlation([r["objective"] for r in rows], [r["adv2"] for r in rows])
    summary = {
        "round_id": round_id,
        "standard": std,
        "n_trials": len(rows),
        "start": start,
        "chosen": pick,
        "oracle": best,
        "n_above_standard": sum(r["adv2"] > std for r in rows),
        "rank_correlation": rho,
    }
    for label, r in (("miner start", start), ("chosen (truth-free)", pick), ("best of the trials (hindsight)", best)):
        p = r["params"]
        print(
            f"{label:32s} trial {r['trial']:4d}  gcp={p['gcp']} gmr={p['gmr']} bqs={p['bqs']} "
            f"indel_het={p['indel_het']:g} cff={p['cff']:g} scc={p['scc']:g}  "
            f"ADV2={r['adv2']:.3f}  margin={r['adv2'] - std:+.3f}"
        )
    print(
        f"trials above standard: {summary['n_above_standard']}/{len(rows)}   "
        f"rank correlation expected-vs-ADV2: {rho:.3f}"
    )
    return summary


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "score":
        for rid in args:
            score(rid)
    elif cmd == "report":
        for rid in args:
            report(rid)
    else:
        raise SystemExit(__doc__)
