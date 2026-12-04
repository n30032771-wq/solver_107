"""
Rank the grid in logs/cand_grid/scores.fine.tsv and write the per-combination table.

Every number here comes from the harness line
``cand_ratio: a/b, truth_ratio: a/c`` recorded by cand_grid_score.py.

Rule: truth_ratio > 0.97 in every round, then highest mean cand_ratio.

    python cand_grid_report.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "logs" / "cand_grid"
TERMINAL_LOG = Path("/home/trong/.cursor/projects/home-trong-PC-solver/terminals/1.txt")
FALLBACK_BELOW = 10000  # new_test.py runs its second call below this many candidates
TRUTH_MIN = 0.97
CAND_TARGET = 0.95


def load(tags):
    data = {}
    for tag in tags:
        with (OUT_DIR / f"scores.{tag}.tsv").open() as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                k = (row["round"], int(row["mbq"]), float(row["het"]))
                data[k] = (int(row["hits"]), int(row["cand"]), int(row["truth"]) if row["truth"] else None)
    return data


def parse_terminal_log():
    pat = re.compile(r"Running round (\S+) =+\n.*?cand_ratio: (\d+)/(\d+)=[\d.]+, truth_ratio: \d+/(\d+)", re.S)
    return {r: (int(h), int(c), int(t)) for r, h, c, t in pat.findall(TERMINAL_LOG.read_text())}


class Grid:
    def __init__(self, data):
        self.rounds = sorted({k[0] for k in data})
        self.mbqs = sorted({k[1] for k in data})
        self.hets = sorted({k[2] for k in data}, reverse=True)
        shape = (len(self.mbqs), len(self.hets), len(self.rounds))
        self.H = np.zeros(shape)
        self.C = np.zeros(shape)
        truth = {}
        for (r, m, h), (hits, cand, t) in data.items():
            idx = (self.mbqs.index(m), self.hets.index(h), self.rounds.index(r))
            self.H[idx], self.C[idx] = hits, cand
            if t:
                truth[r] = t
        self.T = np.array([truth[r] for r in self.rounds], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.CR = np.where(self.C > 0, self.H / self.C, np.nan)
        self.TR = self.H / self.T
        # A round is "binned" when min_base_quality_score=30 leaves no candidate.
        self.binned = self.C[self.mbqs.index(30), self.hets.index(0.01)] == 0

    def at(self, mbq, het):
        return self.mbqs.index(mbq), self.hets.index(het)

    def two_calls(self, first, second):
        """Per-round (hits, cand) under new_test.py's rule: second call if the first is short."""
        a, b = self.at(*first), self.at(*second)
        short = self.C[a] < FALLBACK_BELOW
        return np.where(short, self.H[b], self.H[a]), np.where(short, self.C[b], self.C[a]), short


def summary(g: Grid, hits, cand):
    cr, tr = hits / cand, hits / g.T
    return f"cand_ratio mean {cr.mean():.4f} (min {cr.min():.4f}, max {cr.max():.4f}); truth_ratio mean {tr.mean():.4f} (min {tr.min():.4f})"


def main():
    g = Grid(load(["fine"]))
    nM, nH, nR = g.H.shape
    print(f"grid: {nM} min_base_quality_score x {nH} heterozygosity = {nM * nH} combinations, {nR} rounds")
    print(f"rounds: {int((~g.binned).sum())} full-range, {int(g.binned.sum())} binned")

    # 1. the logged run (30 / 0.01, second call 15 / 0.01) is reproduced from the grid
    logged = parse_terminal_log()
    h, c, _ = g.two_calls((30, 0.01), (15, 0.01))
    same = sum(logged.get(r) == (int(h[i]), int(c[i]), int(g.T[i])) for i, r in enumerate(g.rounds))
    print(f"\nlogged run reproduced exactly on {same} of {len(logged)} rounds")
    print("logged run:  ", summary(g, h, c))

    # 2. table of every combination
    usable = (g.C > 0).all(axis=2)
    mean_cr = np.where(usable, np.nanmean(np.where(g.C > 0, g.CR, 0.0), axis=2), np.nan)
    with (OUT_DIR / "table.tsv").open("w", encoding="utf-8") as fh:
        fh.write(
            "min_base_quality_score\theterozygosity\trounds_with_candidates\tmean_cand_ratio\tmin_cand_ratio\t"
            "mean_truth_ratio\tmin_truth_ratio\tfull_mean_cand_ratio\tfull_mean_truth_ratio\t"
            "binned_mean_cand_ratio\tbinned_mean_truth_ratio\tmeets_truth_0.97_every_round\n"
        )
        for i, m in enumerate(g.mbqs):
            for j, het in enumerate(g.hets):
                has = g.C[i, j] > 0
                f = lambda a, sel: f"{np.nanmean(a[i, j][sel & has]):.4f}" if (sel & has).any() else ""
                every = np.ones(nR, dtype=bool)
                fh.write(
                    f"{m}\t{het:g}\t{int(has.sum())}\t{f(g.CR, every)}\t"
                    f"{np.nanmin(g.CR[i, j][has]) if has.any() else float('nan'):.4f}\t"
                    f"{g.TR[i, j].mean():.4f}\t{g.TR[i, j].min():.4f}\t{f(g.CR, ~g.binned)}\t{f(g.TR, ~g.binned)}\t"
                    f"{f(g.CR, g.binned)}\t{f(g.TR, g.binned)}\t{int(usable[i, j] and g.TR[i, j].min() > TRUTH_MIN)}\n"
                )
    print(f"\nwrote {OUT_DIR / 'table.tsv'} ({nM * nH} rows); per-round rows are in scores.fine.tsv")

    # 3. can both targets be met?
    min_tr, mean_tr = g.TR.min(axis=2), g.TR.mean(axis=2)
    both = usable & (mean_cr > CAND_TARGET) & (min_tr > TRUTH_MIN)
    both_mean = usable & (mean_cr > CAND_TARGET) & (mean_tr > TRUTH_MIN)
    print(f"\ncombinations with mean cand_ratio > {CAND_TARGET} and truth_ratio > {TRUTH_MIN}: {int(both.sum())} "
          f"(on mean truth_ratio: {int(both_mean.sum())})")
    high = usable & (mean_cr > CAND_TARGET)
    print(f"combinations with mean cand_ratio > {CAND_TARGET}: {int(high.sum())}; "
          f"their best mean truth_ratio is {np.where(high, mean_tr, 0).max():.4f}")
    per_round_best = [np.nanmax(np.where((g.TR[:, :, r] > TRUTH_MIN) & (g.C[:, :, r] > 0), g.CR[:, :, r], np.nan)) for r in range(nR)]
    print(f"best cand_ratio per round with truth_ratio > {TRUTH_MIN}, each round tuned alone: "
          f"mean {np.mean(per_round_best):.4f}, {sum(b > CAND_TARGET for b in per_round_best)} of {nR} rounds above {CAND_TARGET}")

    # 4. one combination for both calls
    ok = usable & (min_tr > TRUTH_MIN)
    order = np.argsort(-np.where(ok, mean_cr, -1), axis=None)[:10]
    print("\ntop single combinations (truth_ratio > 0.97 in every round):")
    for flat in order:
        i, j = np.unravel_index(flat, mean_cr.shape)
        print(f"  mbq={g.mbqs[i]:>2} het={g.hets[j]:<8g} mean cand_ratio {mean_cr[i, j]:.4f}  truth_ratio mean {mean_tr[i, j]:.4f} min {min_tr[i, j]:.4f}")
    print("best heterozygosity for each min_base_quality_score:")
    for i, m in enumerate(g.mbqs):
        row = np.where(ok[i], mean_cr[i], -1)
        j = int(row.argmax())
        print(f"  mbq={m:>2}: " + (f"het={g.hets[j]:<8g} mean cand_ratio {row[j]:.4f}" if row[j] > 0 else "no candidates on binned rounds"))

    # 5. the file's two calls with its own mbq values (30, then 20): heterozygosity per call
    res = []
    for h1 in g.hets:
        for h2 in g.hets:
            h, c, short = g.two_calls((30, h1), (20, h2))
            if (c > 0).all() and (h / g.T).min() > TRUTH_MIN:
                res.append(((h / c).mean(), h1, h2, int(short.sum())))
    res.sort(reverse=True)
    print("\nmbq kept at 30 (first call) and 20 (second call); heterozygosity per call:")
    for cr, h1, h2, n in res[:5]:
        h, c, _ = g.two_calls((30, h1), (20, h2))
        print(f"  first het={h1:<8g} second het={h2:<8g} second call on {n} rounds: {summary(g, h, c)}")

    # 6. leave one round out: choose on 18 rounds, apply to the 19th
    below = 0
    held = []
    for r in range(nR):
        oth = np.arange(nR) != r
        okr = (g.C[:, :, oth] > 0).all(axis=2) & (g.TR[:, :, oth].min(axis=2) > TRUTH_MIN)
        score = np.where(okr, np.nanmean(np.where(g.C[:, :, oth] > 0, g.CR[:, :, oth], 0.0), axis=2), -1)
        i, j = np.unravel_index(score.argmax(), score.shape)
        held.append((g.CR[i, j, r], g.TR[i, j, r]))
        below += g.TR[i, j, r] <= TRUTH_MIN
    print(f"\nleave-one-round-out (single combination): held-out cand_ratio mean {np.mean([x[0] for x in held]):.4f}, "
          f"truth_ratio mean {np.mean([x[1] for x in held]):.4f}, held-out rounds at or below {TRUTH_MIN}: {below} of {nR}")

    # 7. effect of each parameter
    i22 = g.mbqs.index(22)
    print("\nheterozygosity at mbq=22 (19 rounds): mean cand_ratio / mean truth_ratio / false candidates / true candidates")
    for het in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 2e-8, 1e-8, 1e-9, 1e-10, 1e-12, 1e-16, 1e-20, 1e-30):
        j = g.hets.index(het)
        print(f"  {het:<7g} {np.nanmean(g.CR[i22, j]):.4f} / {g.TR[i22, j].mean():.4f} / {int((g.C[i22, j] - g.H[i22, j]).sum())} / {int(g.H[i22, j].sum())}")
    for het in (0.01, 2e-8):
        j = g.hets.index(het)
        print(f"min_base_quality_score at het={het:g}: full-range cand_ratio / truth_ratio | binned cand_ratio / truth_ratio")
        for m in (0, 10, 20, 22, 25, 29, 30, 32, 34, 35, 38, 40):
            i = g.mbqs.index(m)
            full = f"{np.nanmean(g.CR[i, j][~g.binned]):.4f} / {g.TR[i, j][~g.binned].mean():.4f}"
            binned = f"{np.nanmean(g.CR[i, j][g.binned]):.4f} / {g.TR[i, j][g.binned].mean():.4f}" if (g.C[i, j][g.binned] > 0).all() else "no candidates"
            print(f"  {m:>2}: {full} | {binned}")


if __name__ == "__main__":
    main()
