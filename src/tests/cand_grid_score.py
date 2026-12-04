"""
Measure cand_ratio / truth_ratio for the candidate sets saved by cand_grid.py.

The only use of truth here is the harness's own measurement,
``TruthVariant.check_start_positions``; its printed line is parsed as-is.

    python cand_grid_score.py --tag coarse
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cand_grid import OUT_DIR, ROUND_DATA, ROUND_IDS, round_inputs
from truth import TruthVariant

LINE = re.compile(r"cand_ratio: (\d+)/(\d+)=[\d.]+, truth_ratio: (\d+)/(\d+)=[\d.]+")


def iter_sets(npz):
    """Yield (mbq, het, positions) for both file layouts written by the grid scripts."""
    if "het_ladder" in npz.files:  # cand_grid_fine.py: nested sets stored as survival steps
        ladder = npz["het_ladder"]
        for name in npz.files:
            if not name.endswith("_pos"):
                continue
            mbq = name[1:-4]
            pos, steps = npz[name], npz[f"m{mbq}_steps"]
            for j, het in enumerate(ladder):
                yield mbq, f"{het:.6g}", pos[steps > j]
    else:  # cand_grid.py: one array per grid point
        for name in npz.files:
            mbq, het = name[1:].split("_h")
            yield mbq, het, npz[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="coarse")
    args = ap.parse_args()

    out_path = OUT_DIR / f"scores.{args.tag}.tsv"
    with out_path.open("w", encoding="utf-8") as out:
        out.write("round\tmbq\thet\thits\tcand\ttruth\n")
        for round_id in ROUND_IDS:
            npz_path = OUT_DIR / f"{round_id}.{args.tag}.npz"
            if not npz_path.is_file():
                continue
            checker = TruthVariant(
                truth_path=str(ROUND_DATA / round_id / "truth.vcf.gz"),
                region=round_inputs(round_id)["region"],
            )
            with np.load(npz_path) as sets:
                for mbq, het, array in iter_sets(sets):
                    positions = set(array.tolist())
                    if not positions:
                        out.write(f"{round_id}\t{mbq}\t{het}\t0\t0\t\n")
                        continue
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        checker.check_start_positions(positions)
                    hits, cand, hits2, truth = map(int, LINE.search(buf.getvalue()).groups())
                    assert hits == hits2
                    out.write(f"{round_id}\t{mbq}\t{het}\t{hits}\t{cand}\t{truth}\n")
            print(f"scored {round_id}", flush=True)
    print(out_path)


if __name__ == "__main__":
    main()
