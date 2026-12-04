"""
Grid of candidate-position sets over (min_base_quality_score, heterozygosity).

Uses only the BAM, the reference and the region. It runs the same passes as
``test_method.get_candidated_positions`` and saves, per round, one sorted array
of candidate positions for every grid point, plus a table of set sizes.

    python cand_grid.py --mbq 0,5,10 --het 1e-2,1e-3 [--rounds r1,r2] [--tag coarse]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import test_method as tm
from gatk_hc.bam_io import load_detached_reads
from gatk_hc.read_filter import filter_reads_by_mapq_and_mrpas
from gatk_hc.tempfiles import cleanup_registered, mkdtemp

ROUND_DATA = Path("/home/trong/PC/SN_107_test/round_logs/round_data")
REFERENCE = "/home/trong/PC/SN_107_test/datasets/reference/{chrom}/{chrom}.fa"
OUT_DIR = Path(__file__).resolve().parent / "logs" / "cand_grid"

# Fixed inputs of get_candidated_positions: reads come from the same filter the
# harness uses; reference and region are the round's own.
MIN_MAPPING_QUALITY = 40
MAX_READS_PER_ALIGNMENT_START = 5

ROUND_IDS = [
    "round_180cf0d68bb83a79_86.80",
    "2026-10-11T044200_0000_87.96",
    "2026-10-20T130600_0000_89.43",
    "2026-10-27T143400_0000_87.61",
    "2026-10-27T154600_0000_92.32",
    "2026-10-31T132200_0000_81.09",
    "2026-10-31T143400_0000_84.89",
    "2026-10-27T181000_0000_83.81",
    "2026-10-27T214600_0000_87.68",
    "2026-10-28T023400_0000_92.48",
    "2026-10-28T034600_0000_83.21",
    "2026-10-28T061000_0000_83.58",
    "2026-10-28T072200_0000_83.22",
    "2026-10-28T083400_0000_90.11",
    "2026-10-28T094600_0000_84.40",
    "2026-10-28T121000_0000_86.24",
    "2026-10-28T132200_0000_84.94",
    "2026-10-28T203400_0000_87.87",
    "2026-10-29T061000_0000_83.50",
]


def key(mbq: int, het: float) -> str:
    return f"m{int(mbq)}_h{float(het):.6g}"


def round_inputs(round_id: str) -> dict:
    data = ROUND_DATA / round_id
    text = (data / "region.txt").read_text().strip()
    chrom, span = text.split(":")
    start, end = span.split("-")
    return {
        "bam_path": data / "input.bam",
        "bam_bai_path": data / "input.bam.bai",
        "reference_path": REFERENCE.format(chrom=chrom),
        "region": {"chr": chrom, "start": int(start), "end": int(end)},
    }


def load_reads(inputs: dict):
    region = inputs["region"]
    interval = f"{region['chr']}:{region['start']}-{region['end']}"
    filtered_bam = mkdtemp(prefix="gatk_hc_filt_") / "filtered.bam"
    filter_reads_by_mapq_and_mrpas(
        inputs["bam_path"],
        inputs["bam_bai_path"],
        MIN_MAPPING_QUALITY,
        MAX_READS_PER_ALIGNMENT_START,
        intervals=[interval],
        output_bam=filtered_bam,
        materialize_reads=False,
    )
    return load_detached_reads(filtered_bam)


def candidate_sets(
    reads, reference_path, region, mbq_values: Sequence[int], het_values: Sequence[float]
) -> Dict[Tuple[int, float], Set[int]]:
    """Same computation as tm.get_candidated_positions, for a grid of values.

    Pass 1 does not depend on either parameter, pass 2 depends only on
    min_base_quality_score, and heterozygosity enters only in _get_prob_fast.
    """
    region_start = int(region["start"]) - 1
    region_end = int(region["end"])
    with pysam.FastaFile(str(reference_path)) as fasta:
        reference = fasta.fetch(region["chr"], region_start, region_end)

    n_reads = len(reads)
    tm._W_READS = reads
    tm._W_REF = reference
    tm._W_REF_START = region_start

    n_workers = max(1, min(os.cpu_count() or 4, 16))
    chunk_size = max(5_000, n_reads // (n_workers * 4) or 5_000)
    ranges = [(s, min(s + chunk_size, n_reads)) for s in range(0, n_reads, chunk_size)]
    if n_reads < 20_000:
        n_workers = 1

    alt_pos: Set[int] = set()
    for partial in tm._run_pool(tm._pass1_chunk, ranges, n_workers):
        alt_pos.update(partial)
    tm._W_ALT = alt_pos
    tm._W_ALT_LO = min(alt_pos)
    tm._W_ALT_HI = max(alt_pos)

    out: Dict[Tuple[int, float], Set[int]] = {}
    for mbq in mbq_values:
        tm._W_MBQ = int(mbq)
        merged: Dict[int, List[float]] = {}
        real_alt: Set[int] = set()
        for local_acc, local_real_alt in tm._run_pool(tm._pass2_chunk, ranges, n_workers):
            real_alt.update(local_real_alt)
            for pos0, vals in local_acc.items():
                dest = merged.get(pos0)
                if dest is None:
                    merged[pos0] = vals
                else:
                    dest[0] += vals[0]
                    dest[1] += vals[1]
                    dest[2] += vals[2]
                    dest[3] += vals[3]
        for het in het_values:
            prob = tm._get_prob_fast(merged, float(het))
            out[(int(mbq), float(het))] = {p for p in real_alt if prob.get(p, 0.0) > 0.0}
    return out


def run_round(round_id: str, mbq_values, het_values, tag: str, check: Sequence[Tuple[int, float]]):
    t0 = time.time()
    inputs = round_inputs(round_id)
    reads = load_reads(inputs)
    t_load = time.time() - t0
    sets = candidate_sets(reads, inputs["reference_path"], inputs["region"], mbq_values, het_values)

    # The grid must reproduce the function it stands in for.
    for mbq, het in check:
        if (mbq, het) not in sets:
            continue
        direct = tm.get_candidated_positions(
            reads=reads,
            reference_path=inputs["reference_path"],
            region=inputs["region"],
            min_base_quality_score=mbq,
            heterozygosity=het,
        )
        direct = direct if isinstance(direct, set) else set()
        if direct != sets[(mbq, het)]:
            raise AssertionError(f"{round_id} {key(mbq, het)}: grid set differs from get_candidated_positions")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f"{round_id}.{tag}.npz",
        **{key(m, h): np.fromiter(sorted(s), dtype=np.int64, count=len(s)) for (m, h), s in sets.items()},
    )
    with (OUT_DIR / f"counts.{tag}.tsv").open("a", encoding="utf-8") as fh:
        for (m, h), s in sets.items():
            fh.write(f"{round_id}\t{m}\t{h:.6g}\t{len(s)}\n")
    print(
        f"{round_id}: reads={len(reads)} load={t_load:.0f}s total={time.time() - t0:.0f}s "
        f"points={len(sets)} checked={len(check)}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbq", required=True)
    ap.add_argument("--het", required=True)
    ap.add_argument("--rounds", default="")
    ap.add_argument("--tag", default="coarse")
    ap.add_argument("--check", default="", help="mbq:het pairs to verify against get_candidated_positions")
    args = ap.parse_args()

    mbq_values = [int(x) for x in args.mbq.split(",")]
    het_values = [float(x) for x in args.het.split(",")]
    rounds = [r for r in args.rounds.split(",") if r] or ROUND_IDS
    check = [(int(a), float(b)) for a, b in (c.split(":") for c in args.check.split(",") if c)]

    for round_id in rounds:
        try:
            run_round(round_id, mbq_values, het_values, args.tag, check)
        finally:
            cleanup_registered()


if __name__ == "__main__":
    main()
