"""
Exhaustive grid: every integer min_base_quality_score x a dense heterozygosity
ladder, from one traversal of the reads per round.

Uses only the BAM, the reference and the region. The traversal is the one in
``test_method._pass2_chunk`` without the quality test; the per-position sums are
then rebuilt for each min_base_quality_score in the same order the function
adds them, so the sets are identical to ``get_candidated_positions``. This is
checked against the sets cand_grid.py produced with the function's own passes.

Output per round: ``<round>.fine.npz`` with, for each mbq, the positions that
pass at the loosest heterozygosity and how many ladder steps each one survives.

    python cand_grid_fine.py [--rounds r1,r2]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import test_method as tm
from cand_grid import OUT_DIR, ROUND_IDS, key, load_reads, round_inputs
from gatk_hc.tempfiles import cleanup_registered

MBQ_VALUES = list(range(0, 41))
COARSE_HET = [float(f"1e-{k}") for k in list(range(1, 21)) + [25, 30]]
FINE_HET = [float(f"{m}e-{k}") for k in range(5, 12) for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)]
HET_LADDER = sorted(set(COARSE_HET) | set(FINE_HET), reverse=True)  # loosest first


def _collect_chunk(start: int, end: int):
    """(position, quality, is_alt) for every aligned base at a pass-1 position."""
    reads = tm._W_READS
    reference = tm._W_REF
    ref_start = tm._W_REF_START
    ref_len = len(reference)
    alt_pos = tm._W_ALT
    alt_lo = tm._W_ALT_LO
    alt_hi = tm._W_ALT_HI
    match_ops, op_i, op_d, op_s, op_n = tm._MATCH_OPS, tm._I, tm._D, tm._S, tm._N
    base_ne_ref = tm._base_ne_ref
    P: List[int] = []
    Q: List[int] = []
    A: List[bool] = []

    for read in reads[start:end]:
        if read.is_unmapped or read.reference_start is None or read.query_sequence is None:
            continue
        cigar = read.cigartuples
        if cigar is None:
            continue
        if read.is_secondary or read.is_supplementary:
            continue
        if read.is_duplicate or read.is_qcfail:
            continue
        if read.mapping_quality == 255:
            continue
        r_lo = int(read.reference_start)
        r_hi = int(read.reference_end) if read.reference_end is not None else r_lo
        if r_hi < alt_lo or r_lo > alt_hi:
            continue

        seq = read.query_sequence
        quals = read.query_qualities
        seq_len = len(seq)
        qpos = 0
        ref_pos0 = r_lo
        n_ops = len(cigar)
        for i, (op, length) in enumerate(cigar):
            if op in match_ops:
                before_indel = i + 1 < n_ops and cigar[i + 1][0] in (op_i, op_d)
                last = length - 1
                for off in range(length):
                    if qpos >= seq_len:
                        break
                    pos0 = ref_pos0 + off
                    if pos0 in alt_pos:
                        idx = pos0 - ref_start
                        if 0 <= idx < ref_len:
                            is_alt = base_ne_ref(seq[qpos], reference[idx])
                            if not is_alt and off == last and before_indel:
                                is_alt = True
                            P.append(pos0)
                            Q.append(int(quals[qpos]) if quals is not None else 0)
                            A.append(is_alt)
                    qpos += 1
                ref_pos0 += length
            elif op == op_d:
                ref_pos0 += length
            elif op == op_i or op == op_s:
                qpos += length
            elif op == op_n:
                ref_pos0 += length
    return np.array(P, dtype=np.int64), np.array(Q, dtype=np.int16), np.array(A, dtype=bool)


def _term_tables():
    """Per-base addends of _pass2_chunk, indexed by 2 * quality + is_alt."""
    w0 = np.zeros(510)
    w1 = np.zeros(510)
    w2 = np.zeros(510)
    for q in range(255):
        err_third = tm._QUAL_ERR_LOG10[q] + tm._LOG10_ONE_THIRD
        prob_log10 = tm._QUAL_PROB_LOG10[q]
        for alt in (0, 1):
            ref_val, non_ref = (err_third, prob_log10) if alt else (prob_log10, err_third)
            k = 2 * q + alt
            w0[k] = ref_val + tm._LOG10_PLY
            w1[k] = tm._log10_sum(ref_val, non_ref) if q > 0 else 0.0
            w2[k] = non_ref + tm._LOG10_PLY
    return w0, w1, w2


def fine_round(round_id: str):
    t0 = time.time()
    inputs = round_inputs(round_id)
    region = inputs["region"]
    reads = load_reads(inputs)

    region_start = int(region["start"]) - 1
    with pysam.FastaFile(str(inputs["reference_path"])) as fasta:
        reference = fasta.fetch(region["chr"], region_start, int(region["end"]))
    n_reads = len(reads)
    tm._W_READS = reads
    tm._W_REF = reference
    tm._W_REF_START = region_start
    n_workers = max(1, min(os.cpu_count() or 4, 16))
    chunk_size = max(5_000, n_reads // (n_workers * 4) or 5_000)
    ranges = [(s, min(s + chunk_size, n_reads)) for s in range(0, n_reads, chunk_size)]

    alt_pos: Set[int] = set()
    for partial in tm._run_pool(tm._pass1_chunk, ranges, n_workers):
        alt_pos.update(partial)
    tm._W_ALT = alt_pos
    tm._W_ALT_LO = min(alt_pos)
    tm._W_ALT_HI = max(alt_pos)

    chunks = tm._run_pool(_collect_chunk, ranges, n_workers)
    del reads
    tm._W_READS = None

    positions = np.fromiter(sorted(alt_pos), dtype=np.int64, count=len(alt_pos))
    n_pos = len(positions)
    w0, w1, w2 = _term_tables()
    prepared = []
    for P, Q, A in chunks:
        if len(P) == 0:
            continue
        k = 2 * np.minimum(Q, 254).astype(np.int64) + A
        idx = np.searchsorted(positions, P)
        lo = int(idx.min())
        # Reads are coordinate-sorted, so a chunk touches a narrow index window.
        prepared.append((lo, int(idx.max()) - lo + 1, idx - lo, Q, A, w0[k], w1[k], w2[k]))
    del chunks

    consts = [tm._make_posterior_consts(h) for h in HET_LADDER]
    ply = tm._LOG10_PLY
    out = {}
    sizes = {}
    for mbq in MBQ_VALUES:
        a0 = np.zeros(n_pos)
        a1 = np.zeros(n_pos)
        a2 = np.zeros(n_pos)
        rc = np.zeros(n_pos, dtype=np.int64)
        n_alt = np.zeros(n_pos, dtype=np.int64)
        for lo, width, idx, Q, A, t0_, t1_, t2_ in prepared:  # chunk order = merge order of the function
            m = Q > mbq
            if not m.any():
                continue
            im = idx[m]
            win = slice(lo, lo + width)
            a0[win] += np.bincount(im, weights=t0_[m], minlength=width)
            a1[win] += np.bincount(im, weights=t1_[m], minlength=width)
            a2[win] += np.bincount(im, weights=t2_[m], minlength=width)
            rc[win] += np.bincount(im, minlength=width)
            n_alt[win] += np.bincount(im[A[m]], minlength=width)

        sel = np.flatnonzero((n_alt > 0) & (rc > 0))
        denom = rc[sel] * ply
        gl0, gl1, gl2 = a0[sel] - denom, a1[sel] - denom, a2[sel] - denom
        keep = ~((gl0 >= gl1) & (gl0 >= gl2))  # first gate of _nonref_posterior_ploidy2_fast
        sel, gl0, gl1, gl2 = sel[keep], gl0[keep], gl1[keep], gl2[keep]
        passes = np.zeros((len(sel), len(HET_LADDER)), dtype=bool)
        for j, (c0, c1, c2) in enumerate(consts):
            u0, u1, u2 = gl0 + c0, gl1 + c1, gl2 + c2
            passes[:, j] = ~((u0 >= u1) & (u0 >= u2))
        # Lower heterozygosity never admits a position a higher one rejects.
        if (passes[:, 1:] & ~passes[:, :-1]).any():
            raise AssertionError(f"{round_id} mbq={mbq}: sets are not nested in heterozygosity")
        steps = passes.sum(axis=1).astype(np.int16)
        live = steps > 0
        out[f"m{mbq}_pos"] = positions[sel[live]]
        out[f"m{mbq}_steps"] = steps[live]
        for j, h in enumerate(HET_LADDER):
            sizes[(mbq, h)] = int((steps > j).sum())

    # Identity check against the sets built with the function's own passes.
    checked = 0
    coarse_path = OUT_DIR / f"{round_id}.coarse.npz"
    if coarse_path.is_file():
        with np.load(coarse_path) as coarse:
            for name in coarse.files:
                mbq_s, het_s = name[1:].split("_h")
                mbq, het = int(mbq_s), float(het_s)
                if mbq not in MBQ_VALUES or het not in HET_LADDER:
                    continue
                j = HET_LADDER.index(het)
                mine = out[f"m{mbq}_pos"][out[f"m{mbq}_steps"] > j]
                if not np.array_equal(mine, coarse[name]):
                    raise AssertionError(f"{round_id} {key(mbq, het)}: differs from the function's set")
                checked += 1

    np.savez_compressed(OUT_DIR / f"{round_id}.fine.npz", het_ladder=np.array(HET_LADDER), **out)
    with (OUT_DIR / "counts.fine.tsv").open("a", encoding="utf-8") as fh:
        for (mbq, h), n in sizes.items():
            fh.write(f"{round_id}\t{mbq}\t{h:.6g}\t{n}\n")
    print(
        f"{round_id}: total={time.time() - t0:.0f}s grid={len(MBQ_VALUES)}x{len(HET_LADDER)} "
        f"identical_to_function={checked}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="")
    args = ap.parse_args()
    for round_id in [r for r in args.rounds.split(",") if r] or ROUND_IDS:
        try:
            fine_round(round_id)
        finally:
            cleanup_registered()


if __name__ == "__main__":
    main()
