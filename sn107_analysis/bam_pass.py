"""
Single-pass BAM profile for one SN107 round.

usage: bam_pass.py <round_dir> <out_dir>

Writes <out_dir>/bam_summary.json, arrays.npz (per-base depth / MAPQ / base
counts over the challenge region) and indel_events.pkl (CIGAR indel evidence).
"""

import json
import pickle
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
import pysam

round_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

region = (round_dir / "region.txt").read_text().strip()
chrom, span = region.split(":")
r_start1, r_end1 = (int(x) for x in span.split("-"))
OFF = r_start1 - 1  # 0-based start
L = r_end1 - OFF

FLAG_BITS = {
    "paired": 1, "proper_pair": 2, "unmapped": 4, "mate_unmapped": 8, "reverse": 16,
    "read1": 64, "read2": 128, "secondary": 256, "qc_fail": 512, "duplicate": 1024,
    "supplementary": 2048,
}

t0 = time.time()
bam = pysam.AlignmentFile(str(round_dir / "input.bam"), "rb")
header = bam.header.to_dict()

flag_counts = Counter()
n_total = 0
mapq_hist = np.zeros(256, dtype=np.int64)
len_hist = Counter()
bq_hist = np.zeros(128, dtype=np.int64)
cycle_sum = np.zeros(400, dtype=np.float64)
cycle_n = np.zeros(400, dtype=np.int64)
cigar_op_bases = Counter()
mate_other_contig = 0
tags_seen = Counter()

starts = array("i")
ends = array("i")
mapqs = array("B")
flags = array("H")
nms = array("h")
softclips = array("h")
qlens = array("h")
tlens = array("i")
has_indel = array("B")

indel_events = Counter()       # (anchor_pos_1based, 'I'|'D', length) -> reads, MAPQ>=20
indel_events_all = Counter()   # same, any MAPQ
ins_seqs = {}                  # (anchor, 'I', length) -> Counter(inserted sequence)

for r in bam.fetch(until_eof=True):
    n_total += 1
    f = r.flag
    for name, bit in FLAG_BITS.items():
        if f & bit:
            flag_counts[name] += 1
    if f & 4:
        continue
    mq = r.mapping_quality
    mapq_hist[mq] += 1
    if f & (256 | 512 | 1024):
        continue  # HC drops secondary / QC-fail / duplicate reads
    if (f & 1) and not (f & 8) and r.next_reference_id != r.reference_id:
        mate_other_contig += 1
    ql = r.query_length
    len_hist[ql] += 1
    ct = r.cigartuples
    sc = 0
    indel = 0
    for op, ln in ct:
        cigar_op_bases[op] += ln
        if op == 4:
            sc += ln
        elif op == 1 or op == 2:
            indel = 1
    try:
        nm = r.get_tag("NM")
    except KeyError:
        nm = -1
    s = r.reference_start
    starts.append(s)
    ends.append(r.reference_end)
    mapqs.append(mq)
    flags.append(f)
    nms.append(nm)
    softclips.append(sc)
    qlens.append(ql)
    tlens.append(r.template_length)
    has_indel.append(indel)

    if indel:
        pos = s
        qpos = 0
        seq = r.query_sequence
        for op, ln in ct:
            if op == 0 or op == 7 or op == 8:
                pos += ln
                qpos += ln
            elif op == 1:
                key = (pos, "I", ln)  # pos (0-based next ref base) == 1-based anchor base
                indel_events_all[key] += 1
                if mq >= 20:
                    indel_events[key] += 1
                    ins_seqs.setdefault(key, Counter())[seq[qpos:qpos + ln]] += 1
                qpos += ln
            elif op == 2:
                key = (pos, "D", ln)
                indel_events_all[key] += 1
                if mq >= 20:
                    indel_events[key] += 1
                pos += ln
            elif op == 4:
                qpos += ln
            elif op == 3:
                pos += ln

    if n_total % 5 == 0:
        q = np.frombuffer(r.query_qualities, dtype=np.uint8)
        bq_hist += np.bincount(q, minlength=128)[:128]
        qc = q[::-1] if f & 16 else q
        cycle_sum[: len(qc)] += qc
        cycle_n[: len(qc)] += 1
    if n_total <= 20000:
        for tag, _ in r.get_tags():
            tags_seen[tag] += 1

bam.close()
t_loop = time.time() - t0

starts = np.frombuffer(starts, dtype=np.int32)
ends = np.frombuffer(ends, dtype=np.int32)
mapqs = np.frombuffer(mapqs, dtype=np.uint8)
flags = np.frombuffer(flags, dtype=np.uint16)
nms = np.frombuffer(nms, dtype=np.int16)
softclips = np.frombuffer(softclips, dtype=np.int16)
qlens = np.frombuffer(qlens, dtype=np.int16)
tlens = np.frombuffer(tlens, dtype=np.int32)
has_indel = np.frombuffer(has_indel, dtype=np.uint8)
n_use = len(starts)


def depth_of(mask, weights=None):
    a = np.clip(starts[mask] - OFF, 0, L)
    b = np.clip(ends[mask] - OFF, 0, L)
    w = None if weights is None else weights[mask].astype(np.float64)
    d = np.bincount(a, weights=w, minlength=L + 1) - np.bincount(b, weights=w, minlength=L + 1)
    return np.cumsum(d)[:L]


overlap = (ends > OFF) & (starts < OFF + L)
depth_all = depth_of(overlap)
depth_mq20 = depth_of(overlap & (mapqs >= 20))
depth_mq40 = depth_of(overlap & (mapqs >= 40))
depth_mq60 = depth_of(overlap & (mapqs >= 60))
depth_mq0 = depth_of(overlap & (mapqs == 0))
mapq_sum = depth_of(overlap, weights=mapqs)
mean_mapq = np.divide(mapq_sum, depth_all, out=np.zeros(L), where=depth_all > 0)


def pct(a, qs=(1, 5, 10, 25, 50, 75, 90, 95, 99)):
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


def frac_below(a, thresholds=(1, 5, 10, 15, 20)):
    return {f"<{t}": float((a < t).mean()) for t in thresholds}


def low_runs(depth, thr, min_len):
    low = depth < thr
    edges = np.diff(np.concatenate(([0], low.view(np.int8), [0])))
    s = np.flatnonzero(edges == 1)
    e = np.flatnonzero(edges == -1)
    keep = (e - s) >= min_len
    return [(int(a + OFF + 1), int(b + OFF), int(b - a), float(depth[a:b].mean())) for a, b in zip(s[keep], e[keep])]


in_reg = overlap
proper = (flags & 2) > 0
tl = tlens[in_reg & proper & (tlens > 0) & (tlens < 5000)]

# reads sharing an alignment start (HC PositionalDownsampler key), per MAPQ floor
mrpas = {}
for floor in (20, 40, 60):
    m = in_reg & (mapqs >= floor)
    _, counts = np.unique(starts[m], return_counts=True)
    total = int(counts.sum())
    entry = {"reads": total, "distinct_starts": int(len(counts)),
             "max_at_one_start": int(counts.max()),
             "starts_hist": {str(k): int((counts == k).sum()) for k in range(1, 9)}}
    entry["starts_hist"][">8"] = int((counts > 8).sum())
    for cap in (1, 2, 3, 4, 5, 8, 10, 25, 50):
        entry[f"frac_reads_dropped_cap{cap}"] = float(np.maximum(counts - cap, 0).sum() / total)
    mrpas[f"mapq>={floor}"] = entry

win = 100_000
n_win = L // win
win_tab = []
for i in range(n_win):
    sl = slice(i * win, (i + 1) * win)
    win_tab.append((int(OFF + i * win + 1), float(depth_all[sl].mean()), float(depth_mq40[sl].mean()),
                    float(mean_mapq[sl].mean()), float(depth_mq0[sl].sum() / max(depth_all[sl].sum(), 1))))

bq_vals = {int(q): int(c) for q, c in enumerate(bq_hist) if c}
bq_total = sum(bq_vals.values())
mapped = int(mapq_hist.sum())

summary = {
    "round_dir": str(round_dir), "region": region, "region_len": L,
    "header": {"HD": header.get("HD"), "RG": header.get("RG"), "PG": header.get("PG"),
               "SQ": header.get("SQ")},
    "n_records": n_total,
    "flags": dict(flag_counts),
    "flag_fracs": {k: v / n_total for k, v in flag_counts.items()},
    "mate_on_other_contig": mate_other_contig,
    "hc_usable_reads(mapped,primary/supp,non-dup,non-qcfail)": n_use,
    "reads_overlapping_region": int(in_reg.sum()),
    "reads_outside_region": int((~in_reg).sum()),
    "read_length_hist": {str(k): v for k, v in sorted(len_hist.items(), key=lambda kv: -kv[1])[:8]},
    "read_length_mean": float(qlens.mean()),
    "mapq_hist_bins": {
        "0": int(mapq_hist[0]), "1-19": int(mapq_hist[1:20].sum()), "20-39": int(mapq_hist[20:40].sum()),
        "40-59": int(mapq_hist[40:60].sum()), "60": int(mapq_hist[60]), ">60": int(mapq_hist[61:].sum()),
    },
    "mapq_fracs": {
        "0": float(mapq_hist[0] / mapped), "<20": float(mapq_hist[:20].sum() / mapped),
        "<40": float(mapq_hist[:40].sum() / mapped), "<60": float(mapq_hist[:60].sum() / mapped),
        "60": float(mapq_hist[60] / mapped),
    },
    "mapq_distinct_values": {int(q): int(c) for q, c in enumerate(mapq_hist) if c},
    "base_quality_hist(1 in 5 reads)": bq_vals,
    "base_quality_fracs": {str(q): c / bq_total for q, c in bq_vals.items()},
    "base_quality_mean": sum(q * c for q, c in bq_vals.items()) / bq_total,
    "bq_mean_by_cycle(first/mid/last 5)": {
        "first": [round(float(x), 2) for x in (cycle_sum[:5] / np.maximum(cycle_n[:5], 1))],
        "mid": [round(float(x), 2) for x in (cycle_sum[60:65] / np.maximum(cycle_n[60:65], 1))],
        "last": [round(float(x), 2) for x in (cycle_sum[123:128] / np.maximum(cycle_n[123:128], 1))],
    },
    "insert_size": {**pct(tl), "mean": float(tl.mean()), "sd": float(tl.std()), "n": int(len(tl))} if len(tl) else None,
    "softclip": {
        "reads_with_softclip_frac": float((softclips[in_reg] > 0).mean()),
        "softclipped_base_frac": float(softclips[in_reg].sum() / qlens[in_reg].sum()),
        "reads_softclip>=20bp_frac": float((softclips[in_reg] >= 20).mean()),
    },
    "cigar_bases": {"M": cigar_op_bases[0], "I": cigar_op_bases[1], "D": cigar_op_bases[2],
                    "S": cigar_op_bases[4], "H": cigar_op_bases[5], "N": cigar_op_bases[3]},
    "reads_with_indel_frac": float(has_indel[in_reg].mean()),
    "NM": {"mean": float(nms[nms >= 0].mean()), "frac_0": float((nms == 0).mean()),
           "frac>=3": float((nms >= 3).mean()), "frac>=6": float((nms >= 6).mean()),
           "mismatch_rate_per_base": float(nms[nms >= 0].sum() / qlens[nms >= 0].sum())},
    "tags_in_first_20k": dict(tags_seen.most_common(15)),
    "depth_all": {**pct(depth_all), "mean": float(depth_all.mean()), "sd": float(depth_all.std()), **frac_below(depth_all)},
    "depth_mapq>=20": {**pct(depth_mq20), "mean": float(depth_mq20.mean()), **frac_below(depth_mq20)},
    "depth_mapq>=40": {**pct(depth_mq40), "mean": float(depth_mq40.mean()), **frac_below(depth_mq40)},
    "depth_mapq>=60": {**pct(depth_mq60), "mean": float(depth_mq60.mean()), **frac_below(depth_mq60)},
    "depth_high": {">60": float((depth_all > 60).mean()), ">100": float((depth_all > 100).mean()),
                   "max": float(depth_all.max())},
    "mapq0_base_frac": float(depth_mq0.sum() / depth_all.sum()),
    "bases_with_mean_mapq<40_frac": float(((mean_mapq < 40) & (depth_all > 0)).mean()),
    "bases_with_mean_mapq<20_frac": float(((mean_mapq < 20) & (depth_all > 0)).mean()),
    "low_cov_runs(depth_all<10,>=100bp)": low_runs(depth_all, 10, 100),
    "low_cov_runs(depth_mq40<10,>=200bp) count/bp": [
        len(low_runs(depth_mq40, 10, 200)), int(sum(x[2] for x in low_runs(depth_mq40, 10, 200)))],
    "low_cov_runs_mq40_top15": sorted(low_runs(depth_mq40, 10, 200), key=lambda x: -x[2])[:15],
    "alignment_start_multiplicity": mrpas,
    "windows_100kb(start,depth,depth_mq40,mean_mapq,mq0_frac)": win_tab,
    "indel_event_keys_mq20": len(indel_events),
    "seconds_read_loop": round(t_loop, 1),
}

# per-base ACGT counts (BQ>=20; unmapped/secondary/qcfail/dup skipped), chunked
t1 = time.time()
bam = pysam.AlignmentFile(str(round_dir / "input.bam"), "rb")
acgt = np.zeros((4, L), dtype=np.uint16)
step = 500_000
for a in range(0, L, step):
    b = min(L, a + step)
    cov = bam.count_coverage(chrom, OFF + a, OFF + b, quality_threshold=20, read_callback="all")
    for k in range(4):
        acgt[k, a:b] = np.minimum(np.frombuffer(cov[k], dtype=cov[k].typecode), 65535).astype(np.uint16)
bam.close()
summary["seconds_count_coverage"] = round(time.time() - t1, 1)

np.savez_compressed(
    out_dir / "arrays.npz",
    off=OFF, depth_all=depth_all.astype(np.uint16), depth_mq20=depth_mq20.astype(np.uint16),
    depth_mq40=depth_mq40.astype(np.uint16), depth_mq60=depth_mq60.astype(np.uint16),
    depth_mq0=depth_mq0.astype(np.uint16), mean_mapq=mean_mapq.astype(np.float32), acgt=acgt,
)
with open(out_dir / "indel_events.pkl", "wb") as fh:
    pickle.dump({"mq20": dict(indel_events), "all": dict(indel_events_all),
                 "ins_seqs": {k: dict(v) for k, v in ins_seqs.items()}}, fh)
(out_dir / "bam_summary.json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: v for k, v in summary.items() if not k.startswith("windows") and k != "header"}, indent=1, default=str))
