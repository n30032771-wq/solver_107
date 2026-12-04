"""
Truth / mutations VCF + reference profile for one SN107 round, joined to the
per-base arrays written by bam_pass.py.

usage: vcf_pass.py <round_dir> <out_dir> <reference_fasta>
"""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pysam

round_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
ref_path = Path(sys.argv[3])

region = (round_dir / "region.txt").read_text().strip()
chrom, span = region.split(":")
r_start1, r_end1 = (int(x) for x in span.split("-"))
OFF = r_start1 - 1
L = r_end1 - OFF

fa = pysam.FastaFile(str(ref_path))
REF = fa.fetch(chrom, OFF, OFF + L).upper()
REF_PAD = fa.fetch(chrom, max(0, OFF - 200), OFF + L + 200).upper()
PAD0 = OFF - max(0, OFF - 200)

arr = np.load(out_dir / "arrays.npz")
depth_all = arr["depth_all"].astype(np.int32)
depth_mq40 = arr["depth_mq40"].astype(np.int32)
depth_mq60 = arr["depth_mq60"].astype(np.int32)
mean_mapq = arr["mean_mapq"]
acgt = arr["acgt"].astype(np.int32)
with open(out_dir / "indel_events.pkl", "rb") as fh:
    ev = pickle.load(fh)
indel_ev = ev["mq20"]

BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
TS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def cls_of(ref, alt, gt):
    d = abs(len(ref) - len(alt))
    if d >= 8:
        return "indel_8bp"
    if d >= 4:
        return "indel_4_7bp"
    if d >= 2:
        return "indel_2_3bp"
    if d == 1:
        return "indel_1bp"
    alleles = [a for a in gt if a is not None]
    hom = len(alleles) >= 2 and len(set(alleles)) == 1 and alleles[0] != 0
    return "snp_hom" if hom else "snp_het"


def hp_len(pos0):
    """Longest homopolymer run touching ref base pos0+1 (base after the anchor)."""
    i = pos0 + 1 + PAD0
    if i >= len(REF_PAD):
        return 0
    b = REF_PAD[i]
    lo = i
    while lo > 0 and REF_PAD[lo - 1] == b:
        lo -= 1
    hi = i
    while hi + 1 < len(REF_PAD) and REF_PAD[hi + 1] == b:
        hi += 1
    return hi - lo + 1


def str_context(pos0):
    """(unit_len, copies) of the best 1-6bp tandem repeat starting right after the anchor."""
    i = pos0 + 1 + PAD0
    best = (0, 0, 0)
    for u in range(1, 7):
        unit = REF_PAD[i:i + u]
        if len(unit) < u or "N" in unit:
            continue
        n = 1
        while REF_PAD[i + n * u:i + (n + 1) * u] == unit:
            n += 1
        # also extend left
        j = i
        while j - u >= 0 and REF_PAD[j - u:j] == unit:
            j -= u
            n += 1
        span_bp = n * u
        if n >= 2 and span_bp > best[2]:
            best = (u, n, span_bp)
    return best


def load(path):
    out = []
    vf = pysam.VariantFile(str(path))
    hdr = {
        "contigs": {k: v.length for k, v in vf.header.contigs.items()},
        "samples": list(vf.header.samples),
        "info": list(vf.header.info.keys()),
        "formats": list(vf.header.formats.keys()),
        "filters": list(vf.header.filters.keys()),
    }
    for rec in vf:
        gt = rec.samples[0]["GT"]
        out.append({
            "chrom": rec.chrom, "pos": rec.pos, "ref": rec.ref, "alts": tuple(rec.alts or ()),
            "gt": tuple(gt), "phased": bool(rec.samples[0].phased),
            "synthetic": "SYNTHETIC" in rec.info.keys(), "qual": rec.qual,
            "filter": tuple(rec.filter.keys()),
        })
    vf.close()
    return hdr, out


t_hdr, truth = load(round_dir / "truth.vcf.gz")
m_hdr, muts = load(round_dir / "mutations.vcf.gz")

S = {"region": region, "region_len": L}

# ---------------- reference ----------------
fai = [l.split("\t") for l in Path(str(ref_path) + ".fai").read_text().splitlines()]
comp = Counter(REF)
gc = (comp["G"] + comp["C"]) / max(1, L - comp["N"])
soft = fa.fetch(chrom, OFF, OFF + L)
S["reference"] = {
    "fasta": str(ref_path), "contigs": {c[0]: int(c[1]) for c in fai},
    "dict_first_lines": Path(str(ref_path.with_suffix(".dict"))).read_text().splitlines()[:3],
    "region_base_composition": dict(comp), "region_N_frac": comp["N"] / L, "region_GC": gc,
    "region_lowercase(softmasked repeat)_frac": sum(1 for c in soft if c.islower()) / L,
}
SOFT = np.frombuffer(soft.encode(), dtype=np.uint8) >= 97  # lowercase = repeat-masked

# homopolymer run-length map over the region
codes = np.frombuffer(REF.encode(), dtype=np.uint8)
change = np.flatnonzero(np.diff(codes) != 0) + 1
run_starts = np.concatenate(([0], change))
run_lens = np.diff(np.concatenate((run_starts, [L])))
hp_map = np.repeat(run_lens, run_lens)
S["reference"]["homopolymer_bases_frac"] = {f">={k}": float((hp_map >= k).mean()) for k in (4, 6, 8, 10, 15)}
S["reference"]["homopolymer_runs_count"] = {f">={k}": int((run_lens >= k).sum()) for k in (6, 8, 10, 15, 20)}

# ---------------- truth ----------------
def profile(recs, label):
    d = {"n_records": len(recs)}
    d["contigs_used"] = dict(Counter(r["chrom"] for r in recs))
    d["pos_range"] = [min(r["pos"] for r in recs), max(r["pos"] for r in recs)]
    d["outside_region"] = sum(1 for r in recs if not (r_start1 <= r["pos"] <= r_end1))
    d["multiallelic_records"] = sum(1 for r in recs if len(r["alts"]) > 1)
    d["gt_counts"] = dict(Counter("/".join("." if a is None else str(a) for a in r["gt"]) for r in recs).most_common(8))
    d["phased_records"] = sum(1 for r in recs if r["phased"])
    d["qual_values"] = {str(k): v for k, v in Counter(r["qual"] for r in recs).most_common(4)}
    d["filter_values"] = {",".join(k) or ".": v for k, v in Counter(r["filter"] for r in recs).most_common(4)}
    d["synthetic_flagged"] = sum(1 for r in recs if r["synthetic"])
    types = Counter()
    cls = Counter()
    ins_del = Counter()
    lens = Counter()
    titv = Counter()
    zyg = Counter()
    ref_mismatch = 0
    for r in recs:
        p0 = r["pos"] - 1 - OFF
        if 0 <= p0 and p0 + len(r["ref"]) <= L and REF[p0:p0 + len(r["ref"])] != r["ref"].upper():
            ref_mismatch += 1
        gt_alleles = [a for a in r["gt"] if a]
        alt = r["alts"][(gt_alleles[0] - 1) if gt_alleles else 0]
        c = cls_of(r["ref"], alt, r["gt"])
        cls[c] += 1
        hom = len(set(r["gt"])) == 1 and r["gt"][0] not in (0, None)
        dlen = len(alt) - len(r["ref"])
        if dlen == 0:
            kind = "SNV" if len(alt) == 1 else "MNP"
            if kind == "SNV":
                titv["ts" if (r["ref"], alt) in TS else "tv"] += 1
        else:
            kind = "INS" if dlen > 0 else "DEL"
            ins_del[kind] += 1
            lens[dlen] += 1
        types[kind] += 1
        zyg[("SNV" if dlen == 0 else "INDEL", "hom" if hom else "het")] += 1
    d["types"] = dict(types)
    d["difficulty_classes"] = dict(cls)
    d["ins_vs_del"] = dict(ins_del)
    d["indel_len_hist(signed; +ins -del)"] = {str(k): v for k, v in sorted(lens.items())}
    absl = Counter()
    for k, v in lens.items():
        absl[abs(k)] += v
    d["indel_abs_len_hist"] = {str(k): v for k, v in sorted(absl.items())}
    d["indel_abs_len_max"] = max(absl) if absl else 0
    d["titv"] = {**titv, "ratio": titv["ts"] / max(1, titv["tv"])}
    d["zygosity"] = {f"{a}_{b}": v for (a, b), v in zyg.items()}
    snv_het, snv_hom = zyg[("SNV", "het")], zyg[("SNV", "hom")]
    ind_het, ind_hom = zyg[("INDEL", "het")], zyg[("INDEL", "hom")]
    d["het_hom_ratio"] = {"SNV": snv_het / max(1, snv_hom), "INDEL": ind_het / max(1, ind_hom)}
    d["ref_allele_mismatch_vs_fasta"] = ref_mismatch
    pos = np.array(sorted(r["pos"] for r in recs))
    gaps = np.diff(pos)
    d["density_per_kb"] = len(recs) / (L / 1000)
    d["inter_variant_gap"] = {"median": float(np.median(gaps)), "mean": float(gaps.mean()),
                              "p5": float(np.percentile(gaps, 5)), "p95": float(np.percentile(gaps, 95))}
    d["clustering"] = {f"gap<={g}bp": float((gaps <= g).mean()) for g in (1, 5, 10, 20, 50, 100, 300)}
    d["duplicate_positions"] = int((gaps == 0).sum())
    # clusters: runs of variants each within 50bp of the next
    brk = np.flatnonzero(gaps > 50)
    sizes = np.diff(np.concatenate(([0], brk + 1, [len(pos)])))
    d["clusters_50bp"] = {"singletons": int((sizes == 1).sum()), "size2": int((sizes == 2).sum()),
                          "size3-5": int(((sizes >= 3) & (sizes <= 5)).sum()), "size>5": int((sizes > 5).sum()),
                          "max": int(sizes.max()), "variants_in_clusters>=2_frac": float(sizes[sizes >= 2].sum() / len(pos))}
    per_mb = np.bincount((pos - r_start1) // 1_000_000, minlength=(L + 999_999) // 1_000_000)
    d["variants_per_Mb"] = [int(x) for x in per_mb]
    S[label] = d


profile(truth, "truth")
profile([r for r in truth if r["synthetic"]], "truth_synthetic_subset")
profile([r for r in truth if not r["synthetic"]], "truth_background_subset")
profile(muts, "mutations")
S["truth"]["header"] = t_hdr
S["mutations"]["header"] = m_hdr

# ---------------- mutations vs truth ----------------
tkey = {(r["chrom"], r["pos"], r["ref"], r["alts"]): r for r in truth}
tpos = {}
for r in truth:
    tpos.setdefault((r["chrom"], r["pos"]), []).append(r)
exact = gt_same = pos_only = absent = 0
gt_diff = []
for m in muts:
    k = (m["chrom"], m["pos"], m["ref"], m["alts"])
    if k in tkey:
        exact += 1
        if tuple(sorted(a or 0 for a in tkey[k]["gt"])) == tuple(sorted(a or 0 for a in m["gt"])):
            gt_same += 1
        else:
            gt_diff.append((m["pos"], m["gt"], tkey[k]["gt"]))
    elif (m["chrom"], m["pos"]) in tpos:
        pos_only += 1
    else:
        absent += 1
mkey = {(r["chrom"], r["pos"], r["ref"], r["alts"]) for r in muts}
syn = [r for r in truth if r["synthetic"]]
syn_not_in_mut = [r for r in syn if (r["chrom"], r["pos"], r["ref"], r["alts"]) not in mkey]
S["mutations_vs_truth"] = {
    "mutations_records": len(muts), "exact_site+allele_in_truth": exact, "of_which_same_GT": gt_same,
    "GT_differs_count": len(gt_diff), "GT_differs_examples": [str(x) for x in gt_diff[:5]], "same_pos_different_allele": pos_only, "absent_from_truth": absent,
    "mutations_flagged_SYNTHETIC": sum(1 for m in muts if m["synthetic"]),
    "truth_SYNTHETIC_records": len(syn), "truth_SYNTHETIC_not_in_mutations": len(syn_not_in_mut),
    "truth_nonSYNTHETIC_records": len(truth) - len(syn),
    "mutations_frac_of_truth": len(muts) / len(truth),
    "mutations_frac_of_truth_SYNTHETIC": len(muts) / max(1, len(syn)),
    "target_alt_alleles(fp_per_target denominator)": sum(len(m["alts"]) for m in muts),
}
mpos = np.array(sorted(m["pos"] for m in muts))
S["mutations_vs_truth"]["mutation_spacing"] = {
    "median_gap": float(np.median(np.diff(mpos))), "min_gap": int(np.diff(mpos).min()),
    "per_Mb": [int(x) for x in np.bincount((mpos - r_start1) // 1_000_000, minlength=(L + 999_999) // 1_000_000)],
}
# nearest other-truth-variant distance for each mutation
allpos = np.array(sorted(r["pos"] for r in truth))
nn = []
for m in muts:
    i = np.searchsorted(allpos, m["pos"])
    cands = [abs(int(allpos[j]) - m["pos"]) for j in (i - 2, i - 1, i, i + 1, i + 2) if 0 <= j < len(allpos)]
    cands = [c for c in cands if c > 0]
    nn.append(min(cands) if cands else 10 ** 9)
nn = np.array(nn)
S["mutations_vs_truth"]["nearest_other_truth_variant"] = {
    "median": float(np.median(nn)), **{f"<={g}bp": float((nn <= g).mean()) for g in (5, 10, 20, 50, 100, 300)}}


# ---------------- interactions: evidence at each truth variant ----------------
def evidence(r):
    p0 = r["pos"] - 1 - OFF
    if not (0 <= p0 < L):
        return None
    gt_alleles = [a for a in r["gt"] if a]
    alt = r["alts"][(gt_alleles[0] - 1) if gt_alleles else 0]
    dlen = len(alt) - len(r["ref"])
    dp = int(depth_all[p0])
    e = {"pos": r["pos"], "cls": cls_of(r["ref"], alt, r["gt"]), "dlen": dlen,
         "hom": len(set(r["gt"])) == 1 and r["gt"][0] not in (0, None),
         "synthetic": r["synthetic"], "dp": dp, "dp40": int(depth_mq40[p0]), "dp60": int(depth_mq60[p0]),
         "mmq": float(mean_mapq[p0]), "soft": bool(SOFT[p0]), "hp": int(hp_len(p0 - 0)) if dlen else int(hp_map[p0])}
    if dlen == 0 and len(alt) == 1:
        counts = acgt[:, p0]
        tot = int(counts.sum())
        ac = int(counts[BASE_IDX[alt]]) if alt in BASE_IDX else 0
        e["alt_reads"] = ac
        e["vaf"] = ac / tot if tot else float("nan")
        e["bq20_dp"] = tot
    elif dlen != 0:
        # left-aligned anchor may differ from the aligner's placement: search +-(repeat span) for same type/len
        u, n, span_bp = str_context(p0)
        e["str_unit"], e["str_copies"], e["str_span"] = u, n, span_bp
        typ = "I" if dlen > 0 else "D"
        w = max(10, span_bp + 5)
        ac = 0
        for q in range(r["pos"] - w, r["pos"] + w + 1):
            ac += indel_ev.get((q, typ, abs(dlen)), 0)
        e["alt_reads"] = ac
        e["vaf"] = ac / dp if dp else float("nan")
    else:
        e["alt_reads"] = None
        e["vaf"] = float("nan")
    return e


E = [e for e in (evidence(r) for r in truth) if e]
with open(out_dir / "truth_evidence.pkl", "wb") as fh:
    pickle.dump(E, fh)


def grp(rows, name):
    if not rows:
        return {"n": 0}
    dp = np.array([x["dp"] for x in rows])
    dp40 = np.array([x["dp40"] for x in rows])
    dp60 = np.array([x["dp60"] for x in rows])
    mmq = np.array([x["mmq"] for x in rows])
    vaf = np.array([x["vaf"] for x in rows], dtype=float)
    ar = np.array([x["alt_reads"] if x["alt_reads"] is not None else -1 for x in rows])
    ok = ~np.isnan(vaf)
    out = {
        "n": len(rows),
        "depth": {"median": float(np.median(dp)), "p5": float(np.percentile(dp, 5)), "<10": float((dp < 10).mean()),
                  "<15": float((dp < 15).mean()), "<20": float((dp < 20).mean())},
        "depth_mq40<10": float((dp40 < 10).mean()),
        "depth_lost_mq40->mq60 median_frac": float(np.median(1 - dp60 / np.maximum(dp40, 1))),
        "depth_mq60<10": float((dp60 < 10).mean()),
        "mean_mapq": {"median": float(np.median(mmq)), "<40": float((mmq < 40).mean()), "<20": float((mmq < 20).mean())},
        "in_softmasked_repeat": float(np.mean([x["soft"] for x in rows])),
        "alt_reads": {"median": float(np.median(ar[ar >= 0])) if (ar >= 0).any() else None,
                      "==0": float((ar == 0).mean()), "<=1": float(((ar >= 0) & (ar <= 1)).mean()),
                      "<=2": float(((ar >= 0) & (ar <= 2)).mean()), "<=3": float(((ar >= 0) & (ar <= 3)).mean())},
        "vaf": {"median": float(np.median(vaf[ok])) if ok.any() else None,
                "p5": float(np.percentile(vaf[ok], 5)) if ok.any() else None,
                "p25": float(np.percentile(vaf[ok], 25)) if ok.any() else None,
                "p75": float(np.percentile(vaf[ok], 75)) if ok.any() else None,
                "<0.10": float((vaf[ok] < 0.10).mean()) if ok.any() else None,
                "<0.20": float((vaf[ok] < 0.20).mean()) if ok.any() else None,
                "<0.30": float((vaf[ok] < 0.30).mean()) if ok.any() else None},
    }
    if rows[0]["dlen"] != 0:
        hp = np.array([x["hp"] for x in rows])
        span = np.array([x["str_span"] for x in rows])
        out["homopolymer_len_after_anchor"] = {"median": float(np.median(hp)), ">=6": float((hp >= 6).mean()),
                                               ">=10": float((hp >= 10).mean()), ">=15": float((hp >= 15).mean())}
        out["in_tandem_repeat(>=2 copies)"] = float((span > 0).mean())
        out["STR_span>=10bp"] = float((span >= 10).mean())
        out["STR_span>=20bp"] = float((span >= 20).mean())
    return out


inter = {}
for subset_name, pred in (("all_truth", lambda x: True), ("synthetic_targets", lambda x: x["synthetic"]),
                          ("background", lambda x: not x["synthetic"])):
    block = {}
    for c in ("snp_het", "snp_hom", "indel_1bp", "indel_2_3bp", "indel_4_7bp", "indel_8bp"):
        block[c] = grp([x for x in E if x["cls"] == c and pred(x)], c)
    block["indel_het"] = grp([x for x in E if x["dlen"] != 0 and not x["hom"] and pred(x)], "ih")
    block["indel_hom"] = grp([x for x in E if x["dlen"] != 0 and x["hom"] and pred(x)], "ihom")
    inter[subset_name] = block
S["interactions"] = inter

# region-wide baselines for comparison
S["interactions"]["region_baseline"] = {
    "softmasked_frac": float(SOFT.mean()), "depth<10_frac": float((depth_all < 10).mean()),
    "mean_mapq<40_frac": float((mean_mapq < 40).mean()),
}

# VAF histogram for het / hom SNVs (all truth)
for label, hom in (("het", False), ("hom", True)):
    v = np.array([x["vaf"] for x in E if x["dlen"] == 0 and x["hom"] == hom and not np.isnan(x["vaf"])])
    hist, _ = np.histogram(v, bins=np.linspace(0, 1, 11))
    S["interactions"][f"snv_{label}_vaf_hist(0-1 by 0.1)"] = [int(h) for h in hist]

# ---------------- false-positive pressure: non-truth pileup candidates ----------------
truth_snv_pos = np.zeros(L, dtype=bool)
truth_any = np.zeros(L, dtype=bool)
for r in truth:
    p0 = r["pos"] - 1 - OFF
    if 0 <= p0 < L:
        truth_any[max(0, p0 - 1):p0 + len(r["ref"]) + 1] = True
        if len(r["ref"]) == 1:
            truth_snv_pos[p0] = True
ref_idx = np.full(L, -1, dtype=np.int8)
for b, i in BASE_IDX.items():
    ref_idx[codes == ord(b)] = i
tot = acgt.sum(axis=0)
ref_cnt = np.where(ref_idx >= 0, acgt[np.clip(ref_idx, 0, 3), np.arange(L)], 0)
masked = acgt.copy()
valid = ref_idx >= 0
masked[np.clip(ref_idx, 0, 3)[valid], np.arange(L)[valid]] = 0
top_alt = masked.max(axis=0)
alt_frac = np.divide(top_alt, tot, out=np.zeros(L), where=tot > 0)
cand = {}
for min_reads, min_frac in ((2, 0.10), (2, 0.20), (3, 0.20), (3, 0.25), (4, 0.25), (5, 0.30)):
    m = (top_alt >= min_reads) & (alt_frac >= min_frac) & valid
    cand[f"alt>={min_reads}&vaf>={min_frac}"] = {
        "sites": int(m.sum()), "at_truth_snv": int((m & truth_snv_pos).sum()),
        "not_near_truth": int((m & ~truth_any).sum()),
        "not_near_truth_in_softmasked": int((m & ~truth_any & SOFT).sum()),
        "not_near_truth_mean_mapq<40": int((m & ~truth_any & (mean_mapq < 40)).sum()),
        "not_near_truth_mean_mapq>=55": int((m & ~truth_any & (mean_mapq >= 55)).sum()),
    }
S["fp_pressure_snv_pileup(BQ>=20)"] = cand

# indel candidates from CIGARs not explained by truth
truth_indel_pos = sorted(r["pos"] for r in truth if any(len(a) != len(r["ref"]) for a in r["alts"]))
tip = np.array(truth_indel_pos)
by_site = Counter()
for (pos, typ, ln), c in indel_ev.items():
    if r_start1 <= pos <= r_end1:
        by_site[(pos, typ, ln)] = c
ic = {}
for min_reads in (2, 3, 4, 5, 8):
    keys = [(k, c) for k, c in by_site.items() if c >= min_reads]
    n_near = 0
    n_far = 0
    far_hp = Counter()
    far_len = Counter()
    for (pos, typ, ln), c in keys:
        i = np.searchsorted(tip, pos)
        dmin = min([abs(int(tip[j]) - pos) for j in (i - 1, i) if 0 <= j < len(tip)] or [10 ** 9])
        if dmin <= 30:
            n_near += 1
        else:
            n_far += 1
            h = hp_len(pos - 1 - OFF)
            far_hp["hp>=10" if h >= 10 else "hp6-9" if h >= 6 else "hp<6"] += 1
            far_len["1bp" if ln == 1 else "2-3bp" if ln <= 3 else "4-7bp" if ln <= 7 else "8+bp"] += 1
    ic[f"reads>={min_reads}"] = {"indel_alleles": len(keys), "within30bp_of_truth_indel": n_near,
                                "far_from_truth_indel": n_far, "far_by_homopolymer": dict(far_hp),
                                "far_by_len": dict(far_len)}
S["fp_pressure_indel_cigar(MAPQ>=20)"] = ic

(out_dir / "vcf_summary.json").write_text(json.dumps(S, indent=1, default=str))
print(json.dumps(S, indent=1, default=str))
