"""
Break a scored hap.py run down by ADV2 difficulty class and explain the FP / FN.

usage: happy_breakdown.py <work_dir with happy_*.vcf.gz + output.vcf.gz> <analysis out_dir> <round_dir> <ref.fa>
"""

import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pysam

work = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
round_dir = Path(sys.argv[3])
ref_path = sys.argv[4]

W = {"snp_hom": 0.02, "snp_het": 0.18, "indel_1bp": 0.40, "indel_2_3bp": 0.16, "indel_4_7bp": 0.10, "indel_8bp": 0.14}
happy = next(p for p in work.glob("happy_*.vcf.gz"))
query = work / "output.vcf.gz"
n_targets = sum(len(r.alts or ()) for r in pysam.VariantFile(str(round_dir / "mutations.vcf.gz")))
fa = pysam.FastaFile(ref_path)

arr = np.load(out_dir / "arrays.npz")
OFF = int(arr["off"])
depth_all = arr["depth_all"]
mean_mapq = arr["mean_mapq"]
with open(out_dir / "truth_evidence.pkl", "rb") as fh:
    EV = {e["pos"]: e for e in pickle.load(fh)}


def is_hom(gt):
    p = [x for x in gt if x is not None]
    return len(p) >= 2 and len(set(p)) == 1 and p[0] != 0


def rep_alt(alts, tgt, qgt):
    if len(alts) == 1:
        return alts[0]
    for gt in (tgt, qgt):
        for a in gt or ():
            if a and 1 <= a <= len(alts):
                return alts[a - 1]
    return alts[0]


def cls(ref, alt, tgt, qgt):
    d = abs(len(ref) - len(alt))
    if d >= 8:
        return "indel_8bp"
    if d >= 4:
        return "indel_4_7bp"
    if d >= 2:
        return "indel_2_3bp"
    if d == 1:
        return "indel_1bp"
    # Validator rule (utils/scoring.py classify_variant_difficulty): zygosity comes from the TRUTH
    # genotype string whenever one exists -- including "." on a pure FP record -- so every SNP FP
    # that has no hom-alt truth genotype is charged to snp_het, even when the call itself is 1/1.
    gt = tgt if tgt is not None else qgt
    return "snp_hom" if (gt and is_hom(gt)) else "snp_het"


def hp_after(pos1):
    s = fa.fetch(rec_chrom, pos1, pos1 + 60).upper()
    if not s:
        return 0
    n = 1
    while n < len(s) and s[n] == s[0]:
        n += 1
    return n


def str_span(pos1):
    s = fa.fetch(rec_chrom, pos1, pos1 + 120).upper()
    best = 0
    for u in range(1, 7):
        unit = s[:u]
        n = 1
        while s[n * u:(n + 1) * u] == unit:
            n += 1
        if n >= 2:
            best = max(best, n * u)
    return best


# query annotations keyed by position
qann = {}
qv = pysam.VariantFile(str(query))
for r in qv:
    s = r.samples[0]
    ad = s.get("AD")
    dp = s.get("DP")
    qann.setdefault(r.pos, []).append({
        "qual": r.qual, "gq": s.get("GQ"), "dp": dp, "ad": ad, "gt": s.get("GT"),
        "qd": r.info.get("QD"), "fs": r.info.get("FS"), "mq": r.info.get("MQ"), "sor": r.info.get("SOR"),
        "mqrs": r.info.get("MQRankSum"), "rprs": r.info.get("ReadPosRankSum"), "nalt": len(r.alts or ()),
        "ref": r.ref, "alts": r.alts,
    })
qv.close()

counts = {k: Counter() for k in W}
FP = []
FN = []
bk_fp = Counter()
bk_fn = Counter()
vf = pysam.VariantFile(str(happy))
rec_chrom = None
for rec in vf:
    rec_chrom = rec.chrom
    t = rec.samples["TRUTH"]
    q = rec.samples["QUERY"]
    tgt, qgt = t.get("GT"), q.get("GT")
    alt = rep_alt(list(rec.alts or ()), tgt, qgt)
    if alt is None:
        continue
    c = cls(rec.ref, alt, tgt, qgt)
    if t.get("BD") == "TP":
        counts[c]["tp"] += 1
    if t.get("BD") == "FN":
        counts[c]["fn"] += 1
        bk_fn[(c, t.get("BK"))] += 1
        FN.append({"pos": rec.pos, "cls": c, "bk": t.get("BK"), "hom": is_hom(tgt), "dlen": len(alt) - len(rec.ref),
                   "q_bd": q.get("BD"), "q_gt": qgt})
    if q.get("BD") == "FP":
        counts[c]["fp"] += 1
        bk_fp[(c, q.get("BK"))] += 1
        FP.append({"pos": rec.pos, "cls": c, "bk": q.get("BK"), "hom": is_hom(qgt), "dlen": len(alt) - len(rec.ref),
                   "t_bd": t.get("BD"), "qq": q.get("QQ"), "ref": rec.ref, "alt": alt})
vf.close()

print(f"work_dir: {work}")
print(f"targets (mutations ALT alleles): {n_targets}")
core_acc = 0.0
tot_fp = 0
rows = {}
for k, w in W.items():
    tp, fn, fp = counts[k]["tp"], counts[k]["fn"], counts[k]["fp"]
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    core_acc += w * f1
    tot_fp += fp
    rows[k] = (tp, fn, fp, p, r, f1)
germ = math.exp(-(tot_fp / n_targets) / 8)
score = 100 * (0.7 * core_acc + 0.3 * germ)
print(f"\n{'class':12s} {'w':>5s} {'TP':>6s} {'FN':>5s} {'FP':>5s} {'prec':>7s} {'recall':>7s} {'F1':>7s} {'pts lost in core':>17s} {'pts/FN':>8s} {'pts/FP(core)':>12s}")
for k, w in W.items():
    tp, fn, fp, p, r, f1 = rows[k]
    lost = 70 * w * (1 - f1)
    # marginal: dF1/dFN = dF1/dFP = -2TP/(2TP+FP+FN)^2 (FN fixed -> TP conversions gain a bit more)
    den = (2 * tp + fp + fn)
    d_fp = 70 * w * 2 * tp / den ** 2
    d_fn = 70 * w * (2 * (den) - 2 * tp * 1) / den ** 2  # converting one FN into a TP
    print(f"{k:12s} {w:5.2f} {tp:6d} {fn:5d} {fp:5d} {p:7.4f} {r:7.4f} {f1:7.4f} {lost:17.3f} {d_fn:8.4f} {d_fp:12.4f}")
print(f"\ncore = {core_acc:.6f}  -> 70*core = {70 * core_acc:.3f} (lost {70 * (1 - core_acc):.3f})")
print(f"FP total = {tot_fp}; fp_per_target = {tot_fp / n_targets:.4f}; germline = {germ:.6f} -> 30*germline = {30 * germ:.3f} (lost {30 * (1 - germ):.3f})")
print(f"ADV2 (recomputed) = {score:.4f}")
print(f"marginal germline cost of one more FP = {30 * germ / (8 * n_targets):.5f} pts")

print("\n== FP by class x hap.py BK (am=allele match/genotype mismatch, lm=local match, .=no match)")
for (c, bk), n in sorted(bk_fp.items()):
    print(f"   {c:12s} BK={bk}: {n}")
print("== FN by class x BK")
for (c, bk), n in sorted(bk_fn.items()):
    print(f"   {c:12s} BK={bk}: {n}")

# ---- FP anatomy
def ann_for(fp):
    cands = qann.get(fp["pos"], [])
    return cands[0] if cands else None


def summarize_fp(rows, title):
    if not rows:
        print(f"\n-- {title}: 0")
        return
    A = [(f, ann_for(f)) for f in rows]
    have = [(f, a) for f, a in A if a]
    qual = np.array([a["qual"] or 0 for _, a in have])
    qd = np.array([a["qd"] if a["qd"] is not None else np.nan for _, a in have])
    gq = np.array([a["gq"] or 0 for _, a in have])
    dp = np.array([a["dp"] or 0 for _, a in have])
    vaf = []
    altc = []
    for _, a in have:
        ad = a["ad"]
        if ad and sum(x or 0 for x in ad) > 0:
            vaf.append(sum(x or 0 for x in ad[1:]) / sum(x or 0 for x in ad))
            altc.append(sum(x or 0 for x in ad[1:]))
    vaf = np.array(vaf)
    altc = np.array(altc)
    mq = np.array([a["mq"] if a["mq"] is not None else np.nan for _, a in have])
    fs = np.array([a["fs"] if a["fs"] is not None else np.nan for _, a in have])
    sor = np.array([a["sor"] if a["sor"] is not None else np.nan for _, a in have])
    hom = np.mean([f["hom"] for f in rows])
    p0 = np.array([f["pos"] - 1 - OFF for f in rows])
    p0 = p0[(p0 >= 0) & (p0 < len(depth_all))]
    mm = mean_mapq[p0]
    dpa = depth_all[p0]
    print(f"\n-- {title}: n={len(rows)} (joined to query record: {len(have)})  called hom-alt: {hom:.2%}")
    def q(a):
        a = a[~np.isnan(a)] if a.dtype.kind == "f" else a
        return "n/a" if not len(a) else f"p10={np.percentile(a,10):.1f} p25={np.percentile(a,25):.1f} med={np.median(a):.1f} p75={np.percentile(a,75):.1f} p90={np.percentile(a,90):.1f}"
    print(f"   QUAL : {q(qual)}   | <50:{(qual<50).mean():.2%} <100:{(qual<100).mean():.2%} <200:{(qual<200).mean():.2%} <400:{(qual<400).mean():.2%}")
    print(f"   QD   : {q(qd)}   | <2:{np.nanmean(qd<2):.2%} <5:{np.nanmean(qd<5):.2%} <10:{np.nanmean(qd<10):.2%}")
    print(f"   GQ   : {q(gq)}   | <20:{(gq<20).mean():.2%} <40:{(gq<40).mean():.2%} <60:{(gq<60).mean():.2%}")
    print(f"   DP(caller): {q(dp)} | <10:{(dp<10).mean():.2%} >45:{(dp>45).mean():.2%}")
    if len(vaf):
        print(f"   ALT reads : {q(altc)} | <=3:{(altc<=3).mean():.2%} <=5:{(altc<=5).mean():.2%}")
        print(f"   VAF(AD)   : {q(vaf*100)} | <20%:{(vaf<0.2).mean():.2%} <30%:{(vaf<0.3).mean():.2%} >85%:{(vaf>0.85).mean():.2%}")
    print(f"   MQ(INFO)  : {q(mq)} | <50:{np.nanmean(mq<50):.2%} <58:{np.nanmean(mq<58):.2%}")
    print(f"   FS: {q(fs)} | >20:{np.nanmean(fs>20):.2%}   SOR: {q(sor)} | >3:{np.nanmean(sor>3):.2%}")
    print(f"   pileup depth at site: {q(dpa.astype(float))} | <15:{(dpa<15).mean():.2%};  mean MAPQ<55:{(mm<55).mean():.2%} <40:{(mm<40).mean():.2%}")
    if rows[0]["dlen"] != 0 or "indel" in rows[0]["cls"]:
        hp = np.array([hp_after(f["pos"]) for f in rows])
        sp = np.array([str_span(f["pos"]) for f in rows])
        ins = np.mean([f["dlen"] > 0 for f in rows])
        print(f"   context: homopolymer>=6:{(hp>=6).mean():.2%} >=10:{(hp>=10).mean():.2%} >=15:{(hp>=15).mean():.2%}; STR span>=10bp:{(sp>=10).mean():.2%} >=20bp:{(sp>=20).mean():.2%}; insertions:{ins:.2%}")
    multi = np.mean([a["nalt"] > 1 for _, a in have]) if have else 0
    print(f"   multi-allelic query record: {multi:.2%};  hap.py BK: {dict(Counter(f['bk'] for f in rows))}")


for c in W:
    summarize_fp([f for f in FP if f["cls"] == c], f"FP {c}")

# ---- TP reference distribution of QUAL / QD for threshold reasoning
tp_pos = defaultdict(list)
vf = pysam.VariantFile(str(happy))
for rec in vf:
    q = rec.samples["QUERY"]
    if q.get("BD") == "TP":
        alt = rep_alt(list(rec.alts or ()), rec.samples["TRUTH"].get("GT"), q.get("GT"))
        tp_pos["snp" if len(alt) == len(rec.ref) else "indel"].append(rec.pos)
    elif q.get("BD") == "FP":
        alt = rep_alt(list(rec.alts or ()), None, q.get("GT"))
        tp_pos["fp_snp" if len(alt) == len(rec.ref) else "fp_indel"].append(rec.pos)
vf.close()
print("\n== QUAL threshold sweep on this callset (calls removed if QUAL < T; joined on POS)")
print(f"{'T':>5s} {'SNP TP lost':>12s} {'SNP FP cut':>11s} {'INDEL TP lost':>14s} {'INDEL FP cut':>13s}")
def quals(key):
    return np.array([(qann[p][0]["qual"] or 0) for p in tp_pos[key] if p in qann])
qs, qi, qfs, qfi = quals("snp"), quals("indel"), quals("fp_snp"), quals("fp_indel")
for T in (30, 42, 50, 60, 80, 100, 150, 200, 300):
    print(f"{T:5d} {int((qs<T).sum()):12d} {int((qfs<T).sum()):11d} {int((qi<T).sum()):14d} {int((qfi<T).sum()):13d}")
print(f"   joined: TP snp {len(qs)} / indel {len(qi)}; FP snp {len(qfs)} / indel {len(qfi)}; min QUAL in callset = {min(a['qual'] for v in qann.values() for a in v):.1f}")

# ---- FN anatomy using pileup evidence
print("\n== FN anatomy (pileup evidence at the truth site)")
for c in W:
    rows_ = [f for f in FN if f["cls"] == c]
    if not rows_:
        print(f"-- FN {c}: 0")
        continue
    ev = [EV.get(f["pos"]) for f in rows_]
    ev = [e for e in ev if e]
    ar = np.array([e["alt_reads"] if e["alt_reads"] is not None else -1 for e in ev])
    dp = np.array([e["dp"] for e in ev])
    vaf = np.array([e["vaf"] for e in ev], dtype=float)
    mm = np.array([e["mmq"] for e in ev])
    line = (f"-- FN {c}: n={len(rows_)} hom:{np.mean([f['hom'] for f in rows_]):.2%} | depth med={np.median(dp):.0f} <15:{(dp<15).mean():.2%} "
            f"| alt reads med={np.median(ar[ar>=0]) if (ar>=0).any() else float('nan'):.0f} ==0:{(ar==0).mean():.2%} <=2:{((ar>=0)&(ar<=2)).mean():.2%} "
            f"| VAF med={np.nanmedian(vaf):.2f} <0.2:{np.nanmean(vaf<0.2):.2%} | meanMAPQ<55:{(mm<55).mean():.2%} "
            f"| BK:{dict(Counter(f['bk'] for f in rows_))} | query BD at same record:{dict(Counter(str(f['q_bd']) for f in rows_))}")
    if c.startswith("indel"):
        hp = np.array([e["hp"] for e in ev])
        sp = np.array([e["str_span"] for e in ev])
        line += f" | homopolymer>=10:{(hp>=10).mean():.2%} STR>=20bp:{(sp>=20).mean():.2%} ins:{np.mean([f['dlen']>0 for f in rows_]):.2%}"
    print(line)

json.dump({"counts": {k: dict(v) for k, v in counts.items()}, "score": score, "core": core_acc, "germline": germ,
           "fp_total": tot_fp, "targets": n_targets}, open(work.name + "_breakdown.json", "w"), indent=1)
