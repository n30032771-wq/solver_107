"""
TP-vs-FP feature comparison, FP clustering and an exact ADV2 re-score under post-hoc
QUAL thresholds for one scored run (validator classification rules).

usage: fp_features.py <work_dir> <analysis out_dir> <round_dir>
"""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pysam

work = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
round_dir = Path(sys.argv[3])

W = {"snp_hom": 0.02, "snp_het": 0.18, "indel_1bp": 0.40, "indel_2_3bp": 0.16, "indel_4_7bp": 0.10, "indel_8bp": 0.14}
happy = next(p for p in work.glob("happy_*.vcf.gz"))
n_targets = sum(len(r.alts or ()) for r in pysam.VariantFile(str(round_dir / "mutations.vcf.gz")))
arr = np.load(out_dir / "arrays.npz")
OFF = int(arr["off"])
depth_all = arr["depth_all"].astype(np.int32)
mean_mapq = arr["mean_mapq"]
med_depth = float(np.median(depth_all))


def gt_str(gt):
    return None if gt is None else "/".join("." if a is None else str(a) for a in gt)


def is_hom(s):
    parts = [p for p in str(s or "").replace("|", "/").split("/") if p != ""]
    return len(parts) >= 2 and all(p.isdigit() for p in parts) and len(set(parts)) == 1 and parts[0] != "0"


def rep_alt(alts, tg, qg):
    if len(alts) == 1:
        return alts[0]
    for g in (tg, qg):
        for tok in str(g or "").replace("|", "/").split("/"):
            if tok.isdigit() and 1 <= int(tok) <= len(alts):
                return alts[int(tok) - 1]
    return alts[0]


def vclass(ref, alt, tg, qg):
    """Validator rule: zygosity from the truth GT string when present (even './.'), else the call."""
    d = abs(len(ref) - len(alt))
    if d >= 8:
        return "indel_8bp"
    if d >= 4:
        return "indel_4_7bp"
    if d >= 2:
        return "indel_2_3bp"
    if d == 1:
        return "indel_1bp"
    return "snp_hom" if is_hom(tg or qg or "") else "snp_het"


qann = {}
for r in pysam.VariantFile(str(work / "output.vcf.gz")):
    s = r.samples[0]
    ad = s.get("AD")
    tot = sum(x or 0 for x in ad) if ad else 0
    qann.setdefault(r.pos, {
        "qual": r.qual or 0.0, "gq": s.get("GQ") or 0, "dp": s.get("DP") or 0,
        "vaf": (sum(x or 0 for x in ad[1:]) / tot) if tot else float("nan"),
        "alt": sum(x or 0 for x in ad[1:]) if ad else 0,
        "qd": r.info.get("QD"), "mq": r.info.get("MQ"), "fs": r.info.get("FS"), "sor": r.info.get("SOR"),
        "mqrs": r.info.get("MQRankSum"), "rprs": r.info.get("ReadPosRankSum"),
        "hom": is_hom(gt_str(s.get("GT"))), "nalt": len(r.alts or ()),
    })

calls = []   # every query decision
truth_rows = []  # every truth decision
for rec in pysam.VariantFile(str(happy)):
    t, q = rec.samples["TRUTH"], rec.samples["QUERY"]
    tg, qg = gt_str(t.get("GT")), gt_str(q.get("GT"))
    alts = list(rec.alts or ())
    if not alts:
        continue
    alt = rep_alt(alts, tg, qg)
    c = vclass(rec.ref, alt, tg, qg)
    qq = q.get("QQ")
    if t.get("BD") in ("TP", "FN"):
        truth_rows.append({"pos": rec.pos, "cls": c, "bd": t.get("BD"), "qq": qq if q.get("BD") == "TP" else None})
    if q.get("BD") in ("TP", "FP"):
        # class of the truth variant a TP call stands for: truth GT when it is on this record, else the call's GT
        has_tgt = any(ch.isdigit() for ch in (tg or ""))
        calls.append({"pos": rec.pos, "cls": c, "tp_cls": vclass(rec.ref, alt, tg if has_tgt else qg, qg),
                      "bd": q.get("BD"), "qq": qq, "bk": q.get("BK"),
                      "kind": "snp" if len(rec.ref) == len(alt) else "indel", "qhom": is_hom(qg)})


def adv2(counts):
    core = 0.0
    fp_tot = 0
    for k, w in W.items():
        tp, fn, fp = counts[k]["tp"], counts[k]["fn"], counts[k]["fp"]
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        core += w * (2 * p * r / (p + r) if p + r else 0)
        fp_tot += fp
    g = math.exp(-(fp_tot / n_targets) / 8)
    return 100 * (0.7 * core + 0.3 * g), core, g, fp_tot


def counts_at(t_snp, t_indel):
    """Re-score after dropping calls below a QUAL threshold.

    hap.py (vcfeval engine) often writes a truth TP and the query call that matched it on
    different records, so a truth row cannot be linked to "its" call. Each dropped query TP is
    therefore charged as one TP -> FN in the class of that call (1 call ~ 1 truth variant).
    """
    c = {k: {"tp": 0, "fn": 0, "fp": 0} for k in W}
    for r in truth_rows:
        c[r["cls"]]["tp" if r["bd"] == "TP" else "fn"] += 1
    for r in calls:
        thr = t_indel if r["kind"] == "indel" else t_snp
        keep = r["qq"] is None or r["qq"] >= thr
        if r["bd"] == "FP" and keep:
            c[r["cls"]]["fp"] += 1
        elif r["bd"] == "TP" and not keep and c[r["tp_cls"]]["tp"] > 0:
            c[r["tp_cls"]]["tp"] -= 1
            c[r["tp_cls"]]["fn"] += 1
    return c


base = adv2(counts_at(0, 0))
print(f"run: {work.name}   ADV2 {base[0]:.4f}  core {base[1]:.5f}  germline {base[2]:.5f}  FP {base[3]}  targets {n_targets}")
print("\n== post-hoc QUAL threshold (same threshold for SNP and INDEL, as --standard-min-confidence-threshold-for-calling does)")
print("   note: lower bound only meaningful above the scc the run was made with; re-genotyping effects are ignored")
for T in (0, 42, 50, 60, 70, 80, 100, 125, 150, 200, 300):
    s = adv2(counts_at(T, T))
    print(f"   QUAL>={T:4d}: ADV2 {s[0]:8.4f} ({s[0]-base[0]:+.4f})  core {70*s[1]:.3f}  germ {30*s[2]:.3f}  FP {s[3]}")
print("== hypothetical split thresholds (not available in HaplotypeCaller; shows where the loss comes from)")
for ts, ti in ((100, 42), (150, 42), (200, 42), (300, 42), (42, 100), (42, 150)):
    s = adv2(counts_at(ts, ti))
    print(f"   SNP QUAL>={ts:3d}, INDEL QUAL>={ti:3d}: ADV2 {s[0]:8.4f} ({s[0]-base[0]:+.4f})  FP {s[3]}")

# ---- feature lift TP vs FP
def feats(rows):
    out = []
    for r in rows:
        a = qann.get(r["pos"])
        if not a:
            continue
        p0 = r["pos"] - 1 - OFF
        out.append({**a, "pileup_dp": int(depth_all[p0]) if 0 <= p0 < len(depth_all) else 0,
                    "mmq": float(mean_mapq[p0]) if 0 <= p0 < len(mean_mapq) else 60.0, **r})
    return out


all_pos = np.array(sorted(c["pos"] for c in calls))


def n_within(pos, w):
    return int(np.searchsorted(all_pos, pos + w, "right") - np.searchsorted(all_pos, pos - w, "left")) - 1


TESTS = [
    ("INFO/MQ < 60", lambda a: a["mq"] is not None and a["mq"] < 59.99),
    ("INFO/MQ < 55", lambda a: a["mq"] is not None and a["mq"] < 55),
    ("INFO/MQ < 50", lambda a: a["mq"] is not None and a["mq"] < 50),
    ("pileup mean MAPQ < 55", lambda a: a["mmq"] < 55),
    ("QUAL < 100", lambda a: a["qual"] < 100),
    ("QUAL < 200", lambda a: a["qual"] < 200),
    ("QD < 5", lambda a: a["qd"] is not None and a["qd"] < 5),
    ("QD < 10", lambda a: a["qd"] is not None and a["qd"] < 10),
    ("GQ < 20", lambda a: a["gq"] < 20),
    ("GQ < 40", lambda a: a["gq"] < 40),
    ("caller DP < 10", lambda a: a["dp"] < 10),
    ("caller DP < 0.5x pileup depth", lambda a: a["pileup_dp"] > 0 and a["dp"] < 0.5 * a["pileup_dp"]),
    ("pileup depth > 1.5x median", lambda a: a["pileup_dp"] > 1.5 * med_depth),
    ("ALT reads <= 3", lambda a: a["alt"] <= 3),
    ("ALT reads <= 5", lambda a: a["alt"] <= 5),
    ("het call with VAF < 0.25", lambda a: (not a["hom"]) and a["vaf"] < 0.25),
    ("het call with VAF < 0.35", lambda a: (not a["hom"]) and a["vaf"] < 0.35),
    ("hom-alt call", lambda a: a["hom"]),
    ("FS > 20", lambda a: a["fs"] is not None and a["fs"] > 20),
    ("SOR > 3", lambda a: a["sor"] is not None and a["sor"] > 3),
    ("MQRankSum < -2.5", lambda a: a["mqrs"] is not None and a["mqrs"] < -2.5),
    ("ReadPosRankSum < -2.5", lambda a: a["rprs"] is not None and a["rprs"] < -2.5),
    (">=2 other calls within 50bp", lambda a: n_within(a["pos"], 50) >= 2),
    (">=3 other calls within 150bp", lambda a: n_within(a["pos"], 150) >= 3),
    ("multi-allelic record", lambda a: a["nalt"] > 1),
]
for kind in ("snp", "indel"):
    tp = feats([c for c in calls if c["kind"] == kind and c["bd"] == "TP"])
    fp = feats([c for c in calls if c["kind"] == kind and c["bd"] == "FP"])
    print(f"\n== {kind.upper()} calls: TP {len(tp)}  FP {len(fp)}   (share of each group having the property; "
          f"'FP cut : TP lost' if every such call vanished)")
    for name, fn in TESTS:
        a = sum(1 for x in tp if fn(x))
        b = sum(1 for x in fp if fn(x))
        lift = (b / max(1, len(fp))) / max(a / max(1, len(tp)), 1e-9)
        print(f"   {name:32s} TP {a / max(1, len(tp)):7.2%}  FP {b / max(1, len(fp)):7.2%}   lift {lift:6.1f}x   {b:4d} : {a:5d}")

# ---- FP spatial structure
fp_pos = np.array(sorted(c["pos"] for c in calls if c["bd"] == "FP"))
if len(fp_pos) > 1:
    gaps = np.diff(fp_pos)
    near = np.zeros(len(fp_pos), bool)
    near[1:] |= gaps <= 300
    near[:-1] |= gaps <= 300
    win = 100_000
    per_win = np.bincount((fp_pos - OFF) // win, minlength=len(depth_all) // win + 1)
    order = np.argsort(-per_win)
    print(f"\n== FP spatial structure: {len(fp_pos)} FP; {near.mean():.1%} have another FP within 300bp; "
          f"median per 100kb window {np.median(per_win):.0f}, max {per_win.max()}")
    print(f"   top 10 windows hold {per_win[order[:10]].sum()} FP ({per_win[order[:10]].sum()/len(fp_pos):.1%}): "
          + ", ".join(f"{OFF + i * win + 1}:{per_win[i]}" for i in order[:10]))
    cum = np.cumsum(np.sort(per_win)[::-1]) / len(fp_pos)
    print(f"   windows needed for 25% / 50% of FP: {int(np.searchsorted(cum, 0.25) + 1)} / {int(np.searchsorted(cum, 0.5) + 1)} of {len(per_win)}")
print("\n== FP by (kind, called zygosity, hap.py BK)")
for k, v in sorted(Counter((c["kind"], "hom" if c["qhom"] else "het", c["bk"]) for c in calls if c["bd"] == "FP").items()):
    print(f"   {k}: {v}")
