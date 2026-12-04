"""Compare two bench.py result fingerprints field by field. Exit 1 on any diff.

Floats are compared by exact bit pattern via float.hex(): stricter than ``==``
for ordinary values and, unlike ``==``, treats NaN as equal to NaN (the ref
haplotype of every region has score NaN).
"""

import pickle
import sys


def norm(x):
    if isinstance(x, float):
        return ("f", x.hex())
    if isinstance(x, (list, tuple)):
        return type(x)(norm(v) for v in x)
    return x


a = pickle.load(open(sys.argv[1], "rb"))
b = pickle.load(open(sys.argv[2], "rb"))
fa = {k: norm(v) for k, v in a["fingerprint"].items()}
fb = {k: norm(v) for k, v in b["fingerprint"].items()}

ok = True
for key in sorted(set(fa) | set(fb)):
    same = key in fa and key in fb and fa[key] == fb[key]
    ok &= same
    detail = ""
    va, vb = fa.get(key), fb.get(key)
    if isinstance(va, list):
        detail = f"(len {len(va)} vs {len(vb) if isinstance(vb, list) else '?'})"
        if not same and isinstance(vb, list):
            for i, (x, y) in enumerate(zip(va, vb)):
                if x != y:
                    detail += f" first diff at index {i}:\n      A={str(x)[:300]}\n      B={str(y)[:300]}"
                    break
    elif isinstance(va, str) and len(va) < 80:
        detail = f"({va[:12]}.. vs {str(vb)[:12]}..)"
    print(f"{'IDENTICAL' if same else 'DIFFERENT':<10s} {key} {detail}")

if fa.get("stdout") != fb.get("stdout"):
    print("--- stdout A ---\n" + fa["stdout"] + "--- stdout B ---\n" + fb["stdout"])

raw = a["fingerprint"]
n_events = sum(len(r) for r in raw["haplotype_events_per_region"])
n_haps = sum(len(r) for r in raw["assembly.haplotypes_per_region"])
print(f"\nscale: {len(raw['active_regions'])} regions, {n_haps} haplotypes, {n_events} filtered events, "
      f"{len(raw['removed_events'])} removed events")
for tag, r in (("A", a), ("B", b)):
    m = r["meta"]
    print(f"{tag}: total {m['total_s']:.2f}s  workers={m['resolved_workers']}  java_wall={m['java_wall_s']:.2f}s")
print("RESULT:", "ALL IDENTICAL" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
