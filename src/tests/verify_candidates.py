"""
Check that the vectorised ``get_candidated_positions`` returns exactly what the
original per-base loops return.

    python verify_candidates.py BAM chr:start-end [--sums]

``BAM`` is a MAPQ/MRPAS-filtered BAM (what the pipeline feeds the function).
The original implementation is loaded from the pre-change snapshot under
``bak_second_step/tree``; both run on the same reads for each parameter pair
and the returned position sets are compared. ``--sums`` also compares every
per-position likelihood sum bit for bit (slow: runs the old passes once more).
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import test_connect  # noqa: F401  (puts the package on sys.path)
import test_method as new
from gatk_hc.bam_io import load_detached_reads

HERE = Path(__file__).resolve().parent
PARAMS = ((30, 2e-07), (20, 5e-09), (30, 0.01), (10, 0.001), (0, 0.001))


def _load_original():
    path = HERE / "bak_second_step" / "tree" / "tests" / "test_method.py"
    spec = importlib.util.spec_from_file_location("test_method_original", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _compare_sums(old, reads, reference_path, region, mbq) -> bool:
    """Bit-for-bit comparison of the pass-1 set and the pass-2 sums."""
    import numpy as np
    import pysam

    region_start = int(region["start"]) - 1
    with pysam.FastaFile(str(reference_path)) as fasta:
        reference = fasta.fetch(region["chr"], region_start, int(region["end"]))
    n_reads = len(reads)
    n_workers = max(1, min(new.os.cpu_count() or 4, 16))
    chunk = max(5_000, n_reads // (n_workers * 4) or 5_000)
    ranges = [(s, min(s + chunk, n_reads)) for s in range(0, n_reads, chunk)]

    for mod in (old, new):
        mod._W_READS, mod._W_REF, mod._W_REF_START, mod._W_MBQ = (
            reads, reference, region_start, int(mbq),
        )
    new._W_REF_FOLD = np.frombuffer(reference.encode("latin-1"), dtype=np.uint8) | 0x20

    old_alt = set()
    for part in old._run_pool(old._pass1_chunk, ranges, n_workers):
        old_alt.update(part)
    mask = np.zeros(len(reference), dtype=bool)
    for part in new._run_pool(new._pass1_chunk_fast, ranges, n_workers):
        mask[part] = True
    new_alt = set((np.flatnonzero(mask) + region_start).tolist())
    ok = old_alt == new_alt
    print(f"    pass 1 alt positions: {len(old_alt)} vs {len(new_alt)}  {'same' if ok else 'DIFF'}")

    old._W_ALT, old._W_ALT_LO, old._W_ALT_HI = old_alt, min(old_alt), max(old_alt)
    new._W_ALT_MASK, new._W_ALT_LO, new._W_ALT_HI = mask, min(old_alt), max(old_alt)

    merged, old_real = {}, set()
    for local_acc, local_real in old._run_pool(old._pass2_chunk, ranges, n_workers):
        old_real.update(local_real)
        for pos0, vals in local_acc.items():
            dest = merged.get(pos0)
            if dest is None:
                merged[pos0] = vals
            else:
                for k in range(4):
                    dest[k] += vals[k]

    size = len(reference)
    acc = [np.zeros(size) for _ in range(3)]
    cnt = np.zeros(size, dtype=np.int64)
    real = np.zeros(size, dtype=bool)
    for idx, s0, s1, s2, count, real_alt in new._run_pool(new._pass2_chunk_fast, ranges, n_workers):
        acc[0][idx] += s0
        acc[1][idx] += s1
        acc[2][idx] += s2
        cnt[idx] += count
        real[real_alt] = True

    new_real = set((np.flatnonzero(real) + region_start).tolist())
    same_real = old_real == new_real
    covered = set((np.flatnonzero(cnt) + region_start).tolist())
    same_keys = covered == set(merged)
    bad = 0
    for pos0, vals in merged.items():
        i = pos0 - region_start
        # == on floats: identical bits (no NaN arises here; -0.0 cannot occur).
        if not (
            float(acc[0][i]) == vals[0]
            and float(acc[1][i]) == vals[1]
            and float(acc[2][i]) == vals[2]
            and int(cnt[i]) == vals[3]
        ):
            bad += 1
    print(
        f"    pass 2 mbq={mbq}: positions {len(merged)} keys {'same' if same_keys else 'DIFF'}, "
        f"real-alt {len(old_real)} {'same' if same_real else 'DIFF'}, "
        f"sums differing: {bad}"
    )
    return ok and same_real and same_keys and bad == 0


def main(argv) -> int:
    bam, interval = argv[0], argv[1]
    chrom, span = interval.split(":")
    lo, hi = span.split("-")
    region = {"chr": chrom, "start": int(lo), "end": int(hi)}
    reference = f"/home/trong/PC/SN_107_test/datasets/reference/{chrom}/{chrom}.fa"

    old = _load_original()
    reads = load_detached_reads(bam)
    print(f"{bam}: {len(reads)} reads, region {interval}")

    failures = 0
    for mbq, het in PARAMS:
        t0 = time.perf_counter()
        expect = old.get_candidated_positions(reads, reference, region, mbq, het)
        t1 = time.perf_counter()
        got = new.get_candidated_positions(reads, reference, region, mbq, het)
        t2 = time.perf_counter()
        same = expect == got
        failures += not same
        print(
            f"  mbq={mbq:2d} het={het:<7g} original {t1 - t0:6.2f}s  vectorised {t2 - t1:6.2f}s  "
            f"positions {len(expect)} vs {len(got)}  {'same' if same else 'DIFF'}"
        )
    if "--sums" in argv:
        for mbq in (30, 20):
            failures += not _compare_sums(old, reads, reference, region, mbq)
    print("RESULT:", "all identical" if not failures else f"{failures} mismatch(es)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
