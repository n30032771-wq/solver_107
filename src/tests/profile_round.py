"""
Stage timer + output fingerprint for one ``new_test`` round.

Does not change what the pipeline computes: every wrapped function is called
with the caller's arguments and its return value is passed through untouched.

    python profile_round.py [round_id] [--region chr12:1-2] [--tag NAME]

Writes ``profile_out/<tag>.json`` holding stage timings and SHA-256 digests of
everything ``second_step`` returns, so two runs can be diffed with
``python profile_round.py --diff A B``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import sys
import os
import time
from collections import defaultdict
from pathlib import Path

OUT_DIR = Path(
    os.environ.get("PROFILE_OUT") or Path(__file__).resolve().parent / "profile_out"
)

_TIMES: dict = defaultdict(float)
_CALLS: dict = defaultdict(int)
_DIGEST: dict = {}
_ORDER: list = []


def _timed(label: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            if label not in _TIMES:
                _ORDER.append(label)
            _TIMES[label] += time.perf_counter() - t0
            _CALLS[label] += 1

    return wrapper


def _sha(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def _file_sha(path) -> str:
    if path is None or not Path(path).is_file():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _install(nt) -> None:
    import gatk_hc.haplotypes as hp

    for name in (
        "filter_reads_by_mapq_and_mrpas",
        "load_detached_reads",
        "get_candidated_positions",
        "calculate_active_probability",
        "rebuild_candidated_positions",
        "clip_reads_by_soft_clipped_bases",
        "start_clip_bam",
        "load_clipped_reads",
        "get_region_cnt",
        "get_quality_of_act_prob",
        "get_region_and_padding",
        "contig_length_from_fasta",
        "cut_assembly_regions",
        "from_AssembledHaplotype_to_TrimmedHaplotype",
        "_events_from_trimmed_haplotypes",
        "events_filtering_in_region",
    ):
        if hasattr(nt, name):
            setattr(nt, name, _timed(name, getattr(nt, name)))

    for name in (
        "get_read_ids_per_region",
        "_write_reads_bam",
        "_parse_haplotype_tsv_by_region",
        "_remap_tsv_region_index",
    ):
        if hasattr(hp, name):
            setattr(hp, name, _timed(f"  hap.{name}", getattr(hp, name)))

    # Fingerprint the assembly result as second_step receives it.
    raw_check = nt._check_haplotypes_per_region

    def check_haps(*args, **kwargs):
        save_dir = os.environ.get("PROFILE_SAVE_INPUTS")
        if save_dir:
            # Keep this stage's inputs so it can be re-timed on its own.
            import pickle
            import shutil

            dst = Path(save_dir)
            dst.mkdir(parents=True, exist_ok=True)
            bam = kwargs.get("bam_path")
            if bam is not None:
                shutil.copy2(bam, dst / "clipped.bam")
                for side in (Path(str(bam) + ".bai"), Path(bam).with_suffix(".bai")):
                    if side.is_file():
                        shutil.copy2(side, dst / "clipped.bam.bai")
            with open(dst / "assembly_kwargs.pkl", "wb") as fh:
                pickle.dump(
                    {k: v for k, v in kwargs.items() if k not in ("reads", "bam_path")}, fh
                )
        res = raw_check(*args, **kwargs)
        regions = kwargs.get("active_regions")
        _DIGEST["active_regions"] = _sha([repr(r) for r in regions])
        _DIGEST["n_active_regions"] = len(regions)
        _DIGEST["haplotypes_per_region"] = _sha(
            [[repr(h) for h in hs] for hs in res.haplotypes_per_region]
        )
        _DIGEST["n_haplotypes"] = res.n_haplotypes
        _DIGEST["read_ids_per_region"] = _sha(
            [list(map(int, ids)) for ids in res.read_ids_per_region]
        )
        _DIGEST["n_read_ids"] = sum(len(i) for i in res.read_ids_per_region)
        _DIGEST["haplotypes_tsv"] = _file_sha(res.haplotypes_tsv)
        _DIGEST["events_tsv"] = _file_sha(res.events_tsv)
        return res

    nt._check_haplotypes_per_region = _timed("_check_haplotypes_per_region", check_haps)

    raw_activity = nt.calculate_active_probability

    def activity(*args, **kwargs):
        save_dir = os.environ.get("PROFILE_SAVE_INPUTS")
        if save_dir:
            import pickle
            import shutil

            dst = Path(save_dir)
            dst.mkdir(parents=True, exist_ok=True)
            bam = Path(kwargs["bam_path"])
            shutil.copy2(bam, dst / "filtered.bam")
            shutil.copy2(str(bam) + ".bai", dst / "filtered.bam.bai")
            with open(dst / "activity_kwargs.pkl", "wb") as fh:
                pickle.dump({k: v for k, v in kwargs.items() if k != "bam_path"}, fh)
        return raw_activity(*args, **kwargs)

    nt.calculate_active_probability = activity

    tv = nt.TruthVariant
    for name in (
        "__init__",
        "check_start_positions",
        "check_positions",
        "check_truth_event",
    ):
        setattr(tv, name, _timed(f"truth.{name}", getattr(tv, name)))

    # First thing run on second_step's return value: fingerprint it here.
    raw_vs_truth = tv.check_haplotype_events_vs_truth

    def vs_truth(self, haplotype_events_per_region, focus_regions=None):
        _DIGEST["haplotype_events_per_region"] = _sha(
            [
                [(int(hi), [(int(s), repr(e)) for s, e in emap.items()])
                 for hi, emap in region_maps.items()]
                for region_maps in haplotype_events_per_region
            ]
        )
        _DIGEST["n_event_entries"] = sum(len(m) for m in haplotype_events_per_region)
        return raw_vs_truth(self, haplotype_events_per_region, focus_regions)

    tv.check_haplotype_events_vs_truth = _timed(
        "truth.check_haplotype_events_vs_truth", vs_truth
    )


class _Tee:
    """Mirror stdout into a list so the printed report can be diffed too."""

    def __init__(self, stream):
        self.stream = stream
        self.lines: list = []
        self._buf = ""

    def write(self, text):
        self.stream.write(text)
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.lines.append(line)

    def flush(self):
        self.stream.flush()


def _diff(tag_a: str, tag_b: str) -> int:
    a = json.loads((OUT_DIR / f"{tag_a}.json").read_text())
    b = json.loads((OUT_DIR / f"{tag_b}.json").read_text())
    bad = 0
    for key in sorted(set(a["digest"]) | set(b["digest"])):
        va, vb = a["digest"].get(key), b["digest"].get(key)
        ok = va == vb
        bad += not ok
        print(f"{'same' if ok else 'DIFF':4s}  {key:30s} {va}  {vb}")

    def stable(lines):
        return [
            ln for ln in lines
            if not ln.startswith(("time:", "cleaned ", "Requested ", "[profile]"))
        ]

    la, lb = stable(a["stdout"]), stable(b["stdout"])
    ok = la == lb
    bad += not ok
    print(f"{'same' if ok else 'DIFF':4s}  printed report ({len(la)} / {len(lb)} lines)")
    if not ok:
        for x, y in zip(la, lb):
            if x != y:
                print(f"   A: {x}\n   B: {y}")
    print(f"\n{'stage':46s} {tag_a:>10s} {tag_b:>10s}")
    for label in a["order"] + [k for k in b["order"] if k not in a["order"]]:
        ta, tb = a["times"].get(label), b["times"].get(label)
        fa = f"{ta:10.2f}" if ta is not None else f"{'-':>10s}"
        fb = f"{tb:10.2f}" if tb is not None else f"{'-':>10s}"
        print(f"{label:46s} {fa} {fb}")
    print(f"{'TOTAL wall':46s} {a['total']:10.2f} {b['total']:10.2f}")
    return 1 if bad else 0


def main(argv) -> int:
    if argv and argv[0] == "--diff":
        return _diff(argv[1], argv[2])

    round_id = "round_180cf0d68bb83a79_86.80"
    region_override = None
    tag = "run"
    it = iter(argv)
    for arg in it:
        if arg == "--region":
            region_override = next(it)
        elif arg == "--tag":
            tag = next(it)
        else:
            round_id = arg

    if os.environ.get("PROFILE_LOG"):
        import logging

        logging.basicConfig(
            level=logging.INFO, format="[log %(relativeCreated)8.0f ms] %(name)s: %(message)s"
        )

    import new_test as nt

    _install(nt)
    paths = nt.get_round_input_data_path(round_id)
    if region_override:
        chrom, span = region_override.split(":")
        lo, hi = span.split("-")
        paths["region"] = {"chr": chrom, "start": int(lo), "end": int(hi)}

    tee = _Tee(sys.stdout)
    sys.stdout = tee
    t0 = time.perf_counter()
    try:
        nt.main(paths)
    finally:
        total = time.perf_counter() - t0
        sys.stdout = tee.stream

    print(f"\n[profile] {round_id} region={paths['region']}")
    for label in _ORDER:
        print(f"[profile] {label:46s} {_TIMES[label]:8.2f}s  x{_CALLS[label]}")
    print(f"[profile] {'TOTAL wall':46s} {total:8.2f}s")
    for key, val in _DIGEST.items():
        print(f"[profile] digest {key:30s} {val}")

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{tag}.json").write_text(
        json.dumps(
            {
                "round": round_id,
                "region": paths["region"],
                "total": total,
                "order": _ORDER,
                "times": dict(_TIMES),
                "calls": dict(_CALLS),
                "digest": _DIGEST,
                "stdout": tee.lines,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
