"""
Benchmark the real ``second_step`` closure from <impl_root>/tests/new_test.py
against inputs saved by prep.py, with per-phase timers, and dump a
class-independent fingerprint of everything it returns.

usage: bench.py <impl_root> <state_dir> <result.pkl> [--cprofile out.prof]
                [--force-workers N]
"""

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import io
import os
import pickle
import resource
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("impl_root")
ap.add_argument("state_dir")
ap.add_argument("result")
ap.add_argument("--cprofile", default=None)
ap.add_argument("--force-workers", type=int, default=None)
ap.add_argument("--set", action="append", default=[], help="override a closure variable, e.g. haplotype_workers=11")
args = ap.parse_args()

impl_root = Path(args.impl_root).resolve()
state_dir = Path(args.state_dir).resolve()
tests_dir = impl_root / "tests"
sys.path.insert(0, str(tests_dir))
os.chdir(tests_dir)

import new_test  # noqa: E402
import pysam  # noqa: E402
import gatk_hc.haplotypes as hap_mod  # noqa: E402
from gatk_hc.read_filter import _detached_reads  # noqa: E402

assert Path(hap_mod.__file__).resolve().is_relative_to(impl_root), hap_mod.__file__

with (state_dir / "state.pkl").open("rb") as fh:
    state = pickle.load(fh)

t0 = time.time()
with pysam.AlignmentFile(str(state_dir / "clipped_reads.bam"), "rb") as af:
    reads = _detached_reads(af)
print(f"[bench] loaded {len(reads)} reads in {time.time() - t0:.1f}s", flush=True)

ns = dict(vars(new_test))
ns.update(state)
for item in args.set:
    key, _, value = item.partition("=")
    assert key in ns, key
    ns[key] = type(ns[key])(value)
    print(f"[bench] override {key}={ns[key]!r}", flush=True)
ns["reads"] = reads
ns["truth_variant"] = new_test.TruthVariant(
    truth_path=state["round_input_data_path"]["truth_vcf"],
    region=state["round_input_data_path"]["region"],
)

# ---- per-phase timers -------------------------------------------------------
timers = defaultdict(float)
calls = defaultdict(int)
_lock = threading.Lock()


def timed(label, fn):
    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            dt = time.perf_counter() - t
            with _lock:
                timers[label] += dt
                calls[label] += 1

    wrapper.__wrapped__ = fn
    return wrapper


for name in (
    "cut_assembly_regions",
    "_check_haplotypes_per_region",
    "from_AssembledHaplotype_to_TrimmedHaplotype",
    "_events_from_trimmed_haplotypes",
    "events_filtering_in_region",
):
    if name in ns:
        ns[name] = timed(name, ns[name])

for name in (
    "get_read_ids_per_region",
    "_write_reads_bam",
    "_assemble_haplotypes_batch",
    "_parse_haplotype_tsv_by_region",
    "_remap_tsv_region_index",
):
    if hasattr(hap_mod, name):
        setattr(hap_mod, name, timed("  haplotypes." + name, getattr(hap_mod, name)))

resolved_workers = []
_orig_resolve = hap_mod._resolve_workers


def _resolve(num_workers, java_options=None):
    n = _orig_resolve(num_workers, java_options)
    if args.force_workers is not None:
        n = args.force_workers
    resolved_workers.append(n)
    return n


hap_mod._resolve_workers = _resolve

java_spans = []
_orig_run = hap_mod.subprocess.run


def _run(cmd, *a, **k):
    t = time.perf_counter()
    try:
        return _orig_run(cmd, *a, **k)
    finally:
        with _lock:
            java_spans.append((t, time.perf_counter()))


hap_mod.subprocess.run = _run

# ---- compile the real closure ----------------------------------------------
src = (tests_dir / "new_test.py").read_text()
tree = ast.parse(src)
run_pipeline = next(
    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_pipeline"
)
second_step_def = next(
    n for n in run_pipeline.body if isinstance(n, ast.FunctionDef) and n.name == "second_step"
)
exec(
    compile(ast.Module(body=[second_step_def], type_ignores=[]), str(tests_dir / "new_test.py"), "exec"),
    ns,
)

buf = io.StringIO()
profiler = None
if args.cprofile:
    import cProfile

    profiler = cProfile.Profile()

t_start = time.perf_counter()
with contextlib.redirect_stdout(buf):
    if profiler:
        profiler.enable()
    out = ns["second_step"](padding=state["assembly_region_padding"])
    if profiler:
        profiler.disable()
total = time.perf_counter() - t_start
if profiler:
    profiler.dump_stats(args.cprofile)

haplotype_events_per_region, removed_events, active_regions, haplotype_assembly, summary = out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ev(e):
    return dataclasses.astuple(e)


fingerprint = {
    "stdout": buf.getvalue(),
    "active_regions": [dataclasses.astuple(r) for r in active_regions],
    "assembly.active_regions": [dataclasses.astuple(r) for r in haplotype_assembly.active_regions],
    "assembly.haplotypes_per_region": [
        [dataclasses.astuple(h) for h in hs] for hs in haplotype_assembly.haplotypes_per_region
    ],
    "assembly.read_ids_per_region": [list(x) for x in haplotype_assembly.read_ids_per_region],
    "assembly.haplotypes_tsv.sha256": sha(haplotype_assembly.haplotypes_tsv),
    "assembly.events_tsv.sha256": sha(haplotype_assembly.events_tsv),
    # Ordered: outer list order, dict insertion order, key types and values.
    "haplotype_events_per_region": [
        [(hi, type(hi).__name__, [(k, type(k).__name__, ev(e)) for k, e in emap.items()])
         for hi, emap in region_maps.items()]
        for region_maps in haplotype_events_per_region
    ],
    "removed_events": sorted(ev(e) for e in removed_events),
    "removed_events.type": type(removed_events).__name__,
    "summary_removed_events": summary,
}

java_wall = (max(e for _, e in java_spans) - min(s for s, _ in java_spans)) if java_spans else 0.0
meta = {
    "total_s": total,
    "timers": dict(timers),
    "calls": dict(calls),
    "java_jobs": len(java_spans),
    "java_wall_s": java_wall,
    "java_job_s": sorted(round(e - s, 2) for s, e in java_spans),
    "resolved_workers": resolved_workers,
    "children_maxrss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
    "self_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    "bam_bytes": (Path(haplotype_assembly.work_dir) / "reads.bam").stat().st_size
    if haplotype_assembly.work_dir and (Path(haplotype_assembly.work_dir) / "reads.bam").is_file()
    else None,
}

with open(args.result, "wb") as fh:
    pickle.dump({"fingerprint": fingerprint, "meta": meta}, fh, protocol=pickle.HIGHEST_PROTOCOL)

print(buf.getvalue(), end="")
_seccomp = [l.split()[1] for l in open("/proc/self/status") if l.startswith("Seccomp:")][0]
print(f"[bench] impl={impl_root}  sandboxed={'yes' if _seccomp != '0' else 'no'}")
print(f"[bench] second_step total: {total:.2f}s  workers={resolved_workers}")
for label in sorted(timers, key=lambda k: -timers[k]):
    print(f"[bench]   {label:<52s} {timers[label]:8.2f}s  calls={calls[label]}")
print(f"[bench]   java wall (first start -> last end)                  {java_wall:8.2f}s  jobs={meta['java_job_s']}")
print(f"[bench] max child RSS {meta['children_maxrss_mb']:.0f} MB, self peak RSS {meta['self_maxrss_mb']:.0f} MB, reads.bam {meta['bam_bytes']}")
