"""
Run K concurrent DumpReadThreadingGraphEdges jobs exactly as
haplotypes._assemble_haplotypes_batch would, and report wall + CPU per job.

--plan W : real chunk plan for W workers (W different chunks, like production)
--same K : K copies of chunk 0 of the 7-worker plan (isolates contention)
"""

import argparse
import hashlib
import os
import pickle
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S = Path("/home/trong/PC/solver/.perf_second_step")
sys.path.insert(0, str(S / "baseline"))
from gatk_hc.assembly_regions import cut_assembly_regions  # noqa: E402
from gatk_hc.haplotypes import (  # noqa: E402
    DEFAULT_KMER_SIZES,
    _chunk_interval,
    _plan_region_chunks,
    _write_regions_file,
)

ap = argparse.ArgumentParser()
ap.add_argument("--plan", type=int, default=None)
ap.add_argument("--chunk-size", type=int, default=2500)
ap.add_argument("--same", type=int, default=None)
ap.add_argument("--jopts", default="-Xmx1g -XX:+UseSerialGC -XX:ActiveProcessorCount=1")
ap.add_argument("--tag", default="probe")
ap.add_argument("--no-stall", action="store_true", help="apply the GCS-lookup fix env")
a = ap.parse_args()
ENV = dict(os.environ)
if a.no_stall:
    ENV.setdefault("GOOGLE_CLOUD_PROJECT", "gatk-hc-local")
    ENV.setdefault("NO_GCE_CHECK", "true")

st = pickle.load(open(S / "state" / "state.pkl", "rb"))
regions = cut_assembly_regions(
    region=st["region"], probs=st["probs_map"], threshold=st["active_probability_threshold"],
    min_region_size=st["min_assembly_region_size"], max_region_size=st["max_assembly_region_size"],
    padding=st["assembly_region_padding"], contig_length=st["contig_len"],
)
region = st["region"]
full = f"{region['chr']}:{region['start']}-{region['end']}"
work = S / "tmp" / f"probe_{a.tag}_{os.getpid()}"
work.mkdir(parents=True)

if a.same:
    plan = [_plan_region_chunks(len(regions), 2500, 7)[0]] * a.same
else:
    plan = _plan_region_chunks(len(regions), a.chunk_size, a.plan)


def job(k, ids):
    subset = [regions[i] for i in ids]
    rp, out, ev = work / f"r{k}.tsv", work / f"h{k}.tsv", work / f"e{k}.tsv"
    _write_regions_file(subset, rp)
    cmd = [
        "/home/trong/PC/solver/gatk_hc_python/vendor/gatk_dump_launcher", "--java-options", a.jopts,
        "DumpReadThreadingGraphEdges", "-R", str(st["round_input_data_path"]["reference_path"]),
        "-I", str(S / "state" / "clipped_reads.bam"), "-L", _chunk_interval(subset, full),
        "-O", str(out), "--regions-file", str(rp), "--emit-haplotypes", "true",
        "--events-output", str(ev), "--kmer-sizes", ",".join(str(x) for x in DEFAULT_KMER_SIZES),
        "--min-pruning", str(st["min_pruning"]), "--recover-dangling-branches", "true",
        "--min-base-quality-score", str(st["min_base_quality_score"]),
        "--recover-all-dangling-branches", "true" if st["recover_all_dangling_branches"] else "false",
        "--min-dangling-branch-length", str(st["min_dangling_branch_length"]),
        "--max-num-haplotypes-in-population", str(st["max_num_haplotypes_in_population"]),
        "--disable-tool-default-read-filters", "true",
    ]
    t = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    dt = time.perf_counter() - t
    assert p.returncode == 0, p.stderr[-2000:]
    h = hashlib.sha256(out.read_bytes() + ev.read_bytes()).hexdigest()[:12]
    return dt, len(ids), h


r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
t0 = time.perf_counter()
with ThreadPoolExecutor(len(plan)) as pool:
    res = list(pool.map(lambda kv: job(*kv), enumerate(plan)))
wall = time.perf_counter() - t0
r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
usr, sy = r1.ru_utime - r0.ru_utime, r1.ru_stime - r0.ru_stime
n_reg = sum(n for _, n, _ in res)
print(f"[{a.tag}] jobs={len(plan)} jopts='{a.jopts}'")
print(f"[{a.tag}]   wall={wall:.1f}s  per-job={[round(d, 1) for d, _, _ in res]}")
print(f"[{a.tag}]   child CPU={cpu:.0f}s (user {usr:.0f}s, sys {sy:.0f}s)  => {cpu / sum(d for d, _, _ in res):.2f} busy cores per JVM, "
      f"{cpu / wall:.1f} cores total; throughput {n_reg / wall:.0f} regions/s; hashes={sorted(set(h for _, _, h in res))[:3]}")
subprocess.run(["rm", "-rf", str(work)])
