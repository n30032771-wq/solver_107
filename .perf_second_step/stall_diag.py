"""Run one tiny DumpReadThreadingGraphEdges job (20 regions); jstack it during startup."""

import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

S = Path("/home/trong/PC/solver/.perf_second_step")
sys.path.insert(0, str(S / "baseline"))
from gatk_hc.assembly_regions import cut_assembly_regions  # noqa: E402
from gatk_hc.haplotypes import DEFAULT_KMER_SIZES, _chunk_interval, _write_regions_file  # noqa: E402

extra_jopts = sys.argv[1] if len(sys.argv) > 1 else ""
extra_env = dict(kv.split("=", 1) for kv in sys.argv[2:])

st = pickle.load(open(S / "state" / "state.pkl", "rb"))
regions = cut_assembly_regions(
    region=st["region"], probs=st["probs_map"], threshold=st["active_probability_threshold"],
    min_region_size=st["min_assembly_region_size"], max_region_size=st["max_assembly_region_size"],
    padding=st["assembly_region_padding"], contig_length=st["contig_len"],
)[:20]
work = S / "tmp" / f"stall_{os.getpid()}"
work.mkdir(parents=True)
_write_regions_file(regions, work / "r.tsv")
region = st["region"]
cmd = [
    "/home/trong/PC/solver/gatk_hc_python/vendor/gatk_dump_launcher", "--java-options",
    ("-Xmx1g -XX:+UseSerialGC -XX:ActiveProcessorCount=1 " + extra_jopts).strip(),
    "DumpReadThreadingGraphEdges", "-R", str(st["round_input_data_path"]["reference_path"]),
    "-I", str(S / "state" / "clipped_reads.bam"),
    "-L", _chunk_interval(regions, f"{region['chr']}:{region['start']}-{region['end']}"),
    "-O", str(work / "h.tsv"), "--regions-file", str(work / "r.tsv"), "--emit-haplotypes", "true",
    "--events-output", str(work / "e.tsv"), "--kmer-sizes", ",".join(str(x) for x in DEFAULT_KMER_SIZES),
    "--min-pruning", str(st["min_pruning"]), "--recover-dangling-branches", "true",
    "--min-base-quality-score", str(st["min_base_quality_score"]),
    "--recover-all-dangling-branches", "false",
    "--min-dangling-branch-length", str(st["min_dangling_branch_length"]),
    "--max-num-haplotypes-in-population", str(st["max_num_haplotypes_in_population"]),
    "--disable-tool-default-read-filters", "true",
]
seccomp = [l.split()[1] for l in open("/proc/self/status") if l.startswith("Seccomp:")][0]
print(f"sandboxed={'yes' if seccomp != '0' else 'no'} extra_jopts='{extra_jopts}' extra_env={extra_env}")

stacks = []


def snap():
    time.sleep(5)
    pid = subprocess.run(["pgrep", "-n", "-x", "java"], capture_output=True, text=True).stdout.strip()
    if pid and shutil.which("jstack"):
        out = subprocess.run(["jstack", pid], capture_output=True, text=True)
        stacks.append(out.stdout or out.stderr)


threading.Thread(target=snap, daemon=True).start()
t0 = time.perf_counter()
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, **extra_env})
lines = []
for line in p.stderr:
    lines.append((time.perf_counter() - t0, line.rstrip()))
p.wait()
total = time.perf_counter() - t0
print(f"exit={p.returncode} total wall={total:.1f}s for {len(regions)} regions")
prev = 0.0
for t, line in lines:
    gap = t - prev
    if gap > 1.0:
        print(f"    ... {gap:.1f}s of silence ...")
    if gap > 1.0 or any(k in line for k in ("WARN", "Exception", "Initializing engine", "Done initializing", "Start Date", "Shutting down", "Traversal complete")):
        print(f"  [{t:5.1f}s] {line[:230]}")
    prev = t
if stacks and total > 8:
    main = stacks[0].split('"main"', 1)
    print("---- jstack main thread at t=5s ----")
    print(('"main"' + main[1]).split("\n\n")[0][:2500] if len(main) > 1 else stacks[0][:1500])
shutil.rmtree(work, ignore_errors=True)
