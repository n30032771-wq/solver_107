"""
Re-time one GATK stage of ``new_test`` on inputs saved by
``PROFILE_SAVE_INPUTS=profile_out/stage python profile_round.py``.

    python bench_stage.py assembly WORKERS:XMX[:CHUNK] [WORKERS:XMX[:CHUNK] ...]
    python bench_stage.py activity WORKERS:XMX [WORKERS:XMX ...]

Each configuration prints its wall time and a digest of the stage output, so a
faster setting can be checked to give the same result before it is adopted.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import resource
import sys
import time
from pathlib import Path

import test_connect  # noqa: F401  (puts the package on sys.path)
from gatk_hc import activity as act
from gatk_hc import haplotypes as hp
from gatk_hc.tempfiles import cleanup_registered

STAGE = Path(__file__).resolve().parent / "profile_out" / "stage"


def _child_cpu() -> float:
    """CPU seconds (user + system) used so far by finished child processes."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def _sha(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def bench_assembly(specs) -> None:
    kwargs = pickle.loads((STAGE / "assembly_kwargs.pkl").read_bytes())
    regions = list(kwargs["active_regions"])
    full = kwargs["full_region"]
    interval = f"{full['chr']}:{int(full['start'])}-{int(full['end'])}"
    for spec in specs:
        parts = spec.split(":")
        workers, xmx = int(parts[0]), parts[1]
        chunk = int(parts[2]) if len(parts) > 2 else 500
        jopts = os.environ.get("BENCH_JOPTS") or (
            f"-Xmx{xmx} -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
        )
        work_dir = hp.mkdtemp(prefix="gatk_hc_haps_persist_")
        t0, cpu0 = time.perf_counter(), _child_cpu()
        haps, _haps_tsv, _events_tsv = hp._assemble_haplotypes_batch(
            regions=regions,
            reads=None,
            reference_path=Path(kwargs["reference_path"]),
            full_interval=interval,
            min_pruning=int(kwargs["pruning"]),
            min_base_quality_score=int(kwargs["min_base_quality_score"]),
            recover_all_dangling_branches=bool(kwargs["recover_all_dangling_branches"]),
            min_dangling_branch_length=int(kwargs["min_dangling_branch_length"]),
            max_num_haplotypes_in_population=int(kwargs["max_num_haplotypes_in_population"]),
            region_chunk_size=chunk,
            num_workers=workers,
            java_options=jopts,
            work_dir=work_dir,
            bam_path=STAGE / "clipped.bam",
        )
        wall = time.perf_counter() - t0
        digest = _sha([[repr(h) for h in hs] for hs in haps])
        n_chunks = len(hp._plan_region_chunks(len(regions), chunk, workers))
        print(
            f"assembly workers={workers:2d} xmx={xmx:6s} chunks={n_chunks:2d} "
            f"wall={wall:6.2f}s cpu={_child_cpu() - cpu0:6.1f}s  "
            f"haplotypes={sum(map(len, haps))} digest={digest}",
            flush=True,
        )
        cleanup_registered()


def bench_activity(specs) -> None:
    kwargs = pickle.loads((STAGE / "activity_kwargs.pkl").read_bytes())
    for spec in specs:
        workers, xmx = spec.split(":")
        call = dict(kwargs)
        call["num_workers"] = int(workers)
        call["java_options"] = os.environ.get("BENCH_JOPTS") or (
            f"-Xmx{xmx} -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
        )
        call["bam_path"] = STAGE / "filtered.bam"
        t0, cpu0 = time.perf_counter(), _child_cpu()
        res = act.calculate_active_probability(**call)
        wall = time.perf_counter() - t0
        digest = _sha(sorted(res["probs"].items()))
        print(
            f"activity workers={int(workers):2d} xmx={xmx:6s} wall={wall:6.2f}s "
            f"cpu={_child_cpu() - cpu0:6.1f}s  "
            f"loci={len(res['probs'])} digest={digest}",
            flush=True,
        )


if __name__ == "__main__":
    {"assembly": bench_assembly, "activity": bench_activity}[sys.argv[1]](sys.argv[2:])
