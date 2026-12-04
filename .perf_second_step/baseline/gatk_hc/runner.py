"""
Invoke official GATK 4.5.0.0 HaplotypeCaller.

All HC algorithms execute inside Broad's Java implementation. Python only
handles process orchestration, argument forwarding, and optional
scatter-gather parallelism that merges shard VCFs with GATK GatherVcfs.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Sequence

from .paths import default_java_options, gatk_wrapper
from .tempfiles import mkdtemp, unregister

logger = logging.getLogger(__name__)

TOOL = "HaplotypeCaller"


class GatkError(RuntimeError):
    def __init__(self, returncode: int, cmd: Sequence[str], stderr: str):
        self.returncode = returncode
        self.cmd = list(cmd)
        self.stderr = stderr
        super().__init__(
            f"GATK exited {returncode}\nCommand: {' '.join(self.cmd)}\n{stderr[-4000:]}"
        )


def _run_gatk(
    tool_and_args: Sequence[str],
    *,
    java_options: Optional[str] = None,
    env: Optional[dict] = None,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    wrapper = str(gatk_wrapper())
    jopts = java_options if java_options is not None else default_java_options()
    cmd = [wrapper, "--java-options", jopts, *tool_and_args]
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    logger.info("Running: %s", " ".join(cmd))
    if capture:
        proc = subprocess.run(cmd, env=run_env, text=True, capture_output=True)
    else:
        proc = subprocess.run(cmd, env=run_env)
    if proc.returncode != 0:
        err = proc.stderr if capture and proc.stderr else f"(exit {proc.returncode})"
        raise GatkError(proc.returncode, cmd, err or "")
    return proc


def _prepare_output_path(path: Path) -> None:
    """Ensure -O parent exists and path is a writable regular-file target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        # e.g. a directory or broken symlink named like a VCF — HTSJDK then
        # fails on tabix close with "Cannot write based on a non-regular file".
        if path.is_dir():
            raise GatkError(
                1,
                ["-O", str(path)],
                f"Output path is a directory, not a file: {path}",
            )
        path.unlink()
    for side in (Path(str(path) + ".tbi"), Path(str(path) + ".csi")):
        if side.exists() and not side.is_file():
            if side.is_dir():
                raise GatkError(
                    1,
                    ["-O", str(path)],
                    f"Index path is a directory, not a file: {side}",
                )
            side.unlink()


def run_haplotype_caller(
    hc_args: Sequence[str],
    *,
    java_options: Optional[str] = None,
) -> int:
    """
    Forward argv exactly to GATK HaplotypeCaller.

    `hc_args` should be the argument list after the tool name, e.g.
    ["-R", "ref.fa", "-I", "in.bam", "-O", "out.vcf", ...].

    Writes via a local temp file then moves into ``-O``, so tabix close cannot
    hit a missing/non-regular final path (common when ``out/`` is removed mid-run).
    """
    args = list(hc_args)
    output = _extract_flag(args, ("-O", "--output"))
    if not output:
        _run_gatk([TOOL, *args], java_options=java_options)
        return 0

    final_out = Path(output).resolve()
    _prepare_output_path(final_out)

    with tempfile.TemporaryDirectory(prefix="gatk_hc_out_") as tmp:
        tmp_out = Path(tmp) / final_out.name
        run_args = _strip_flag(args, ("-O", "--output"))
        run_args.extend(["-O", str(tmp_out)])
        _run_gatk([TOOL, *run_args], java_options=java_options)

        if not tmp_out.is_file():
            raise GatkError(
                1,
                [TOOL, *run_args],
                f"HaplotypeCaller finished but produced no regular file at {tmp_out}",
            )
        shutil.move(str(tmp_out), str(final_out))
        for suffix in (".tbi", ".csi"):
            tmp_idx = Path(str(tmp_out) + suffix)
            if tmp_idx.is_file():
                shutil.move(str(tmp_idx), str(final_out) + suffix)

    return 0


def _extract_flag(args: List[str], names: Sequence[str]) -> Optional[str]:
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args):
            return args[i + 1]
        for n in names:
            if a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def _strip_flag(args: List[str], names: Sequence[str]) -> List[str]:
    out: List[str] = []
    skip = False
    for a in args:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        if any(a.startswith(n + "=") for n in names):
            continue
        out.append(a)
    return out


def _parse_interval_file(path: Path) -> List[str]:
    intervals: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("@") or line.startswith("#"):
            continue
        # interval_list: contig  start  end  ... OR chr:start-end
        if "\t" in line:
            parts = line.split("\t")
            contig, start, end = parts[0], parts[1], parts[2]
            intervals.append(f"{contig}:{start}-{end}")
        else:
            intervals.append(line)
    return intervals


def _collect_intervals(args: List[str]) -> List[str]:
    """Collect -L/--intervals values (inline and from files)."""
    values: List[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-L", "--intervals"):
            if i + 1 >= len(args):
                break
            val = args[i + 1]
            p = Path(val)
            if p.is_file() and (
                val.endswith(".interval_list")
                or val.endswith(".list")
                or val.endswith(".intervals")
                or val.endswith(".bed")
            ):
                # BED/interval files: let GATK parse beds itself when scattering
                # For .interval_list/.list expand; for .bed keep as single shard input via -L file
                if val.endswith(".bed"):
                    values.append(val)
                else:
                    values.extend(_parse_interval_file(p))
            else:
                values.append(val)
            i += 2
            continue
        if a.startswith("-L=") or a.startswith("--intervals="):
            values.append(a.split("=", 1)[1])
        i += 1
    return values


def run_haplotype_caller_scattered(
    hc_args: Sequence[str],
    *,
    jobs: int,
    java_options: Optional[str] = None,
    scratch_dir: Optional[str] = None,
) -> int:
    """
    Scatter intervals across N GATK HC processes; gather with GatherVcfs.

    Each shard runs the identical HaplotypeCaller implementation. Gathering
    concatenates sorted variant records without altering genotypes. Use only
    when -L intervals are provided (required for correctness of sharding).
    """
    args = list(hc_args)
    output = _extract_flag(args, ("-O", "--output"))
    if not output:
        raise ValueError("Scattered mode requires -O/--output")

    intervals = _collect_intervals(args)
    if len(intervals) < 2:
        logger.info("Fewer than 2 intervals; running single HaplotypeCaller process")
        return run_haplotype_caller(args, java_options=java_options)

    jobs = max(1, min(jobs, len(intervals)))
    base_args = _strip_flag(args, ("-L", "--intervals", "-O", "--output"))

    owned_scratch = scratch_dir is None
    tmp_root = Path(scratch_dir) if scratch_dir else mkdtemp(prefix="gatk_hc_scatter_")
    tmp_root.mkdir(parents=True, exist_ok=True)
    shard_vcfs: List[Path] = []

    def _one(idx: int, interval: str) -> Path:
        shard_out = tmp_root / f"shard_{idx:05d}.vcf.gz"
        shard_args = [*base_args, "-L", interval, "-O", str(shard_out)]
        # Index for gather
        if "--create-output-variant-index" not in shard_args and "-OVI" not in shard_args:
            shard_args.extend(["--create-output-variant-index", "true"])
        _run_gatk([TOOL, *shard_args], java_options=java_options)
        return shard_out

    logger.info("Scattering %d intervals across %d workers", len(intervals), jobs)
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(_one, i, iv): i for i, iv in enumerate(intervals)}
            for fut in as_completed(futs):
                shard_vcfs.append(fut.result())
        shard_vcfs.sort()

        # Gather with official GATK tool for format-compatible merge
        gather_args = ["GatherVcfs", "-O", output]
        for sv in shard_vcfs:
            gather_args.extend(["-I", str(sv)])
        _run_gatk(gather_args, java_options=java_options)

        # Optional index
        if output.endswith(".vcf.gz"):
            try:
                _run_gatk(
                    ["IndexFeatureFile", "-I", output],
                    java_options=java_options,
                )
            except GatkError:
                logger.warning("IndexFeatureFile failed; output VCF was still gathered")
    finally:
        if owned_scratch:
            shutil.rmtree(tmp_root, ignore_errors=True)
            unregister(tmp_root)

    return 0


def gatk_version() -> str:
    proc = _run_gatk(["--version"], capture=True)
    return (proc.stdout or "") + (proc.stderr or "")
