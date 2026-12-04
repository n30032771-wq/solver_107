"""
CLI entry for GATK 4.5.0.0 HaplotypeCaller.

Arguments after the tool name are forwarded unchanged to Broad's
`gatk HaplotypeCaller`, preserving parameter handling and output behavior.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from . import GATK_VERSION, TOOL_NAME
from .paths import default_java_options, gatk_wrapper
from .runner import run_haplotype_caller, run_haplotype_caller_scattered


def build_meta_parser() -> argparse.ArgumentParser:
    """
    Python-only orchestration flags (stripped before forwarding to GATK).

    These do not change HC math; they only control process layout / JVM heap.
    """
    p = argparse.ArgumentParser(
        prog=f"gatk_hc {TOOL_NAME}",
        description=(
            f"Exact GATK {GATK_VERSION} {TOOL_NAME}. "
            "All unrecognized arguments are passed through to Broad's gatk."
        ),
        add_help=False,
    )
    p.add_argument(
        "--hc-jobs",
        type=int,
        default=1,
        help="Scatter -L intervals across N parallel GATK HC processes (default: 1 = exact single process)",
    )
    p.add_argument(
        "--hc-java-options",
        default=None,
        help='JVM options for GATK (default: "-Xmx4g -XX:+UseG1GC -XX:+UseStringDeduplication")',
    )
    p.add_argument(
        "--hc-scratch-dir",
        default=None,
        help="Scratch directory for scattered shard VCFs (default: temp dir)",
    )
    p.add_argument(
        "--hc-verbose",
        action="store_true",
        help="Verbose Python orchestration logs",
    )
    return p


def split_meta_and_gatk_args(argv: List[str]) -> tuple[argparse.Namespace, List[str]]:
    """
    Peel off Python orchestration flags; forward the rest to GATK unchanged.

    Manual parsing is required so values that start with '-' (e.g. -Xmx14g)
    are not eaten by argparse as unknown options.
    """
    meta = argparse.Namespace(
        hc_jobs=1,
        hc_java_options=None,
        hc_scratch_dir=None,
        hc_verbose=False,
    )
    remaining: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--hc-jobs" and i + 1 < len(argv):
            meta.hc_jobs = int(argv[i + 1])
            i += 2
            continue
        if a.startswith("--hc-jobs="):
            meta.hc_jobs = int(a.split("=", 1)[1])
            i += 1
            continue
        if a == "--hc-java-options" and i + 1 < len(argv):
            meta.hc_java_options = argv[i + 1]
            i += 2
            continue
        if a.startswith("--hc-java-options="):
            meta.hc_java_options = a.split("=", 1)[1]
            i += 1
            continue
        if a == "--hc-scratch-dir" and i + 1 < len(argv):
            meta.hc_scratch_dir = argv[i + 1]
            i += 2
            continue
        if a.startswith("--hc-scratch-dir="):
            meta.hc_scratch_dir = a.split("=", 1)[1]
            i += 1
            continue
        if a == "--hc-verbose":
            meta.hc_verbose = True
            i += 1
            continue
        remaining.append(a)
        i += 1
    return meta, remaining


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])

    # Allow `HaplotypeCaller --help` to show GATK's own help (exact).
    if argv and argv[0] in {"-h", "--help", "help"}:
        import subprocess

        subprocess.run(
            [str(gatk_wrapper()), "--java-options", default_java_options(), TOOL_NAME, "--help"]
        )
        print(
            "\n--- Python orchestration flags (do not affect HC algorithms) ---\n"
            f"{build_meta_parser().format_help()}"
        )
        return 0

    meta, gatk_args = split_meta_and_gatk_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if meta.hc_verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    java_options = meta.hc_java_options or default_java_options()

    if meta.hc_jobs > 1:
        return run_haplotype_caller_scattered(
            gatk_args,
            jobs=meta.hc_jobs,
            java_options=java_options,
            scratch_dir=meta.hc_scratch_dir,
        )
    return run_haplotype_caller(gatk_args, java_options=java_options)
