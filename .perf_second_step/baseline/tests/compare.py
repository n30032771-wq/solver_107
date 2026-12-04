"""Run GATK HC then compare output VCF against round truth."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence, Union

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from gatk_hc.vcf_compare import CompareResult, compare_truth_vs_output_vcf

PathLike = Union[str, Path]

OUTPUT_VCF = "/home/trong/PC/solver/gatk_hc_python/out_1/output.vcf.gz"
TRUTH_VCF = (
    "/home/trong/PC/SN_107_test/round_logs/round_data/"
    "round_180cf0d68bb83a79_86.80/truth.vcf.gz"
)

HC_ARGV = [
    "HaplotypeCaller",
    "--hc-java-options=-Xmx11468m",
    "-R",
    "/home/trong/PC/SN_107_test/datasets/reference/chr12/chr12.fa",
    "-I",
    "/home/trong/PC/SN_107_test/round_logs/round_data/round_180cf0d68bb83a79_86.80/input.bam",
    "-O",
    OUTPUT_VCF,
    "--native-pair-hmm-threads",
    "4",
    "-L",
    "chr12:79387001-89424000",
    "--min-base-quality-score",
    "30",
    "--base-quality-score-threshold",
    "27",
    "--indel-heterozygosity",
    "0.0002",
    "--heterozygosity",
    "0.01",
    "--active-probability-threshold",
    "0.0204",
    "--dont-use-soft-clipped-bases",
    "true",
    "--min-pruning",
    "2",
    "--recover-all-dangling-branches",
    "false",
    "--min-dangling-branch-length",
    "20",
    "--pair-hmm-gap-continuation-penalty",
    "1",
    "--phred-scaled-global-read-mismapping-rate",
    "45",
    "--contamination-fraction-to-filter",
    "0.05",
    "--standard-min-confidence-threshold-for-calling",
    "42.0",
    "--max-num-haplotypes-in-population",
    "300",
    "--max-alternate-alleles",
    "10",
    "--minimum-mapping-quality",
    "60",
    "--min-assembly-region-size",
    "50",
    "--max-assembly-region-size",
    "600",
    "--assembly-region-padding",
    "275",
    "--pcr-indel-model", 
    "AGGRESSIVE",
    "--max-reads-per-alignment-start", "3"
]


def compare_vcf(output_vcf_path: str, truth_vcf_path: str) -> CompareResult:
    """
    Site-level + GT concordance of ``output_vcf_path`` vs ``truth_vcf_path``.

    Indexes (``.tbi`` / ``.csi``) are picked up automatically when present next
    to each VCF.
    """
    truth = Path(truth_vcf_path)
    output = Path(output_vcf_path)
    if not truth.is_file():
        raise FileNotFoundError(f"Truth VCF not found: {truth}")
    if not output.is_file():
        raise FileNotFoundError(f"Output VCF not found: {output}")

    truth_index = None
    for suffix in (".tbi", ".csi"):
        cand = Path(str(truth) + suffix)
        if cand.is_file():
            truth_index = str(cand)
            break

    return compare_truth_vs_output_vcf(
        str(truth),
        truth_index or "",
        str(output),
    )


def run_process(command: Union[str, Sequence[str]], *, cwd: PathLike | None = None) -> None:
    """
    Run a shell command string or argv list; raise on non-zero exit.
    """
    if isinstance(command, str):
        argv = shlex.split(command)
    else:
        argv = list(command)

    env = os.environ.copy()
    # Prefer package root on PYTHONPATH so `python -m gatk_hc` resolves.
    pkg = str(_PKG_ROOT)
    env["PYTHONPATH"] = pkg + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    workdir = Path(cwd) if cwd is not None else _PKG_ROOT
    print("Running:", " ".join(shlex.quote(a) for a in argv), flush=True)
    proc = subprocess.run(argv, cwd=str(workdir), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(argv)}")


def main() -> None:
    Path(OUTPUT_VCF).parent.mkdir(parents=True, exist_ok=True)

    run_process([sys.executable, "-m", "gatk_hc", *HC_ARGV])

    compare_vcf(OUTPUT_VCF, TRUTH_VCF)


if __name__ == "__main__":
    main()
