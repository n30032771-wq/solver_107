"""VCF comparison helpers for GATK HC tests (re-export from gatk_hc)."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from gatk_hc.vcf_compare import (  # noqa: E402
    CompareResult,
    _compare_truthVCF_vs_outputVCF,
    compare_truth_vs_output_vcf,
)

__all__ = [
    "CompareResult",
    "compare_truth_vs_output_vcf",
    "_compare_truthVCF_vs_outputVCF",
]
