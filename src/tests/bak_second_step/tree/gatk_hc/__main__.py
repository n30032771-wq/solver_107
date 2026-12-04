"""python -m gatk_hc HaplotypeCaller ..."""

from __future__ import annotations

import sys

from . import GATK_VERSION, TOOL_NAME


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    if not argv:
        print(
            f"Exact GATK {GATK_VERSION} {TOOL_NAME}\n"
            f"Usage: python -m gatk_hc {TOOL_NAME} [GATK HC args...]\n"
            f"       python -m gatk_hc --version\n"
        )
        return 0

    if argv[0] in {"--version", "-v", "version"}:
        from .runner import gatk_version

        print(gatk_version())
        return 0

    if argv[0] != TOOL_NAME:
        print(
            f"Unknown tool: {argv[0]!r}. Only {TOOL_NAME} is exposed "
            f"(exact GATK {GATK_VERSION}).",
            file=sys.stderr,
        )
        return 2

    from .haplotype_caller import main as hc_main

    return hc_main(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
