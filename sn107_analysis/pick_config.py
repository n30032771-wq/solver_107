#!/usr/bin/env python3
"""Pick the GATK config for a round from the base qualities in its BAM.

Binned rounds (qualities capped at 30) get configs/gatk_binned.conf; everything
else gets configs/gatk_fullrange.conf.

    python3 pick_config.py /path/to/input.bam            # print regime and config path
    python3 pick_config.py /path/to/input.bam --install /path/to/configs/gatk.conf
"""
import argparse
import shutil
import sys
from pathlib import Path

import pysam

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
BINNED_MAX_QUAL = 30
SAMPLE_READS = 50_000


def quality_profile(bam_path: str, n_reads: int = SAMPLE_READS):
    """Return (max quality, number of distinct qualities) over the first n_reads."""
    seen = set()
    with pysam.AlignmentFile(bam_path, check_sq=False) as bam:
        for i, read in enumerate(bam):
            if i >= n_reads:
                break
            quals = read.query_qualities
            if quals is not None:
                seen.update(quals)
    if not seen:
        raise ValueError(f"no base qualities found in {bam_path}")
    return max(seen), len(seen)


def pick(bam_path: str):
    max_qual, n_distinct = quality_profile(bam_path)
    regime = "binned" if max_qual <= BINNED_MAX_QUAL else "fullrange"
    return regime, CONFIG_DIR / f"gatk_{regime}.conf", max_qual, n_distinct


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bam")
    parser.add_argument("--install", metavar="DEST", help="copy the chosen config to DEST")
    args = parser.parse_args()

    regime, config, max_qual, n_distinct = pick(args.bam)
    print(f"regime={regime} max_qual={max_qual} distinct_quals={n_distinct}", file=sys.stderr)
    if args.install:
        shutil.copyfile(config, args.install)
        print(f"installed {config} -> {args.install}", file=sys.stderr)
    print(config)


if __name__ == "__main__":
    main()
