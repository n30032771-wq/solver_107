"""
Shared BAM I/O helpers for temp-file pipelines.

Always writes standard BGZF-compressed BAM (``wb``). Uncompressed ``wb0`` is
not reliable with GATK/htsjdk indexed readers (Invalid GZIP header / file pointer).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence, Union

import pysam

from .gc_pause import gc_paused

PathLike = Union[str, Path]


def _unlink_bam_indexes(bam_path: Path) -> None:
    """Remove ``.bai`` / ``.bam.bai`` sidecars so a rewrite cannot keep a stale index."""
    for side in (Path(str(bam_path) + ".bai"), Path(str(bam_path) + ".csi"), bam_path.with_suffix(bam_path.suffix + ".bai")):
        try:
            side.unlink(missing_ok=True)
        except TypeError:
            # Python < 3.8 compatibility (not expected here, but safe)
            if side.is_file():
                side.unlink()


def write_reads_bam(
    reads: Sequence[pysam.AlignedSegment],
    out_bam: PathLike,
    *,
    compress_level: int = 1,
) -> Path:
    """
    Write coordinate-ordered reads as BGZF BAM and build a fresh ``.bai``.

    ``compress_level`` is accepted for API compatibility but ignored when the
    installed pysam lacks that kwarg; output is always standard ``wb`` BAM.
    """
    del compress_level  # pysam here does not support compresslevel=...
    out = Path(out_bam)
    if not reads:
        raise ValueError("cannot write empty read list to BAM")
    header = reads[0].header
    if header is None:
        raise ValueError("reads[0] has no BAM header")

    out.parent.mkdir(parents=True, exist_ok=True)
    _unlink_bam_indexes(out)
    if out.is_file():
        out.unlink()

    with pysam.AlignmentFile(str(out), "wb", header=header) as fh:
        for r in reads:
            fh.write(r)
    pysam.index(str(out))
    return out


def load_detached_reads(bam_path: PathLike) -> List[pysam.AlignedSegment]:
    """
    Load all reads into memory, detached from the file handle.

    Each record the iterator hands out is already its own copy (pysam
    ``bam_dup1``s it) and keeps the header alive itself, so the list stays
    valid after the file closes without re-parsing every read from SAM text.
    Decompression threads only change how fast the same records arrive, and so
    does pausing the cycle collector while the list is built (see ``gc_pause``).
    """
    path = Path(bam_path)
    threads = max(1, min(8, os.cpu_count() or 1))
    with pysam.AlignmentFile(str(path), "rb", threads=threads) as af, gc_paused():
        return list(af.fetch(until_eof=True))
