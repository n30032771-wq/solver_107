"""
Cut AssemblyRegions from a smoothed activity profile.

Faithful port of GATK 4.5.0.0
``ActivityProfile.popNextReadyAssemblyRegion(..., forceConversion=True)``
then ``AssemblyRegion.makePaddedSpan``.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

try:  # only speeds up the boundary scan; the per-locus loop runs without it
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclass(frozen=True)
class AssemblyRegionResult:
    """One region from ActivityProfile.popNextReadyAssemblyRegion + padding."""

    chrom: str
    active_start: int  # 1-based inclusive
    active_end: int  # 1-based inclusive
    is_active: bool
    padded_start: int  # 1-based inclusive (clamped)
    padded_end: int  # 1-based inclusive (clamped)

    @property
    def active_size(self) -> int:
        return self.active_end - self.active_start + 1

    def active_interval(self) -> str:
        return f"{self.chrom}:{self.active_start}-{self.active_end}"

    def padded_interval(self) -> str:
        return f"{self.chrom}:{self.padded_start}-{self.padded_end}"


def contig_length_from_fasta(reference_path: Union[str, Path], chrom: str) -> int:
    """Read contig length from ``reference.fa.fai`` (HC padding uses full contig)."""
    fai = Path(str(reference_path) + ".fai")
    if not fai.is_file():
        raise FileNotFoundError(f"FASTA index not found: {fai}")
    with fai.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0] == chrom:
                return int(parts[1])
    raise KeyError(f"Contig {chrom!r} not found in {fai}")


def densify_activity_probs(
    sparse_probs_1based: Mapping[int, float],
    region: Mapping[str, int],
) -> List[float]:
    """
    Dense profile like GATK ActivityProfile.stateList.

    Index 0 = ``region['start']`` (1-based). Missing loci → 0.0.
    """
    start1 = int(region["start"])
    end1 = int(region["end"])
    n = end1 - start1 + 1
    if n <= 0:
        return []
    dense = [0.0] * n
    for pos1, prob in sparse_probs_1based.items():
        i = int(pos1) - start1
        if 0 <= i < n:
            dense[i] = float(prob)
    return dense


def _is_minimum(probs: Sequence[float], start: int, index: int) -> bool:
    """ActivityProfile.isMinimum on stateList starting at ``start``."""
    absolute_index = start + index
    if absolute_index == len(probs) - 1 or index < 1:
        return False
    index_p = probs[absolute_index]
    return index_p <= probs[absolute_index + 1] and index_p < probs[absolute_index - 1]


def _activity_change_points(
    probs: Sequence[float], threshold: float
) -> Optional[List[int]]:
    """
    Every index ``i >= 1`` whose ``probs[i] > threshold`` differs from the
    locus before it, ascending. None without numpy.
    """
    if np is None:
        return None
    active = np.asarray(probs, dtype=np.float64) > threshold
    return (np.flatnonzero(active[1:] != active[:-1]) + 1).tolist()


def _find_first_activity_boundary(
    probs: Sequence[float],
    start: int,
    is_active_region: bool,
    threshold: float,
    max_region_size: int,
    changes: Optional[Sequence[int]] = None,
) -> int:
    """
    ``changes`` (from ``_activity_change_points`` for the same ``probs`` and
    ``threshold``) replaces the walk along the profile with a lookup of where
    the run that ``start`` sits in ends. Only valid when ``is_active_region``
    is the state of ``start`` itself, as it is in ``cut_assembly_regions``.
    """
    n = len(probs)
    if changes is not None:
        k = bisect_right(changes, start)
        run_end = changes[k] if k < len(changes) else n
        return max(0, min(run_end - start, max_region_size))
    end_of = 0
    while start + end_of < n and end_of < max_region_size:
        site_active = probs[start + end_of] > threshold
        if site_active != is_active_region:
            break
        end_of += 1
    return end_of


def _find_best_cut_site(
    probs: Sequence[float],
    start: int,
    end_of_active_region: int,
    min_region_size: int,
) -> int:
    """Returns exclusive end offset (ActivityProfile.findBestCutSite)."""
    min_i = end_of_active_region - 1
    min_p = float("inf")
    for i in range(min_i, min_region_size - 2, -1):
        cur = probs[start + i]
        if cur < min_p and _is_minimum(probs, start, i):
            min_p = cur
            min_i = i
    return min_i + 1


def _find_end_of_region(
    probs: Sequence[float],
    start: int,
    is_active_region: bool,
    threshold: float,
    min_region_size: int,
    max_region_size: int,
    changes: Optional[Sequence[int]] = None,
) -> int:
    """forceConversion=True; returns inclusive end offset."""
    end_of = _find_first_activity_boundary(
        probs, start, is_active_region, threshold, max_region_size, changes
    )
    if is_active_region and end_of == max_region_size:
        end_of = _find_best_cut_site(probs, start, end_of, min_region_size)
    return end_of - 1


def cut_assembly_regions(
    region: Mapping[str, Union[str, int]],
    probs: Union[Mapping[int, float], Sequence[float]],
    threshold: float,
    min_region_size: int,
    max_region_size: int,
    padding: int,
    *,
    contig_length: Optional[int] = None,
) -> List[AssemblyRegionResult]:
    """
    Segment an activity profile into AssemblyRegions.

    Parameters
    ----------
    region :
        ``{"chr": str, "start": int, "end": int}`` (1-based inclusive).
    probs :
        Either:
          - sparse ``{pos_1based: smoothed_prob}`` from ``calculate_active_probability``
          - dense ``Sequence[float]`` with ``probs[0]`` at ``region['start']``
    threshold :
        ``--active-probability-threshold``
    min_region_size / max_region_size / padding :
        HC assembly-region arguments.
    contig_length :
        Full contig length for padding clamp. Defaults to ``region['end']``.
    active_only :
        If True (default), return only active regions (common HC downstream use).
    """
    if min_region_size <= 0 or max_region_size <= 0:
        raise ValueError("min/max assembly region size must be > 0")
    if min_region_size > max_region_size:
        raise ValueError("minAssemblyRegionSize must be <= maxAssemblyRegionSize")
    if padding < 0:
        raise ValueError("assemblyRegionPadding must be >= 0")

    chrom = str(region["chr"])
    start_1based = int(region["start"])

    if isinstance(probs, Mapping):
        dense = densify_activity_probs(probs, region)  # type: ignore[arg-type]
    else:
        dense = [float(x) for x in probs]

    n = len(dense)
    if n == 0:
        return []

    if contig_length is None:
        contig_length = int(region.get("end", start_1based + n - 1))

    # Where the profile crosses the threshold, found once: the loop below then
    # steps region by region instead of locus by locus (10M loci per round).
    changes = _activity_change_points(dense, threshold)

    regions: List[AssemblyRegionResult] = []
    i = 0
    while i < n:
        is_active = dense[i] > threshold
        end_off = _find_end_of_region(
            dense, i, is_active, threshold, min_region_size, max_region_size, changes
        )
        if end_off < 0:
            break
        active_start = start_1based + i
        active_end = start_1based + i + end_off
        padded_start = max(1, active_start - padding)
        padded_end = min(contig_length, active_end + padding)
        regions.append(
            AssemblyRegionResult(
                chrom=chrom,
                active_start=active_start,
                active_end=active_end,
                is_active=is_active,
                padded_start=padded_start,
                padded_end=padded_end,
            )
        )
        i = i + end_off + 1

    return [r for r in regions if r.is_active]
