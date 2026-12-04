"""
Port of GATK 4.5.0.0 ``EventMap`` / ``Event`` (org.broadinstitute.hellbender.utils.haplotype).

This is the first stage of HC's calling path: each assembled haplotype is walked
against the padded reference using its CIGAR to produce the SNP/indel events that
genotyping later merges per position.

Validated against ``DumpReadThreadingGraphEdges --events-output``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REGULAR_BASES = frozenset(b"ACGTacgt")

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def parse_cigar(cigar: str) -> List[Tuple[str, int]]:
    """Return [(operator, length)] for a CIGAR string such as ``10M2I5M``."""
    if not cigar or cigar == "*":
        return []
    ops = _CIGAR_RE.findall(cigar)
    if "".join(f"{n}{op}" for n, op in ops) != cigar:
        raise ValueError(f"unparsable CIGAR: {cigar!r}")
    return [(op, int(n)) for n, op in ops]


def _is_regular_base(base: int) -> bool:
    return base in _REGULAR_BASES


def _all_regular_bases(bases: bytes) -> bool:
    return all(b in _REGULAR_BASES for b in bases)


def _differing_offsets(a: bytes, b: bytes) -> List[int]:
    """Ascending offsets where two equal-length byte strings differ."""
    if a == b:
        return []
    differs = np.frombuffer(a, dtype=np.uint8) != np.frombuffer(b, dtype=np.uint8)
    return np.flatnonzero(differs).tolist()


@dataclass(frozen=True)
class Event:
    """One ref→alt substitution at a reference position (1-based start)."""

    contig: str
    start: int
    ref: str
    alt: str

    @property
    def is_snp(self) -> bool:
        return len(self.ref) == len(self.alt) == 1

    @property
    def is_simple_insertion(self) -> bool:
        return len(self.ref) == 1 and len(self.alt) > 1

    @property
    def is_simple_deletion(self) -> bool:
        return len(self.ref) > 1 and len(self.alt) == 1

    @property
    def end(self) -> int:
        return self.start + len(self.ref) - 1

    def key(self) -> Tuple[str, int, str, str]:
        return (self.contig, self.start, self.ref, self.alt)


def make_compound_events(e1: Event, e2: Event) -> Event:
    """
    Port of ``EventMap.makeCompoundEvents``.

    Combines two events at the same start into one complex event, e.g.
    ``A->C`` plus ``A->AT`` becomes ``A->CT``.
    """
    if e1.start != e2.start:
        raise ValueError("e1 and e2 must have the same start")

    if e1.is_snp or e2.is_snp:
        if e1.is_snp and e2.is_snp:
            raise ValueError("Trying to put two overlapping SNPs in one EventMap")
        snp, indel = (e1, e2) if e1.is_snp else (e2, e1)

        if snp.ref == indel.ref:
            # SNP + insertion: A -> G and A -> CT give A -> GT
            return Event(snp.contig, snp.start, snp.ref, snp.alt + indel.alt[1:])
        # SNP + deletion: A -> T and AC -> A give AC -> T
        return Event(snp.contig, snp.start, indel.ref, snp.alt)

    # insertion + deletion: AC -> A and A -> AGT give AC -> AGT
    if not (
        (e1.is_simple_deletion and e2.is_simple_insertion)
        or (e1.is_simple_insertion and e2.is_simple_deletion)
    ):
        raise ValueError("Can only merge single insertion with deletion (or vice versa)")
    insertion, deletion = (e1, e2) if e1.is_simple_insertion else (e2, e1)
    return Event(e1.contig, e1.start, deletion.ref, insertion.alt)


def get_events(
    *,
    hap_bases: str,
    cigar: str,
    ref_bases: str,
    ref_loc_contig: str,
    ref_loc_start: int,
    alignment_start_hapwrt_ref: int,
    max_mnp_distance: int = 0,
) -> List[Event]:
    """
    Port of ``EventMap.getEvents``: walk the haplotype CIGAR against the reference.

    ``ref_bases`` must be the padded reference the haplotype was aligned to, with
    ``ref_loc_start`` its 1-based start coordinate.
    """
    if max_mnp_distance < 0:
        raise ValueError("maxMnpDistance may not be negative")

    ref_pos = int(alignment_start_hapwrt_ref)
    if ref_pos < 0:
        return []  # protection against SW failures, same as GATK

    ref = ref_bases.encode("ascii")
    alignment = hap_bases.encode("ascii")
    elements = parse_cigar(cigar)

    proposed: List[Event] = []
    alignment_pos = 0

    for cigar_index, (op, length) in enumerate(elements):
        if op == "I":
            # forbid insertions at start of contig or unresolved within the haplotype
            if ref_pos > 0 and 0 < cigar_index < len(elements) - 1:
                insertion_start = ref_loc_start + ref_pos - 1
                ref_byte = ref[ref_pos - 1]
                insertion_bases = bytes([ref_byte]) + alignment[alignment_pos:alignment_pos + length]
                if _all_regular_bases(insertion_bases):
                    proposed.append(
                        Event(
                            ref_loc_contig,
                            insertion_start,
                            chr(ref_byte),
                            insertion_bases.decode("ascii"),
                        )
                    )
            alignment_pos += length

        elif op == "S":
            alignment_pos += length

        elif op == "D":
            if ref_pos + length > len(ref):
                raise IndexError(
                    f"CIGAR D{length} at ref_pos={ref_pos} exceeds ref_len={len(ref)}"
                )
            if ref_pos > 0:  # forbid deletions at the beginning of a contig
                deletion_bases = ref[ref_pos - 1:ref_pos + length]
                deletion_start = ref_loc_start + ref_pos - 1
                ref_byte = ref[ref_pos - 1]
                if _is_regular_base(ref_byte) and _all_regular_bases(deletion_bases):
                    proposed.append(
                        Event(
                            ref_loc_contig,
                            deletion_start,
                            deletion_bases.decode("ascii"),
                            chr(ref_byte),
                        )
                    )
            ref_pos += length

        elif op in ("M", "=", "X"):
            if ref_pos + length > len(ref) or alignment_pos + length > len(alignment):
                raise IndexError(
                    f"CIGAR {op}{length} at ref_pos={ref_pos} align_pos={alignment_pos} "
                    f"exceeds ref_len={len(ref)} hap_len={len(alignment)}"
                )
            # A haplotype matches the reference at almost every base of an M run,
            # so locate the differing offsets in C and apply the regular-base
            # test only to those, instead of visiting every base in Python.
            ref_run = ref[ref_pos:ref_pos + length]
            alt_run = alignment[alignment_pos:alignment_pos + length]
            mismatch_offsets: List[int] = [
                offset
                for offset in _differing_offsets(ref_run, alt_run)
                if _is_regular_base(ref_run[offset]) and _is_regular_base(alt_run[offset])
            ]

            i = 0
            while i < len(mismatch_offsets):
                start = mismatch_offsets[i]
                end = start
                i += 1
                while i < len(mismatch_offsets) and mismatch_offsets[i] - end <= max_mnp_distance:
                    end = mismatch_offsets[i]
                    i += 1
                proposed.append(
                    Event(
                        ref_loc_contig,
                        ref_loc_start + ref_pos + start,
                        ref[ref_pos + start:ref_pos + end + 1].decode("ascii"),
                        alignment[alignment_pos + start:alignment_pos + end + 1].decode("ascii"),
                    )
                )

            ref_pos += length
            alignment_pos += length

        else:
            raise ValueError(f"Unsupported cigar operator created during SW alignment: {op}")

    return proposed


def build_event_map(
    *,
    hap_bases: str,
    cigar: str,
    ref_bases: str,
    ref_loc_contig: str,
    ref_loc_start: int,
    alignment_start_hapwrt_ref: int,
    max_mnp_distance: int = 0,
) -> Dict[int, Event]:
    """
    Port of the ``EventMap`` constructor: events keyed by start, with events sharing
    a start collapsed into a single compound event. Returned in ascending start order.
    """
    event_map: Dict[int, Event] = {}
    for event in get_events(
        hap_bases=hap_bases,
        cigar=cigar,
        ref_bases=ref_bases,
        ref_loc_contig=ref_loc_contig,
        ref_loc_start=ref_loc_start,
        alignment_start_hapwrt_ref=alignment_start_hapwrt_ref,
        max_mnp_distance=max_mnp_distance,
    ):
        existing = event_map.get(event.start)
        event_map[event.start] = event if existing is None else make_compound_events(existing, event)
    return dict(sorted(event_map.items()))


def get_overlapping_events(event_map: Dict[int, Event], loc: int) -> List[Event]:
    """
    Port of ``EventMap.getOverlappingEvents``: events whose span covers ``loc``,
    with events starting exactly at ``loc`` preferred over spanning deletions.
    """
    overlapping = [e for e in event_map.values() if e.start <= loc <= e.end]
    if not overlapping:
        return []
    starts_here = [e for e in overlapping if e.start == loc]
    return starts_here if starts_here else overlapping


def get_event_start_positions(event_maps: Sequence[Dict[int, Event]]) -> List[int]:
    """Port of ``EventMap.getEventStartPositions`` over a set of haplotypes."""
    starts = set()
    for em in event_maps:
        starts.update(em.keys())
    return sorted(starts)
