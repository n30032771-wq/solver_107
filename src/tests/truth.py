from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Set, Union
from dataclasses import dataclass
import pysam
from gatk_hc.events import Event
from gatk_hc.haplotypes import HaplotypeAssemblyResult

@dataclass(frozen=True)
class AssemblyRegionResult:
    """One region from ActivityProfile.popNextReadyAssemblyRegion + padding."""

    chrom: str
    active_start: int  # 1-based inclusive
    active_end: int    # 1-based inclusive
    is_active: bool
    padded_start: int  # 1-based inclusive (clamped to contig)
    padded_end: int    # 1-based inclusive (clamped to contig)

    @property
    def active_size(self) -> int:
        return self.active_end - self.active_start + 1

    def active_interval(self) -> str:
        return f"{self.chrom}:{self.active_start}-{self.active_end}"

    def padded_interval(self) -> str:
        return f"{self.chrom}:{self.padded_start}-{self.padded_end}"


class TruthVariant:
    def __init__(self, truth_path: str, region: Dict[str, int]):
        with pysam.VariantFile(str(truth_path)) as truth:
            truth_data = list(truth.fetch(region["chr"], region["start"]-1, region["end"]))
        self.start_variant_positions = set()
        self.variant_positions = set()
        self.truth_data = sorted(list(truth_data or []), key=lambda v: (v.start, v.stop))
        for variant in self.truth_data:
            self.start_variant_positions.add(int(variant.start))
            for pos in range(int(variant.start), int(variant.stop)):
                self.variant_positions.add(pos)

    @staticmethod
    def _extract_haplotype_allele_indexes(variant) -> Tuple[int, int]:
        """
        Return diploid allele indexes for this truth variant.

        If GT is missing/invalid, we conservatively use REF/REF.
        """
        gt = None
        if getattr(variant, "samples", None):
            first_sample = next(iter(variant.samples.values()), None)
            if first_sample is not None:
                gt = first_sample.get("GT", None)
        if not gt:
            return 0, 0

        vals = [int(a) if a is not None and int(a) >= 0 else 0 for a in gt]
        if not vals:
            return 0, 0
        if len(vals) == 1:
            return vals[0], vals[0]
        return vals[0], vals[1]

    @staticmethod
    def _apply_region_variants_with_alleles(
        original_sequence: str,
        region_start_0based: int,
        region_end_0based_exclusive: int,
        region_truth_variants: Sequence,
        allele_index_by_variant: Dict[int, int],
    ) -> str:
        """
        Apply selected alleles to a region reference slice.
        """
        out: List[str] = []
        cursor = region_start_0based

        for variant in region_truth_variants:
            v_start = int(variant.start)
            v_stop = int(variant.stop)
            if v_start < cursor:
                # Skip overlaps already consumed by a previous variant.
                continue
            if v_start > region_end_0based_exclusive or v_stop > region_end_0based_exclusive:
                continue

            # Add untouched reference chunk before this variant.
            left = cursor - region_start_0based
            right = v_start - region_start_0based
            if right > left:
                out.append(original_sequence[left:right])

            ref = variant.ref or ""
            alts = tuple(a for a in (variant.alts or ()) if a and "<" not in a and "]" not in a and "[" not in a)
            alleles = [ref, *alts]
            allele_idx = int(allele_index_by_variant.get(id(variant), 0))
            if allele_idx < 0 or allele_idx >= len(alleles):
                allele_idx = 0
            out.append(alleles[allele_idx])
            cursor = v_stop

        tail_start = cursor - region_start_0based
        if tail_start < len(original_sequence):
            out.append(original_sequence[tail_start:])
        return "".join(out)

    def get_variant_sequence_per_region(
        self, original_sequence: str, truth_variants: List, region: AssemblyRegionResult
    ) -> Tuple[str, List[int]]:
        """
        Build one truth alt-applied sequence for a region, plus variant indexes used.
        Always returns (sequence, truth_ids).
        """
        region_start_0based = int(region.padded_start) - 1
        region_end_0based_exclusive = int(region.padded_end)

        selected = []
        truth_ids = []
        for idx, variant in enumerate(truth_variants):
            v_start = int(variant.start)
            v_stop = int(variant.stop)
            if v_start < region_start_0based or v_stop > region_end_0based_exclusive:
                continue
            selected.append(variant)
            truth_ids.append(idx)

        if not selected:
            # Always return (sequence, truth_ids) so callers can unpack uniformly.
            return original_sequence, []

        for variant in reversed(selected):
            allele = variant.alleles[1]
            original_sequence = (
                original_sequence[: int(variant.start) - region_start_0based]
                + allele
                + original_sequence[int(variant.stop) - region_start_0based :]
            )

        return original_sequence, truth_ids

    def get_variant_sequence(
        self, round_data: dict, regions: List[AssemblyRegionResult]
    ) -> List[Tuple[str, List[int]]]:
        """Return per-region (truth_sequence, truth_variant_ids) for active regions."""
        reference_start_0based = int(round_data["ref_start_0based"])
        truth_variants = round_data["truth"]
        variant_sequences: List[Tuple[str, List[int]]] = []

        for region in regions:
            start_pos = int(region.padded_start) - 1 - reference_start_0based
            end_pos_exclusive = int(region.padded_end) - reference_start_0based
            original_sequence = round_data["reference"][start_pos:end_pos_exclusive]
            seqs = self.get_variant_sequence_per_region(
                original_sequence=original_sequence,
                truth_variants=truth_variants,
                region=region,
            )
            variant_sequences.append(seqs)
        return variant_sequences
    
    def check_positions(self, active_probability: list, threshold: float, candidated_positions: Set[int]):
        """Check if the positions are in the active probability."""
        okay_cnt = 0
        count_cnt = 0
        cand_cnt = 0
        cand_okay_cnt = 0
        for pos, prob in active_probability:
            if prob < threshold:
                continue
            flag = 0
            if pos in self.start_variant_positions:
                okay_cnt += 1
                flag = 1
            if pos in candidated_positions:
                cand_cnt += 1
                flag += 1
            
            count_cnt += 1
            cand_okay_cnt += flag//2

        truth_cnt = len(self.start_variant_positions)
        print(f"okay_ratio: {okay_cnt}/{count_cnt}={okay_cnt / count_cnt:.4f}, truth_ratio: {okay_cnt}/{truth_cnt}={okay_cnt / truth_cnt:.4f}")
        print(f"cand_ratio: {cand_okay_cnt}/{cand_cnt}={cand_okay_cnt / cand_cnt:.4f}, truth_ratio: {cand_okay_cnt}/{truth_cnt}={cand_okay_cnt / truth_cnt:.4f}")
        print(f"threshold_quality: {cand_cnt / len(candidated_positions):.4f}")

    def check_start_positions(self, candidated_positions: Set[int]):
        """Check if the start positions are in the candidated positions."""
        truth_cnt = len(self.start_variant_positions)
        cand_cnt = len(candidated_positions)
        cand_okay_cnt = 0
        for pos in candidated_positions:
            if pos in self.start_variant_positions:
                cand_okay_cnt += 1
        print(f"cand_ratio: {cand_okay_cnt}/{cand_cnt}={cand_okay_cnt / cand_cnt:.4f}, truth_ratio: {cand_okay_cnt}/{truth_cnt}={cand_okay_cnt / truth_cnt:.4f}")

    def _truth_allele_keys(self) -> Set[Tuple[str, int, str, str]]:
        """Truth ALT alleles as (contig, POS_1based, REF, ALT), skipping symbolic alts."""
        keys: Set[Tuple[str, int, str, str]] = set()
        for variant in self.truth_data:
            contig = str(variant.contig)
            pos1 = int(variant.start) + 1  # pysam 0-based → VCF/Event 1-based
            ref = (variant.ref or "").upper()
            if not ref:
                continue
            # Only alleles the sample carries: multi-allelic truth records list
            # alternates that are not in the genotype, and hap.py ignores them.
            gt = next(iter(variant.samples.values()))["GT"] if len(variant.samples) else None
            carried = {a for a in (gt or ()) if a}
            for index, alt in enumerate(variant.alts or (), start=1):
                if not alt or "<" in alt or "[" in alt or "]" in alt:
                    continue
                if gt is not None and index not in carried:
                    continue
                keys.add((contig, pos1, ref, str(alt).upper()))
        return keys

    @staticmethod
    def _collect_event_keys(
        haplotype_events_per_region: Sequence[Mapping[int, Mapping[int, Event]]],
    ) -> Tuple[Set[Tuple[str, int, str, str]], Set[int], int, int]:
        """
        Flatten EventMaps → unique allele keys + 1-based starts.

        Returns (allele_keys, start_positions_1based, n_event_instances, n_haps_with_events).
        """
        keys: Set[Tuple[str, int, str, str]] = set()
        starts: Set[int] = set()
        n_instances = 0
        n_haps = 0
        for region_maps in haplotype_events_per_region:
            for _hi, emap in region_maps.items():
                if not emap:
                    continue
                n_haps += 1
                for _start, event in emap.items():
                    n_instances += 1
                    key = (
                        str(event.contig),
                        int(event.start),
                        str(event.ref).upper(),
                        str(event.alt).upper(),
                    )
                    keys.add(key)
                    starts.add(int(event.start))
        return keys, starts, n_instances, n_haps

    @staticmethod
    def _filter_haplotype_events_per_region(
        haplotype_events_per_region: Sequence[Mapping[int, Mapping[int, Event]]],
        focus_regions: Optional[Union[Set[int], Sequence[int]]] = None,
    ) -> List[Dict[int, Dict[int, Event]]]:
        """
        Drop EventMaps for focus region indices; keep non-focus regions intact.

        Region list length/order is preserved: focus slots become ``{}`` so
        region indices stay aligned with ``active_regions``.

        ``focus_regions=None`` or empty → keep all regions (no filtering).
        """
        focus = {int(i) for i in focus_regions} if focus_regions else set()
        out: List[Dict[int, Dict[int, Event]]] = []
        for i, region_maps in enumerate(haplotype_events_per_region):
            if i in focus:
                out.append({})
                continue
            # Shallow-copy hap → EventMap so callers cannot mutate the source.
            kept: Dict[int, Dict[int, Event]] = {}
            for hi, emap in region_maps.items():
                if emap:
                    kept[int(hi)] = dict(emap)
            out.append(kept)
        return out

    def check_haplotype_events_vs_truth(
        self,
        haplotype_events_per_region: Sequence[Mapping[int, Mapping[int, Event]]],
        focus_regions: Optional[Union[Set[int], Sequence[int]]] = None,
    ) -> Tuple[Tuple[Set[Event], Set[Event]], Tuple[Set[Event], Set[Event]]]:
        """
        Compare assembled haplotype EventMaps against truth VCF alleles.

        Returns
        -------
        (truth_events, removed_events)
            truth_events   = (snp_events, indel_events) matching truth
            removed_events = (snp_events, indel_events) present on haplotypes
                             but absent from truth (extras / false alleles)

        ``focus_regions`` indices are cleared before scoring. Pass ``None`` to
        score all regions.
        """
        truth_alleles = self._truth_allele_keys()
        snp_truth_alleles_cnt = sum(
            1 for _c, _p, ref, alt in truth_alleles if len(ref) == 1 and len(alt) == 1
        )
        indel_truth_alleles_cnt = len(truth_alleles) - snp_truth_alleles_cnt

        filtered = self._filter_haplotype_events_per_region(
            haplotype_events_per_region, focus_regions
        )

        # Unique haplotype alleles as Events, keyed by (contig, POS, REF, ALT).
        by_key: Dict[Tuple[str, int, str, str], Event] = {}
        for region_maps in filtered:
            for emap in region_maps.values():
                for event in emap.values():
                    key = (
                        str(event.contig),
                        int(event.start),
                        str(event.ref).upper(),
                        str(event.alt).upper(),
                    )
                    if key not in by_key:
                        by_key[key] = event

        truth_snp: Set[Event] = set()
        truth_indel: Set[Event] = set()
        removed_snp: Set[Event] = set()
        removed_indel: Set[Event] = set()
        for key, event in by_key.items():
            bucket = (
                (truth_snp if event.is_snp else truth_indel)
                if key in truth_alleles
                else (removed_snp if event.is_snp else removed_indel)
            )
            bucket.add(event)

        n_event_alleles = len(by_key)
        n_allele_hit = len(truth_snp) + len(truth_indel)
        print(
            f"haplotype-events: \n"
            f"  n_truth_alleles: {len(truth_alleles)}\n"
            f"      indel_truth_alleles_cnt: {indel_truth_alleles_cnt}\n"
            f"      snp_truth_alleles_cnt: {snp_truth_alleles_cnt}\n"
            f"  n_event_alleles: {n_event_alleles}\n"
            f"      indel_event_alleles_cnt: "
            f"{sum(1 for e in by_key.values() if not e.is_snp)}\n"
            f"      snp_event_alleles_cnt: "
            f"{sum(1 for e in by_key.values() if e.is_snp)}\n"
            f"  n_allele_hit: {n_allele_hit}\n"
            f"      indel_alleles_hit_cnt: {len(truth_indel)}\n"
            f"      snp_alleles_hit_cnt: {len(truth_snp)}\n"
            f"  n_allele_extra: {len(removed_snp) + len(removed_indel)}\n"
            f"      indel_alleles_extra_cnt: {len(removed_indel)}\n"
            f"      snp_alleles_extra_cnt: {len(removed_snp)}\n"
        )
        return (truth_snp, truth_indel), (removed_snp, removed_indel)
    
    def check_truth_event(self, event: Event) -> bool:
        """
        Return True if ``event`` matches a truth ALT allele.

        Match key is ``(contig, POS_1based, REF, ALT)`` (case-insensitive bases),
        same as ``check_haplotype_events_vs_truth`` / ``_truth_allele_keys``.
        """
        cache = getattr(self, "_truth_allele_key_cache", None)
        if cache is None:
            cache = self._truth_allele_keys()
            self._truth_allele_key_cache = cache
        key = (
            str(event.contig),
            int(event.start),
            str(event.ref).upper(),
            str(event.alt).upper(),
        )
        return key in cache


def _event_allele_key(event: Event) -> Tuple[str, int, str, str]:
    return (
        str(event.contig),
        int(event.start),
        str(event.ref).upper(),
        str(event.alt).upper(),
    )


def _region_allele_keys(
    region_maps: Mapping[int, Mapping[int, Event]],
) -> Set[Tuple[str, int, str, str]]:
    """Unique (contig, POS, REF, ALT) alleles from one region's EventMaps."""
    keys: Set[Tuple[str, int, str, str]] = set()
    for emap in region_maps.values():
        for event in emap.values():
            keys.add(_event_allele_key(event))
    return keys


def _region_events_by_allele_key(
    region_maps: Mapping[int, Mapping[int, Event]],
) -> Dict[Tuple[str, int, str, str], Event]:
    """First Event seen for each allele key in a region."""
    by_key: Dict[Tuple[str, int, str, str], Event] = {}
    for emap in region_maps.values():
        for event in emap.values():
            key = _event_allele_key(event)
            if key not in by_key:
                by_key[key] = event
    return by_key


def intersect_haplotype_events_per_region(
    events_a: Sequence[Mapping[int, Mapping[int, Event]]],
    events_b: Sequence[Mapping[int, Mapping[int, Event]]],
) -> List[Dict[int, Dict[int, Event]]]:
    """
    Per-region allele intersection of two haplotype-event runs.

    Same active-region index is paired (padding differs, cuts do not). Keeps
    alleles present in **both** runs. Returned shape matches
    ``_events_from_trimmed_haplotypes`` / ``check_haplotype_events_vs_truth``:
    ``List[Dict[hap_index, Dict[event_start, Event]]]``. Multi-allelic sites
    get one synthetic haplotype per shared allele so starts do not collide.
    """
    n = min(len(events_a), len(events_b))
    out: List[Dict[int, Dict[int, Event]]] = []
    n_shared_alleles = 0
    n_regions_nonempty = 0

    for i in range(n):
        by_a = _region_events_by_allele_key(events_a[i])
        keys_b = _region_allele_keys(events_b[i])
        shared_keys = sorted(set(by_a) & keys_b)
        if not shared_keys:
            out.append({})
            continue
        n_regions_nonempty += 1
        n_shared_alleles += len(shared_keys)
        # One hap per allele so multi-allelic same-start events are preserved.
        region_out: Dict[int, Dict[int, Event]] = {}
        for hi, key in enumerate(shared_keys):
            event = by_a[key]
            region_out[hi] = {int(event.start): event}
        out.append(region_out)

    # Trailing unpaired regions contribute nothing to the intersection.
    for _ in range(n, max(len(events_a), len(events_b))):
        out.append({})

    print(
        f"intersect haplotype-events: paired={n} "
        f"regions_with_shared={n_regions_nonempty} "
        f"shared_allele_instances={n_shared_alleles}"
    )
    return out


