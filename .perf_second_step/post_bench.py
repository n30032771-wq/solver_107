"""
Offline (no Java) replay of second_step's post-assembly loop, using the
haplotypes captured from a real baseline run. Times each stage and dumps every
intermediate so two implementations can be compared exactly.

usage: post_bench.py <impl_root> <out.pkl>
"""

import dataclasses
import pickle
import sys
import time
from pathlib import Path

impl_root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(impl_root / "tests"))
sys.path.insert(0, str(impl_root))

import pysam  # noqa: E402
from gatk_hc.assembly_regions import AssemblyRegionResult  # noqa: E402
from gatk_hc.genotyping import _events_from_trimmed_haplotypes  # noqa: E402
from gatk_hc.haplotypes import AssembledHaplotype  # noqa: E402
from gatk_hc.pair_hmm import from_AssembledHaplotype_to_TrimmedHaplotype  # noqa: E402
import gatk_hc.events as events_mod  # noqa: E402
from test_method import events_filtering_in_region  # noqa: E402

assert Path(events_mod.__file__).resolve().is_relative_to(impl_root), events_mod.__file__

S = Path("/home/trong/PC/solver/.perf_second_step")
base = pickle.load(open(S / "results" / "base_w7_run2.pkl", "rb"))["fingerprint"]
state = pickle.load(open(S / "state" / "state.pkl", "rb"))
regions = [AssemblyRegionResult(*t) for t in base["active_regions"]]
haps = [[AssembledHaplotype(*t) for t in hs] for hs in base["assembly.haplotypes_per_region"]]

t_ev = t_fl = 0.0
all_events, all_filtered = [], []
with pysam.FastaFile(str(state["round_input_data_path"]["reference_path"])) as fasta:
    for ar, region_haps in zip(regions, haps):
        trimmed = from_AssembledHaplotype_to_TrimmedHaplotype(
            region_haps, ar, contig_length=fasta.get_reference_length(ar.chrom)
        )
        t = time.perf_counter()
        events = _events_from_trimmed_haplotypes(trimmed, fasta)
        t_ev += time.perf_counter() - t
        t = time.perf_counter()
        filtered = events_filtering_in_region(region=ar, n_haplotypes=len(trimmed), hap_events=events)
        t_fl += time.perf_counter() - t
        all_events.append([(hi, [(k, dataclasses.astuple(e)) for k, e in em.items()]) for hi, em in events.items()])
        all_filtered.append([dataclasses.astuple(e) for e in filtered])

print(f"{impl_root.name:<16s} _events_from_trimmed_haplotypes={t_ev:.2f}s  events_filtering_in_region={t_fl:.2f}s  "
      f"haps={sum(len(h) for h in haps)} events={sum(len(em) for r in all_events for _, em in r)} filtered={sum(len(f) for f in all_filtered)}")
pickle.dump({"events": all_events, "filtered": all_filtered}, open(sys.argv[2], "wb"), protocol=pickle.HIGHEST_PROTOCOL)
