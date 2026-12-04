"""
Offline evaluation of assembly_region_padding / min_pruning (never run by the miner).

    python indel_grid.py prep  ROUND_ID [ROUND_ID ...]
    python indel_grid.py grid  ROUND_ID PAD:PRUNE[:DANGLE] [...]
    python indel_grid.py missed ROUND_ID CONFIG_TAG
    python indel_grid.py score ROUND_ID [ROUND_ID ...]

``prep`` runs the truth-free front of ``new_test._run_pipeline`` once (filter,
candidates, activity, threshold search, clipping) and caches what
``second_step`` needs under ``logs/indel_grid/ROUND_ID``.

``grid`` assembles the cached round at each ``PAD:PRUNE[:DANGLE]`` and stores
the alleles the haplotypes carry. ``PAD`` may be ``base`` (the padding
``get_region_and_padding`` gives); ``auto:auto`` takes what
``assembly_tuning.choose_assembly_params`` picks. Truth is not read.

``score`` is the only step that opens the truth VCF. It compares every stored
allele set with the truth alleles the sample carries.
"""

from __future__ import annotations

import os
import pickle
import resource
import shutil
import sys
import time
from pathlib import Path

import pysam

import test_connect  # noqa: F401  (puts the package on sys.path)
import new_test as nt
import test_method as tm
from gatk_hc import haplotypes as hp
from gatk_hc.tempfiles import cleanup_registered, mkdtemp

CACHE = Path(__file__).resolve().parent / "logs" / "indel_grid"
JOPTS = "-Xmx768m -XX:+UseSerialGC -XX:ActiveProcessorCount=1"
WORKERS = max(1, (os.cpu_count() or 1) * 2 // 3)

# The miner settings second_step runs with (new_test._run_pipeline).
MAPQ, MRPAS = 40, 5
MAX_HAPLOTYPES = 50
MIN_DANGLING = 20
RECOVER_ALL_DANGLING = False


def _child_cpu() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def _trim(pos: int, ref: str, alt: str):
    """Minimal (pos, ref, alt): shared suffix dropped first, then shared prefix."""
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    return pos, ref, alt


def _is_snp(key) -> bool:
    return len(key[1]) == 1 and len(key[2]) == 1


# ── prep ─────────────────────────────────────────────────────────────────────

def prep(round_id: str) -> None:
    out = CACHE / round_id
    if (out / "state.pkl").is_file():
        print(f"{round_id}: cached")
        return
    out.mkdir(parents=True, exist_ok=True)
    paths = nt.get_round_input_data_path(round_id)
    region = paths["region"]
    ref = paths["reference_path"]
    interval = f"{region['chr']}:{region['start']}-{region['end']}"
    t0 = time.time()

    filtered = mkdtemp(prefix="gatk_hc_filt_") / "filtered.bam"
    nt.filter_reads_by_mapq_and_mrpas(
        paths["bam_path"], paths["bam_bai_path"], MAPQ, MRPAS,
        intervals=[interval], output_bam=filtered, materialize_reads=False,
    )
    clipped = filtered.with_name("clipped.bam")
    clip_job = nt.start_clip_bam(filtered, clipped)

    reads = nt.load_detached_reads(filtered)
    n_reads = len(reads)
    mbq = 30
    cand = nt.get_candidated_positions(
        reads=reads, reference_path=ref, region=region,
        min_base_quality_score=mbq, heterozygosity=2e-07,
    )
    if len(cand) < 10000:
        mbq = 20
        cand = nt.get_candidated_positions(
            reads=reads, reference_path=ref, region=region,
            min_base_quality_score=mbq, heterozygosity=5e-09,
        )
    reads = None

    activity = nt.calculate_active_probability(
        min_base_quality_score=mbq, reference_path=ref, region=region,
        heterozygosity=0.01, num_workers=WORKERS, java_options=JOPTS,
        bam_path=filtered, min_mapping_quality=MAPQ,
        max_reads_per_alignment_start=MRPAS,
    )
    active_probs = sorted(activity["probs"].items(), key=lambda x: x[0])
    lo, hi = 0.015, 0.04
    for _ in range(20):
        mid = (lo + hi) / 2
        if (
            nt.get_region_cnt(active_probs, mid) < 10000
            or nt.get_quality_of_act_prob(active_probs, cand, mid) < 0.98
        ):
            hi = mid
        else:
            lo = mid
    threshold = lo
    cand_rebuilt = nt.rebuild_candidated_positions(cand, threshold, active_probs)

    clipped_reads = nt.load_clipped_reads(clip_job)
    if not clipped.is_file():
        hp._write_reads_bam(clipped_reads, clipped)
    del clipped_reads

    sizes = tm.get_region_and_padding(active_probs, threshold)
    contig_len = nt.contig_length_from_fasta(ref, region["chr"])

    for src, name in ((filtered, "filtered.bam"), (clipped, "clipped.bam")):
        shutil.copy2(src, out / name)
        for side in (Path(str(src) + ".bai"), src.with_suffix(".bai")):
            if side.is_file():
                shutil.copy2(side, out / (name + ".bai"))
    state = {
        "round_id": round_id, "region": region, "reference_path": str(ref),
        "mbq": mbq, "threshold": threshold, "active_probs": active_probs,
        "candidates": cand, "candidates_rebuilt": cand_rebuilt,
        "sizes": sizes, "contig_len": contig_len, "n_reads": n_reads,
    }
    with open(out / "state.pkl", "wb") as fh:
        pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
    cleanup_registered()
    print(
        f"{round_id}: reads={n_reads} mbq={mbq} cand={len(cand)} thr={threshold:.5f} "
        f"sizes={sizes} in {time.time() - t0:.0f}s",
        flush=True,
    )


def _state(round_id: str) -> dict:
    with open(CACHE / round_id / "state.pkl", "rb") as fh:
        return pickle.load(fh)


# ── grid ─────────────────────────────────────────────────────────────────────

def _run_config(
    state: dict, round_dir: Path, padding: int, pruning: int, dangling: int = MIN_DANGLING
) -> dict:
    region = state["region"]
    ref = state["reference_path"]
    sizes = state["sizes"]
    regions = nt.cut_assembly_regions(
        region=region, probs=dict(state["active_probs"]), threshold=state["threshold"],
        min_region_size=sizes["min_region_size"], max_region_size=sizes["max_region_size"],
        padding=padding, contig_length=state["contig_len"],
    )
    interval = f"{region['chr']}:{int(region['start'])}-{int(region['end'])}"
    work_dir = hp.mkdtemp(prefix="gatk_hc_haps_persist_")
    t0, cpu0 = time.perf_counter(), _child_cpu()
    haps, _h_tsv, _e_tsv = hp._assemble_haplotypes_batch(
        regions=regions, reads=None, reference_path=Path(ref), full_interval=interval,
        min_pruning=int(pruning), min_base_quality_score=int(state["mbq"]),
        recover_all_dangling_branches=RECOVER_ALL_DANGLING,
        min_dangling_branch_length=int(dangling),
        max_num_haplotypes_in_population=MAX_HAPLOTYPES,
        region_chunk_size=500, num_workers=WORKERS, java_options=JOPTS,
        work_dir=work_dir, bam_path=round_dir / "clipped.bam",
    )
    wall, cpu = time.perf_counter() - t0, _child_cpu() - cpu0

    assembled, kept = set(), set()
    n_haps = n_capped = 0
    with pysam.FastaFile(ref) as fasta:
        for i, ar in enumerate(regions):
            n_haps += len(haps[i])
            n_capped += len(haps[i]) >= MAX_HAPLOTYPES
            trimmed = nt.from_AssembledHaplotype_to_TrimmedHaplotype(
                haps[i], ar, contig_length=state["contig_len"]
            )
            events = nt._events_from_trimmed_haplotypes(trimmed, fasta)
            for emap in events.values():
                for ev in emap.values():
                    assembled.add(_trim(int(ev.start), str(ev.ref).upper(), str(ev.alt).upper()))
            for ev in nt.events_filtering_in_region(
                region=ar, n_haplotypes=len(trimmed), hap_events=events
            ):
                kept.add(_trim(int(ev.start), str(ev.ref).upper(), str(ev.alt).upper()))
    cleanup_registered()
    return {
        "padding": padding, "pruning": pruning, "dangling": int(dangling),
        "n_regions": len(regions),
        "n_haplotypes": n_haps, "n_regions_at_cap": n_capped,
        "wall": wall, "cpu": cpu, "assembled": assembled, "kept": kept,
        "active_spans": [(r.active_start, r.active_end) for r in regions],
    }


def grid(round_id: str, specs) -> None:
    state = _state(round_id)
    round_dir = CACHE / round_id
    for spec in specs:
        pad_s, prune_s, *rest = spec.split(":")
        dangling = int(rest[0]) if rest else MIN_DANGLING
        if pad_s == "auto":
            import assembly_tuning as at

            choice = at.choose_assembly_params(
                bam_path=round_dir / "filtered.bam",
                reference_path=state["reference_path"], region=state["region"],
                candidate_positions=state["candidates"],
                mutations_path=nt.get_round_input_data_path(round_id)["bam_path"].with_name(
                    "mutations.vcf.gz"
                ),
                min_base_quality_score=state["mbq"],
                max_assembly_region_size=state["sizes"]["max_region_size"],
                max_num_haplotypes_in_population=MAX_HAPLOTYPES,
                min_dangling_branch_length=MIN_DANGLING,
            )
            padding, pruning, tag = choice.assembly_region_padding, choice.min_pruning, "auto"
            dangling = choice.min_dangling_branch_length
            print("   ", "; ".join(choice.notes), flush=True)
        else:
            padding = state["sizes"]["padding"] if pad_s == "base" else int(pad_s)
            pruning = int(prune_s)
            tag = f"{padding}_{prune_s}" + (f"_d{dangling}" if dangling != MIN_DANGLING else "")
        out = round_dir / f"cfg_{tag}.pkl"
        if out.is_file() and pad_s != "auto":
            print(f"{round_id} pad={padding} prune={pruning}: cached", flush=True)
            continue
        res = _run_config(state, round_dir, padding, pruning, dangling)
        res["tag"] = tag
        with open(out, "wb") as fh:
            pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"{round_id} pad={padding:3d} prune={pruning} dangle={dangling} regions={res['n_regions']} "
            f"haps={res['n_haplotypes']} at_cap={res['n_regions_at_cap']} "
            f"kept_alleles={len(res['kept'])} wall={res['wall']:.1f}s cpu={res['cpu']:.0f}s",
            flush=True,
        )


# ── score (the only truth reader) ────────────────────────────────────────────

def _truth_alleles(round_id: str, region: dict):
    """Truth alleles the sample carries, minimal form; and every listed ALT as written."""
    path = nt.get_round_input_data_path(round_id)["truth_vcf"]
    carried, listed = set(), set()
    with pysam.VariantFile(str(path)) as vf:
        for v in vf.fetch(region["chr"], region["start"] - 1, region["end"]):
            sample = next(iter(v.samples.values()), None)
            used = {a for a in (sample["GT"] if sample is not None else ()) if a}
            for i, alt in enumerate(v.alts or (), 1):
                if not alt or "<" in alt or "[" in alt or "]" in alt or "*" in alt:
                    continue
                listed.add((v.pos, v.ref.upper(), alt.upper()))
                if i in used:
                    carried.add(_trim(v.pos, v.ref.upper(), alt.upper()))
    return carried, listed


def score(round_id: str) -> None:
    state = _state(round_id)
    carried, listed = _truth_alleles(round_id, state["region"])
    t_snp = sum(map(_is_snp, carried))
    t_indel = len(carried) - t_snp
    print(
        f"\n{round_id}  {state['region']['chr']}  carried truth alleles: "
        f"snp={t_snp} indel={t_indel} (listed ALTs: {len(listed)})  "
        f"mbq={state['mbq']} base_padding={state['sizes']['padding']}"
    )
    print(
        "  config            indel_hit  recall   snp_hit  recall  extra_indel extra_snp"
        "  assembled_indel  haps    at_cap  cpu_s"
    )
    configs = []
    for path in sorted((CACHE / round_id).glob("cfg_*.pkl")):
        with open(path, "rb") as fh:
            configs.append(pickle.load(fh))
    configs.sort(key=lambda c: (c["tag"] == "auto", c["pruning"], c["padding"], -c.get("dangling", MIN_DANGLING)))
    for c in configs:
        kept = c["kept"]
        hit = kept & carried
        h_snp = sum(map(_is_snp, hit))
        h_indel = len(hit) - h_snp
        extra = kept - carried
        x_snp = sum(map(_is_snp, extra))
        pre = c["assembled"] & carried
        pre_indel = sum(not _is_snp(k) for k in pre)
        name = f"pad={c['padding']} pr={c['pruning']} d={c.get('dangling', MIN_DANGLING)}" + ("*" if c["tag"] == "auto" else "")
        print(
            f"  {name:17s} {h_indel:8d}  {h_indel / max(1, t_indel):.4f}  {h_snp:8d}  "
            f"{h_snp / max(1, t_snp):.4f}  {len(extra) - x_snp:10d} {x_snp:9d}  "
            f"{pre_indel:14d}  {c['n_haplotypes']:6d}  {c['n_regions_at_cap']:6d}  {c['cpu']:5.0f}"
        )


def missed(round_id: str, tag: str) -> None:
    """Where the carried truth indels that one config misses are lost."""
    state = _state(round_id)
    carried, _ = _truth_alleles(round_id, state["region"])
    with open(CACHE / round_id / f"cfg_{tag}.pkl", "rb") as fh:
        c = pickle.load(fh)
    import bisect

    starts = [s for s, _ in c["active_spans"]]
    spans = c["active_spans"]
    cand = state["candidates"]

    def in_active(pos):
        i = bisect.bisect_right(starts, pos) - 1
        return i >= 0 and spans[i][0] <= pos <= spans[i][1]

    for label, pick in (("indel", lambda k: not _is_snp(k)), ("snp", _is_snp)):
        truth = [k for k in carried if pick(k)]
        lost = [k for k in truth if k not in c["kept"]]
        not_active = [k for k in lost if not in_active(k[0])]
        active = [k for k in lost if in_active(k[0])]
        assembled_dropped = [k for k in active if k in c["assembled"]]
        not_assembled = [k for k in active if k not in c["assembled"]]
        same_pos = {p for p, _, _ in c["kept"]}
        other_allele = [k for k in not_assembled if k[0] in same_pos]
        no_cand = [k for k in lost if (k[0] - 1) not in cand]
        print(
            f"{round_id} {tag} {label}: truth={len(truth)} missed={len(lost)} | "
            f"outside active regions={len(not_active)} | inside, not assembled={len(not_assembled)} "
            f"(of which another allele was assembled at the site={len(other_allele)}) | "
            f"assembled but filtered={len(assembled_dropped)} | missed and not a candidate position={len(no_cand)}"
        )
        if label == "indel":
            import collections

            sizes = collections.Counter()
            for _, r, a in not_assembled:
                d = abs(len(r) - len(a))
                sizes["1" if d == 1 else "2-3" if d <= 3 else "4-7" if d <= 7 else "8-19" if d < 20 else "20+"] += 1
            print(f"    inside-not-assembled by length: {dict(sizes)}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        for rid in args:
            prep(rid)
    elif cmd == "grid":
        grid(args[0], args[1:])
    elif cmd == "score":
        for rid in args:
            score(rid)
    elif cmd == "missed":
        missed(args[0], args[1])
    else:
        raise SystemExit(__doc__)
