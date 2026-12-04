"""Minos ADV2 scoring: hap.py metrics → AdvancedScorer v2 (validator formula)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Union

# SN_107_test ships HappyScorer / AdvancedScorer (validator-identical).
_SN107 = Path(os.environ.get("SN107_ROOT", "/home/trong/PC/SN_107_test")).resolve()
if str(_SN107) not in sys.path:
    sys.path.insert(0, str(_SN107))

from utils.scoring import (  # noqa: E402
    AdvancedScorer,
    HappyScorer,
    difficulty_class_counts,
    parse_happy_vcf,
)
from utils import scoring_version as scoring_version_util  # noqa: E402

PathLike = Union[str, Path]

HAPPY_DIGEST = (
    "genonet/hap-py@sha256:03acabe84bbfba35f5a7234129d524c563f5657e1f21150a2ea2797f8e6d05f2"
)
HAPPY_TAG = "genonet/hap-py:0.3.15"
REF_ROOT = _SN107 / "datasets" / "reference"


def _p(path: PathLike) -> Path:
    return Path(path).expanduser().resolve()


def _region_string_from_truth(truth_vcf: Path) -> str:
    """Prefer sibling region.txt; else first contig span in the truth VCF."""
    region_txt = truth_vcf.parent / "region.txt"
    if region_txt.is_file():
        return region_txt.read_text(encoding="utf-8").strip()

    import pysam

    with pysam.VariantFile(str(truth_vcf)) as vf:
        chrom = None
        start = None
        end = None
        for rec in vf.fetch():
            if chrom is None:
                chrom = rec.contig
                start = int(rec.pos) - 1
                end = int(rec.stop)
            else:
                if rec.contig != chrom:
                    break
                end = max(end or 0, int(rec.stop))
        if chrom is None or start is None or end is None:
            raise ValueError(f"Cannot infer region from empty truth VCF: {truth_vcf}")
        return f"{chrom}:{start + 1}-{end}"


def _resolve_reference(region: str) -> Path:
    chrom = region.split(":")[0]
    ref = REF_ROOT / chrom / f"{chrom}.fa"
    if not ref.is_file():
        raise FileNotFoundError(f"Reference not found: {ref}")
    return ref


def _sdf_seqdata_bytes(sdf_dir: Path) -> int:
    return sum(p.stat().st_size for p in sdf_dir.glob("seqdata*") if p.is_file())


def _fasta_residue_count(ref_path: Path) -> Optional[int]:
    """Declared contig length from ``.fai`` when present (None if unavailable)."""
    fai = Path(str(ref_path) + ".fai")
    if not fai.is_file():
        return None
    try:
        return int(fai.read_text().split("\t", 2)[1])
    except (OSError, IndexError, ValueError):
        return None


def _sdf_looks_complete(sdf_dir: Path, ref_path: Path) -> bool:
    """
    RTG packs ~2 bits/base; a full human chrom SDF is tens of MB.
    Truncated local copies often stop at a single 512 KiB ``seqdata0`` while the
    metadata still claims the full contig length — vcfeval then dies with
    ``IndexOutOfBoundsException`` reading the SDF.
    """
    seq_bytes = _sdf_seqdata_bytes(sdf_dir)
    if seq_bytes <= 0:
        return False
    n_res = _fasta_residue_count(ref_path)
    if n_res is None:
        # Without .fai, only reject the known truncated 512 KiB stub size.
        return seq_bytes > 600_000
    # DNA SDF ≈ n/4 bytes packed; require at least ~50% of that to catch stubs.
    return seq_bytes >= max(600_000, (n_res // 8))


def _rebuild_sdf(ref_path: Path, sdf_dir: Path) -> Path:
    """Run ``rtg format`` into ``sdf_dir`` (replacing any truncated copy)."""
    import shutil

    image = _pick_happy_image()
    parent = sdf_dir.parent
    name = sdf_dir.name
    if sdf_dir.exists():
        broken = parent / f"{name}.broken"
        if broken.exists():
            shutil.rmtree(broken)
        sdf_dir.rename(broken)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "rtg",
        "-e",
        "RTG_MEM=8g",
        "-v",
        f"{parent}:/data/ref",
        image,
        "format",
        "-o",
        f"/data/ref/{name}",
        f"/data/ref/{ref_path.name}",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    if not sdf_dir.is_dir() or not _sdf_looks_complete(sdf_dir, ref_path):
        raise RuntimeError(f"Failed to rebuild RTG SDF at {sdf_dir}")
    return sdf_dir


def _resolve_sdf(region: str, ref_path: Path) -> Path:
    chrom = region.split(":")[0]
    candidates = (
        REF_ROOT / chrom / f"{chrom}.sdf",
        REF_ROOT / f"{chrom}.sdf",
        ref_path.parent / f"{chrom}.sdf",
    )
    for cand in candidates:
        if cand.is_dir() and _sdf_looks_complete(cand, ref_path):
            return cand
    # Prefer rebuilding beside the FASTA when every candidate is missing/truncated.
    target = ref_path.parent / f"{chrom}.sdf"
    for cand in candidates:
        if cand.is_dir():
            target = cand
            break
    n_res = _fasta_residue_count(ref_path)
    # Refuse to format from an obviously truncated FASTA (local 1 MiB stubs).
    if n_res is not None and ref_path.stat().st_size < max(1_000_000, n_res // 4):
        raise FileNotFoundError(
            f"RTG SDF for {chrom} is truncated and FASTA looks incomplete: {ref_path}"
        )
    return _rebuild_sdf(ref_path, target)


def _resolve_mutations(truth_vcf: Path) -> Optional[Path]:
    cand = truth_vcf.parent / "mutations.vcf.gz"
    return cand if cand.is_file() else None


def _ensure_query_index(query_vcf: Path) -> None:
    """Ensure .tbi/.csi exists next to the query VCF (hap.py requires it)."""
    if Path(str(query_vcf) + ".tbi").is_file() or Path(str(query_vcf) + ".csi").is_file():
        return
    import pysam

    # Prefer CSI for large contigs; tabix works for compressed VCF.
    pysam.tabix_index(str(query_vcf), preset="vcf", force=True)


def _pick_happy_image() -> str:
    for image in (HAPPY_DIGEST, HAPPY_TAG):
        try:
            subprocess.run(
                ["docker", "image", "inspect", image],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return image
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
    return HAPPY_TAG


def _resolve_scoring_version(override: Optional[str] = None) -> str:
    if override:
        return scoring_version_util.normalise(override) or scoring_version_util.V2
    try:
        with urllib.request.urlopen(
            "https://api.theminos.ai/scoring/network-config",
            timeout=15,
        ) as resp:
            live = json.loads(resp.read().decode()).get("scoring_version")
            return scoring_version_util.resolve({"scoring_version": live})
    except Exception:
        try:
            return scoring_version_util.resolve(None)
        except Exception:
            return scoring_version_util.V2


def _snp_indel_block(metrics: Dict[str, Any], kind: str) -> Dict[str, Any]:
    return {
        "f1": float(metrics.get(f"f1_{kind}", 0.0) or 0.0),
        "precision": float(metrics.get(f"precision_{kind}", 0.0) or 0.0),
        "recall": float(metrics.get(f"recall_{kind}", 0.0) or 0.0),
        "tp": float(metrics.get(f"tp_{kind}", 0.0) or 0.0),
        "fp": float(metrics.get(f"fp_{kind}", 0.0) or 0.0),
        "fn": float(metrics.get(f"fn_{kind}", 0.0) or 0.0),
        "truth_total": float(metrics.get(f"truth_total_{kind}", 0.0) or 0.0),
        "query_total": float(metrics.get(f"query_total_{kind}", 0.0) or 0.0),
    }


def adv2_scoring_machine(
    output_vcf: PathLike,
    truth_vcf: PathLike,
    truth_vcf_index: PathLike | None = None,
    *,
    region: str | None = None,
    reference_fasta: PathLike | None = None,
    reference_sdf: PathLike | None = None,
    mutations_vcf: PathLike | None = None,
    scoring_version: str | None = None,
    work_dir: PathLike | None = None,
) -> Dict[str, Any]:
    """
    Score ``output_vcf`` against ``truth_vcf`` with hap.py + AdvancedScorer.

    Prefers ADV2 (difficulty-weighted core + germline FP) when
    ``scoring_version`` resolves to v2; otherwise ADV1. Prints SNP / INDEL / ADV
    like practice mode and returns an evidence dict.

    Paths for region / reference / SDF / mutations are inferred from the truth
    VCF's round directory when omitted (signature matches the test call site).
    ``truth_vcf_index`` is accepted for API symmetry; hap.py opens the truth via
    its own index next to the file.
    """
    del truth_vcf_index  # hap.py / pysam locate .tbi beside truth_vcf

    query = _p(output_vcf)
    truth = _p(truth_vcf)
    if not query.is_file():
        raise FileNotFoundError(f"Query VCF not found: {query}")
    if not truth.is_file():
        raise FileNotFoundError(f"Truth VCF not found: {truth}")

    region_str = region or _region_string_from_truth(truth)
    ref = _p(reference_fasta) if reference_fasta else _resolve_reference(region_str)
    sdf = _p(reference_sdf) if reference_sdf else _resolve_sdf(region_str, ref)
    mut: Optional[Path]
    if mutations_vcf is not None:
        mut = _p(mutations_vcf)
    else:
        mut = _resolve_mutations(truth)

    out_root = _p(work_dir) if work_dir else query.parent / "adv2_score"
    out_root.mkdir(parents=True, exist_ok=True)

    # hap.py writes next to the query path; stage a copy under work_dir so
    # intermediate artifacts do not clutter the caller's output tree when
    # the query already lives elsewhere.
    staged_query = out_root / query.name
    if staged_query.resolve() != query.resolve():
        import shutil

        shutil.copy2(query, staged_query)
        for idx_suf in (".tbi", ".csi"):
            src_idx = Path(str(query) + idx_suf)
            if src_idx.is_file():
                shutil.copy2(src_idx, Path(str(staged_query) + idx_suf))
    _ensure_query_index(staged_query)

    version = _resolve_scoring_version(scoring_version)
    happy_image = _pick_happy_image()

    metrics = HappyScorer(docker_image=happy_image).score_vcf(
        truth_vcf=str(truth),
        query_vcf=str(staged_query),
        reference_fasta=str(ref),
        confident_bed=None,
        region=region_str,
        reference_sdf=str(sdf),
        mutations_vcf=str(mut) if mut else None,
    )
    if metrics is None:
        raise RuntimeError("hap.py returned no metrics (docker/image/VCF failure?)")

    advanced_v1 = float(AdvancedScorer.compute_advanced_score(metrics))
    advanced_v2: Optional[float] = None
    advanced = advanced_v1
    label = scoring_version_util.scorer_name(version)

    if version == scoring_version_util.V2:
        happy_vcf = metrics.get("happy_vcf_path")
        if not happy_vcf or not Path(str(happy_vcf)).is_file():
            # HappyScorer writes <query_stem>*.vcf.gz next to the staged query.
            for summary in sorted(out_root.glob("*.summary.csv")):
                cand = Path(str(summary).replace(".summary.csv", ".vcf.gz"))
                if cand.is_file() and cand.resolve() != staged_query.resolve():
                    happy_vcf = str(cand)
                    break
        if not happy_vcf or not Path(str(happy_vcf)).is_file():
            raise RuntimeError("scoring_version=v2 but hap.py annotated VCF missing")
        records = parse_happy_vcf(str(happy_vcf), truth_vcf_path=str(truth))
        if records is None:
            raise RuntimeError("Could not parse hap.py VCF for v2 (is pysam installed?)")
        # Prints per-class TP/FP/FN, Germline FP, and Score (same as compare_gatk_configs).
        v2 = AdvancedScorer.compute_score_v2(
            metrics, difficulty_class_counts(records)
        )
        if v2 is None:
            raise RuntimeError("ADV2 declined to score (missing class_counts / fp_per_target)")
        advanced_v2 = float(v2)
        advanced = advanced_v2

    snp = _snp_indel_block(metrics, "snp")
    indel = _snp_indel_block(metrics, "indel")
    combined_final = advanced / 100.0
    valid_range = (
        isinstance(combined_final, float)
        and combined_final == combined_final
        and 0.0 < combined_final <= 1.0
    )
    zero_input = (
        snp["f1"] == 0.0
        and indel["f1"] == 0.0
        and 0.24999 <= combined_final <= 0.25001
    )
    would_record = valid_range and not zero_input

    evidence: Dict[str, Any] = {
        "tool": "gatk",
        "region": region_str,
        "scoring_version": version,
        "SNP": snp,
        "INDEL": indel,
        "ADV": {
            "advanced_score": advanced,
            "combined_final": combined_final,
            "advanced_v1": advanced_v1,
            "advanced_v2": advanced_v2,
            "label": label,
            "would_record": would_record,
            "zero_input_discarded": zero_input,
        },
        "artifacts": {
            "query_vcf": str(query),
            "truth_vcf": str(truth),
            "work_dir": str(out_root),
            "happy_vcf": metrics.get("happy_vcf_path"),
            "mutations_vcf": str(mut) if mut else None,
        },
        "metrics": {k: v for k, v in metrics.items() if k != "happy_vcf_path"},
    }
    (out_root / "evidence.json").write_text(
        json.dumps(evidence, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return evidence
