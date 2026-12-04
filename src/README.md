# Exact GATK 4.5.0.0 HaplotypeCaller (Python driver)

This package **does not re-implement** HaplotypeCaller heuristics in Python.

It runs the **official Broad GATK 4.5.0.0** `HaplotypeCaller`, so:

- algorithms
- processing logic
- parameter handling
- output behavior

match the GATK **4.5.0.0** release exactly.

The earlier approximate pure-Python HC was removed because it was **not** source- or output-compatible.

## Exactness contract

| Layer | What runs |
|-------|-----------|
| Variant calling | `gatk-package-4.5.0.0-local.jar` → `HaplotypeCaller` |
| Python role | CLI forwarder + optional interval scatter/gather |
| Scatter/gather | Each shard = full GATK HC; merge via GATK `GatherVcfs` |

Source of the engine: [broadinstitute/gatk @ 4.5.0.0](https://github.com/broadinstitute/gatk/releases/tag/4.5.0.0)

## Setup

1. Place the official release zip at:

   `vendor/gatk-4.5.0.0.zip`

   Download: https://github.com/broadinstitute/gatk/releases/download/4.5.0.0/gatk-4.5.0.0.zip

2. Requires **Java 17+** (GATK 4.5).

```bash
cd gatk_hc_python
pip install -e .
```

## Usage

```bash
python -m gatk_hc HaplotypeCaller \
  -R reference.fasta \
  -I input.bam \
  -O output.vcf.gz \
  -L chr1:1-1000000
```

All GATK HC flags are passed through unchanged.

### Performance (semantics-preserving)

```bash
# Larger heap (does not change calls)
python -m gatk_hc HaplotypeCaller --hc-java-options '-Xmx16g -XX:+UseG1GC' \
  -R ref.fa -I in.bam -O out.vcf.gz -L intervals.list

# Parallel shards over multiple -L intervals (each shard = exact GATK HC)
python -m gatk_hc HaplotypeCaller --hc-jobs 8 \
  -R ref.fa -I in.bam -O out.vcf.gz \
  -L chr1:1-10M -L chr1:10M-20M -L chr2
```

Python-only flags (stripped before GATK): `--hc-jobs`, `--hc-java-options`, `--hc-scratch-dir`, `--hc-verbose`.

## Why not a pure-Python rewrite?

The HC package alone is ~21k LOC and depends on Hellbender (PairHMM/GKL natives, genotyper AF calculator, assembly graphs, GVCF writer, annotations, …). A hand-ported Python clone cannot guarantee exact compatibility. This driver uses the **same bytecode** as Broad’s 4.5.0.0 release.
