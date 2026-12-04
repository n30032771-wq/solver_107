# Official GATK 4.5.0.0

Place the Broad release archive here:

- File: `gatk-4.5.0.0.zip`
- URL: https://github.com/broadinstitute/gatk/releases/download/4.5.0.0/gatk-4.5.0.0.zip

On first run, `gatk_hc` extracts it to `gatk-4.5.0.0/` automatically.

## Dump-tool overlay

`gatk_dump_launcher` + `gatk-dump-overlay.jar` put patched Dump* classes
(e.g. `DumpPairHMMLikelihoods` haplotype inject) first on the classpath when
talking to the installDist GATK under `/home/trong/PC/gatk`.
