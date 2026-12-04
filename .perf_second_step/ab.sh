#!/usr/bin/env bash
# Alternate baseline / optimized runs so machine-state drift hits both equally.
# usage: ab.sh <n_pairs> <tag_suffix>
S=/home/trong/PC/solver/.perf_second_step
NEW=/home/trong/PC/solver/gatk_hc_python
n="$1"; sfx="$2"
for i in $(seq 1 "$n"); do
  "$S/run_bench.sh" "$S/baseline" "base_${sfx}_$i" || echo "baseline run $i failed"
  "$S/run_bench.sh" "$NEW" "new_${sfx}_$i" || echo "optimized run $i failed"
done
for f in "$S"/results/base_${sfx}_*.log "$S"/results/new_${sfx}_*.log; do
  echo "== $(basename "$f")"
  grep -E 'second_step total|sandboxed=|java wall|_write_reads_bam|_events_from|events_filtering|watchdog|Traceback|Error' "$f"
done
