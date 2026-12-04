#!/usr/bin/env bash
# usage: run_bench.sh <impl_root> <tag> [extra bench.py args...]
# Runs bench.py with a memory watchdog that kills ONLY this benchmark's process
# group if MemAvailable drops below 1.2 GB (protects other work on the box),
# and samples per-JVM memory every 2s into results/<tag>.mem.
set -u
S=/home/trong/PC/solver/.perf_second_step
impl="$1"; tag="$2"; shift 2
export TMPDIR="$S/tmp"
export GATK_BIN=/home/trong/PC/solver/gatk_hc_python/vendor/gatk_dump_launcher
log="$S/results/$tag.log"
mem="$S/results/$tag.mem"
: > "$mem"

setsid python3 "$S/bench.py" "$impl" "$S/state" "$S/results/$tag.pkl" "$@" > "$log" 2>&1 &
pid=$!
min_avail=999999
max_java_anon=0
max_java_n=0
max_sum_anon=0
while [ -d "/proc/$pid" ]; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  [ "$avail" -lt "$min_avail" ] && min_avail=$avail
  n=0; sum=0
  for j in $(pgrep -s "$pid" -x java 2>/dev/null); do
    anon=$(awk '/RssAnon/ {print int($2/1024)}' "/proc/$j/status" 2>/dev/null)
    [ -z "$anon" ] && continue
    n=$((n+1)); sum=$((sum+anon))
    [ "$anon" -gt "$max_java_anon" ] && max_java_anon=$anon
  done
  [ "$n" -gt "$max_java_n" ] && max_java_n=$n
  [ "$sum" -gt "$max_sum_anon" ] && max_sum_anon=$sum
  echo "$(date +%s) avail=${avail} java_n=${n} java_anon_sum=${sum}" >> "$mem"
  if [ "$avail" -lt 1200 ]; then
    echo "[watchdog] MemAvailable=${avail}MB < 1200MB; killing benchmark" >> "$log"
    kill -TERM -- "-$pid" 2>/dev/null
    sleep 2
    kill -KILL -- "-$pid" 2>/dev/null
    break
  fi
  sleep 2
done
wait "$pid"; rc=$?
echo "[watchdog] exit=$rc  min MemAvailable=${min_avail}MB  max concurrent JVMs=${max_java_n}  peak single-JVM RssAnon=${max_java_anon}MB  peak sum JVM RssAnon=${max_sum_anon}MB" >> "$log"
# Benchmark temp dirs (reads.bam + TSVs) are large; drop them once fingerprinted.
rm -rf "$S"/tmp/gatk_hc_* 2>/dev/null
exit $rc
