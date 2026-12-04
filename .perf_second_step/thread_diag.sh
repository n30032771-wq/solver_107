#!/usr/bin/env bash
# Start one solo probe job, then snapshot the JVM's thread placement twice.
S=/home/trong/PC/solver/.perf_second_step
cd "$S"
python3 jvm_probe.py --same 1 --tag diag "$@" > "$S/results/diag_probe.log" 2>&1 &
sleep 9
for round in 1 2; do
  j=$(pgrep -n -x java)
  echo "== snapshot $round: java pid=$j  Seccomp(self)=$(awk '/^Seccomp:/ {print $2}' /proc/self/status)"
  grep -E 'Cpus_allowed_list|Threads|voluntary_ctxt' "/proc/$j/status"
  echo "taskset: $(taskset -cp "$j" 2>&1)"
  echo "sched: $(chrt -p "$j" 2>&1 | tr '\n' ' ')"
  ps -L -p "$j" -o tid,psr,pcpu,stat,comm --sort=-pcpu | head -9
  echo "distinct CPUs used by threads with >1% cpu: $(ps -L -p "$j" -o psr,pcpu --no-headers | awk '$2>1 {print $1}' | sort -u | tr '\n' ' ')"
  sleep 5
done
wait
tail -n 2 "$S/results/diag_probe.log"
