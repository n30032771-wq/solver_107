import os
import shutil
import subprocess

print("affinity cpus:", len(os.sched_getaffinity(0)), sorted(os.sched_getaffinity(0)))
print("nice:", os.nice(0))
print("java:", shutil.which("java"))
print(subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.strip().splitlines()[0])
cg = open("/proc/self/cgroup").read().strip()
print("cgroup:", cg)
path = cg.split("::")[-1]
for f in ("cpu.max", "cpu.weight", "cpuset.cpus.effective", "memory.max", "memory.high"):
    p = f"/sys/fs/cgroup{path}/{f}"
    try:
        print(f"  {f}: {open(p).read().strip()}")
    except OSError as e:
        print(f"  {f}: <{e.strerror}>")
print("sched policy:", os.sched_getscheduler(0))
for k in ("JAVA_HOME", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "OMP_NUM_THREADS", "TMPDIR"):
    print(f"  env {k}={os.environ.get(k)}")
print("seccomp:", [l.strip() for l in open("/proc/self/status") if l.startswith(("Seccomp", "NoNewPrivs", "Cpus_allowed_list"))])
