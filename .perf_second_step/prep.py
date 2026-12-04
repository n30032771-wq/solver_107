"""
Run the real ``_run_pipeline`` preamble (everything before ``def second_step``)
from the baseline snapshot of new_test.py, then persist the inputs second_step
closes over. Lets second_step be benchmarked repeatedly without redoing
filtering / activity profiling.

usage: prep.py <impl_root> <round_id> <state_dir>
"""

import ast
import os
import pickle
import sys
import time
from pathlib import Path

impl_root = Path(sys.argv[1]).resolve()
round_id = sys.argv[2]
state_dir = Path(sys.argv[3]).resolve()
state_dir.mkdir(parents=True, exist_ok=True)

tests_dir = impl_root / "tests"
sys.path.insert(0, str(tests_dir))
os.chdir(tests_dir)

import new_test  # noqa: E402  (guarded by __main__, does not run the pipeline)

src = (tests_dir / "new_test.py").read_text()
tree = ast.parse(src)
run_pipeline = next(
    n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_pipeline"
)
cut = next(
    i
    for i, n in enumerate(run_pipeline.body)
    if isinstance(n, ast.FunctionDef) and n.name == "second_step"
)
preamble = ast.Module(body=run_pipeline.body[:cut], type_ignores=[])

ns = dict(vars(new_test))
module_keys = set(ns)
ns["round_input_data_path"] = new_test.get_round_input_data_path(round_id)

t0 = time.time()
exec(compile(preamble, str(tests_dir / "new_test.py"), "exec"), ns)
print(f"[prep] preamble done in {time.time() - t0:.1f}s", flush=True)

reads = ns["reads"]
from gatk_hc.haplotypes import _write_reads_bam  # noqa: E402

t0 = time.time()
_write_reads_bam(reads, state_dir / "clipped_reads.bam")
print(f"[prep] wrote {len(reads)} clipped reads in {time.time() - t0:.1f}s", flush=True)

state = {}
skipped = []
for key, value in ns.items():
    if key in module_keys and key != "round_input_data_path":
        continue
    if key in ("reads", "truth_variant", "__builtins__") or callable(value):
        skipped.append(key)
        continue
    try:
        pickle.dumps(value)
    except Exception:  # noqa: BLE001
        skipped.append(key)
        continue
    state[key] = value

with (state_dir / "state.pkl").open("wb") as fh:
    pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
print(f"[prep] saved keys: {sorted(state)}")
print(f"[prep] skipped: {sorted(skipped)}")
