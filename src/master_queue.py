"""Single-GPU-job queue for all remaining final runs.

Runs one seed per process, strictly one GPU job at a time (concurrent jobs on the
laptop GPU triggered driver resets), retries transient CUDA failures, and skips
runs whose result file already exists, so it can be restarted at any time.

python src/master_queue.py elec
"""
import os
import subprocess
import sys

name = sys.argv[1]
rd = os.path.join("results", name)
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": "src"}
COMMON = ["--lr", "0.005", "--eval_every", "2", "--patience", "8", "--max_epochs", "300", "--tag", "final"]

jobs = []
for s in range(5):
    jobs.append(("lgn_early:meta", s, "0.01"))
for s in range(5):
    jobs.append(("text_bpr:review_clean", s, "0.001"))
for s in range(5):
    jobs.append(("text_bpr:meta", s, "0.001"))
for s in range(5):
    jobs.append(("lgn_late:review_clean", s, "0.01"))
for s in range(5):
    jobs.append(("lgn_late:meta", s, "0.01"))
for s in range(3):  # leakage audit variants: three seeds
    jobs.append(("lgn_early:review_leaky", s, "0.01"))
for s in range(3):
    jobs.append(("lgn_late:review_leaky", s, "0.01"))


def done(spec, seed):
    kind, _, src = spec.partition(":")
    return os.path.exists(os.path.join(rd, f"{kind}_{src}_s{seed}.npz"))


log = open(os.path.join(rd, "master_queue.out"), "a")
for spec, seed, reg in jobs:
    if done(spec, seed):
        continue
    for attempt in range(1, 4):
        print(f"run {spec} s{seed} (attempt {attempt})", file=log, flush=True)
        r = subprocess.run([PY, "src/run.py", name, "--models", spec, "--seeds", str(seed), "--reg", reg, *COMMON],
                           stdout=log, stderr=subprocess.STDOUT, env=ENV)
        if r.returncode == 0 and done(spec, seed):
            break
if not os.path.exists(os.path.join(rd, "hybrid_review_leaky_s4.npz")):
    for attempt in range(1, 4):
        r = subprocess.run([PY, "src/hybrid.py", name, "review_leaky"], stdout=log, stderr=subprocess.STDOUT, env=ENV)
        if r.returncode == 0:
            break
print("MASTER QUEUE DONE", file=log, flush=True)
