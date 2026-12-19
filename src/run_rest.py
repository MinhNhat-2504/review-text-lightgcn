"""Driver: wait for the text-family validation grid, pick the best L2 weight per
family on validation Recall@20, then run the final 5-seed test runs.

python src/run_rest.py elec
"""
import json
import os
import subprocess
import sys
import time

name = sys.argv[1]
rd = os.path.join("results", name)
tune = os.path.join(rd, "tune.jsonl")
families = {"text_bpr_review_clean": ["text_bpr:review_clean", "text_bpr:meta"],
            "lgn_late_review_clean": ["lgn_late:review_clean", "lgn_late:meta", "lgn_late:review_leaky"]}
N_REG = 4


def entries():
    if not os.path.exists(tune):
        return []
    return [json.loads(l) for l in open(tune) if l.strip()]


def n_final(model):
    f = os.path.join(rd, "summary.jsonl")
    return sum(json.loads(l)["model"] == model and json.loads(l).get("tag") == "final"
               for l in open(f) if l.strip()) if os.path.exists(f) else 0


# keep at most three GPU jobs: start only after the LightGCN final runs are done
while n_final("lightgcn") < 0:
    time.sleep(60)

for fam, specs in families.items():
    while sum(e["model"] == fam for e in entries()) < N_REG:
        time.sleep(60)
    cand = [e for e in entries() if e["model"] == fam]
    best = max(cand, key=lambda e: e["best_val_recall20"])
    print(f"{fam}: best reg {best['reg']} val R@20 {best['best_val_recall20']:.4f}", flush=True)
    with open(os.path.join(rd, "selected.jsonl"), "a") as f:
        f.write(json.dumps({"family": fam, "reg": best["reg"], "val": best["best_val_recall20"]}) + "\n")
    out = open(os.path.join(rd, f"final_{fam}.out"), "a")
    subprocess.run([sys.executable, "src/run.py", name, "--models", *specs, "--seeds", "0", "1", "2", "3", "4",
                    "--lr", "0.005", "--reg", str(best["reg"]), "--eval_every", "2", "--patience", "8",
                    "--max_epochs", "300", "--tag", "final"], stdout=out, stderr=subprocess.STDOUT,
                   env={**os.environ, "PYTHONPATH": "src"}, check=True)
print("all final runs done", flush=True)
