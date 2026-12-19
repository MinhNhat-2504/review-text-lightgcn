"""Tables, paired tests and subgroup analysis from results/<name>/*.npz.

Outputs in results/<name>/analysis/: main_table.csv, tests.csv, user_groups.csv,
item_groups.csv, beyond_acc.csv and figures in figures/.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

name = sys.argv[1] if len(sys.argv) > 1 else "elec"
dd, rd = os.path.join("data", name), os.path.join("results", name)
od = os.path.join(rd, "analysis")
fd = os.path.join("figures")
os.makedirs(od, exist_ok=True)
os.makedirs(fd, exist_ok=True)
rng = np.random.default_rng(2026)

inter = pd.read_parquet(os.path.join(dd, "interactions.parquet"))
info = json.load(open(os.path.join(dd, "info.json")))
ni = info["n_items_warm"]
tr = inter[inter.split == "train"]
te = inter[inter.split == "test"]
item_pop = np.bincount(tr.iid.values, minlength=ni)
user_act = np.bincount(tr.uid.values, minlength=info["n_users"])

# ---------------------------------------------------------------- load runs
runs = defaultdict(dict)  # key -> seed -> npz
for f in sorted(glob.glob(os.path.join(rd, "*_s*.npz"))):
    m = re.match(r"(.+)_s(\d+)\.npz", os.path.basename(f))
    runs[m.group(1)][int(m.group(2))] = dict(np.load(f))
users = next(iter(next(iter(runs.values())).values()))["users"]
METRICS = ["recall@10", "ndcg@10", "hr@10", "precision@10", "recall@20", "ndcg@20"]

ORDER = ["pop", "mf", "lightgcn", "text_knn_review_clean", "text_knn_meta", "text_bpr_review_clean",
         "text_bpr_meta", "lgn_early_review_clean", "lgn_early_meta", "lgn_late_review_clean",
         "lgn_late_meta", "hybrid_review_clean", "hybrid_meta", "text_knn_review_leaky",
         "lgn_early_review_leaky", "lgn_late_review_leaky", "hybrid_review_leaky"]
keys = [k for k in ORDER if k in runs] + [k for k in runs if k not in ORDER]

# ---------------------------------------------------------------- main table
rows = []
for k in keys:
    seeds = sorted(runs[k])
    r = {"model": k, "n_seeds": len(seeds)}
    for mname in METRICS:
        vals = np.array([runs[k][s][mname].mean() for s in seeds])
        r[mname] = vals.mean()
        r[mname + "_sd"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
    rows.append(r)
main = pd.DataFrame(rows)
main.to_csv(os.path.join(od, "main_table.csv"), index=False)
print(main[["model", "n_seeds"] + METRICS].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def per_user(k, mname):
    return np.mean([runs[k][s][mname] for s in sorted(runs[k])], 0)


# ---------------------------------------------------------------- paired tests
PAIRS = [("lightgcn", "mf"), ("lightgcn", "pop"),
         ("lgn_early_review_clean", "lightgcn"), ("lgn_late_review_clean", "lightgcn"),
         ("lgn_early_meta", "lightgcn"), ("lgn_late_meta", "lightgcn"),
         ("lgn_early_meta", "lgn_early_review_clean"),
         ("text_bpr_review_clean", "lightgcn"), ("text_bpr_meta", "lightgcn"),
         ("lgn_early_review_leaky", "lgn_early_review_clean"),
         ("lgn_late_review_leaky", "lgn_late_review_clean"),
         ("hybrid_review_clean", "lightgcn"), ("hybrid_meta", "lightgcn"),
         ("hybrid_review_leaky", "hybrid_review_clean")]
trows = []
for a, b in PAIRS:
    if a not in runs or b not in runs:
        continue
    for mname in ["ndcg@20", "recall@20"]:
        x, y = per_user(a, mname), per_user(b, mname)
        d = x - y
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        # paired t-test on the per-user differences: tests the MEAN difference, i.e. the
        # quantity that is reported (Wilcoxon kept as a secondary check of the median shift)
        p = ttest_rel(x, y).pvalue if np.any(d != 0) else 1.0
        pw = wilcoxon(x, y, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
        trows.append({"a": a, "b": b, "metric": mname, "mean_a": x.mean(), "mean_b": y.mean(),
                      "diff": d.mean(), "rel_%": 100 * d.mean() / max(y.mean(), 1e-12),
                      "ci_lo": np.quantile(boot, .025), "ci_hi": np.quantile(boot, .975), "p": p,
                      "p_wilcoxon": pw})
tests = pd.DataFrame(trows)
if len(tests):
    # Holm correction across all comparisons
    order = np.argsort(tests.p.values)
    m = len(order)
    adj = np.empty(m)
    run_max = 0
    for rank, idx in enumerate(order):
        run_max = max(run_max, (m - rank) * tests.p.values[idx])
        adj[idx] = min(1.0, run_max)
    tests["p_holm"] = adj
    # seed-level sign consistency: fraction of seeds in which a beats b
    def seedwin(a, b, mname):
        common = sorted(set(runs[a]) & set(runs[b]))
        if not common or len(runs[b]) == 1:
            sb = [runs[b][sorted(runs[b])[0]][mname].mean()] * len(runs[a])
            return np.mean([runs[a][s][mname].mean() > v for s, v in zip(sorted(runs[a]), sb)])
        return np.mean([runs[a][s][mname].mean() > runs[b][s][mname].mean() for s in common])
    tests["seed_win"] = [seedwin(r.a, r.b, r.metric) for r in tests.itertuples()]
    tests.to_csv(os.path.join(od, "tests.csv"), index=False)
    print(tests.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------------------------------------------------------------- user groups
ubins = [(1, 2), (3, 5), (6, 10), (11, 10**9)]
ulab = ["1-2", "3-5", "6-10", ">10"]
ua = user_act[users]
grows = []
for k in keys:
    v = per_user(k, "ndcg@20")
    r = per_user(k, "recall@20")
    for (lo, hi), lab in zip(ubins, ulab):
        msk = (ua >= lo) & (ua <= hi)
        grows.append({"model": k, "group": lab, "n_users": int(msk.sum()),
                      "ndcg@20": v[msk].mean(), "recall@20": r[msk].mean()})
ug = pd.DataFrame(grows)
ug.to_csv(os.path.join(od, "user_groups.csv"), index=False)

# ---------------------------------------------------------------- item groups
# item-level hit rate: for every (test user, test item) pair, is the item in the user's top-20?
pos = {u: n for n, u in enumerate(users)}
tp = te[te.uid.isin(pos)]
pr = tp.uid.map(pos).values
pi = tp.iid.values
ibins = [(0, 10), (11, 50), (51, 200), (201, 10**9)]
ilab = ["<=10", "11-50", "51-200", ">200"]
ip = item_pop[pi]
irows = []
for k in keys:
    hits = []
    for s in sorted(runs[k]):
        top = runs[k][s]["top"]
        hits.append((top[pr] == pi[:, None]).any(1))
    h = np.mean(hits, 0)
    for (lo, hi), lab in zip(ibins, ilab):
        msk = (ip >= lo) & (ip <= hi)
        irows.append({"model": k, "group": lab, "n_pairs": int(msk.sum()), "hit@20": h[msk].mean()})
ig = pd.DataFrame(irows)
ig.to_csv(os.path.join(od, "item_groups.csv"), index=False)

# ---------------------------------------------------------------- beyond accuracy
tail_cut = np.quantile(item_pop[item_pop > 0], 0.8)  # items outside the top-20% by train count
brows = []
for k in keys:
    s = sorted(runs[k])[0]
    top = runs[k][s]["top"][:, :20]
    flat = top.ravel()
    brows.append({"model": k, "coverage@20": len(np.unique(flat)) / ni,
                  "avg_pop@20": item_pop[flat].mean(),
                  "tail_share@20": (item_pop[flat] <= tail_cut).mean()})
ba = pd.DataFrame(brows)
ba.to_csv(os.path.join(od, "beyond_acc.csv"), index=False)
print(ba.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------- dataset stats
test_pop = item_pop[pi]
stats = {
    "test_pairs": int(len(tp)), "test_users": int(len(users)),
    "test_pairs_by_itembin": {lab: int(((test_pop >= lo) & (test_pop <= hi)).sum()) for (lo, hi), lab in zip(ibins, ilab)},
    "test_users_by_userbin": {lab: int(((ua >= lo) & (ua <= hi)).sum()) for (lo, hi), lab in zip(ubins, ulab)},
    "items_by_itembin": {lab: int(((item_pop >= lo) & (item_pop <= hi)).sum()) for (lo, hi), lab in zip(ibins, ilab)},
    "tail_cut_train_count": float(tail_cut),
    "median_train_reviews_per_item": float(np.median(item_pop)),
}
json.dump(stats, open(os.path.join(od, "stats.json"), "w"), indent=2)
print(json.dumps(stats, indent=2))

# ---------------------------------------------------------------- figures
LAB = {"pop": "Pop", "mf": "BPR-MF", "lightgcn": "LightGCN",
       "text_bpr_review_clean": "Text-BPR (review)", "text_bpr_meta": "Text-BPR (meta)",
       "lgn_early_review_clean": "LGN-Early (review)", "lgn_early_meta": "LGN-Early (meta)",
       "lgn_late_review_clean": "LGN-Late (review)", "lgn_late_meta": "LGN-Late (meta)",
       "lgn_early_review_leaky": "LGN-Early (review, leaky)", "lgn_late_review_leaky": "LGN-Late (review, leaky)",
       "text_knn_review_clean": "SBERT-kNN (review)", "text_knn_meta": "SBERT-kNN (meta)",
       "text_knn_review_leaky": "SBERT-kNN (review, leaky)", "hybrid_review_clean": "Hybrid (review)",
       "hybrid_meta": "Hybrid (meta)", "hybrid_review_leaky": "Hybrid (review, leaky)"}
FIGM = [k for k in ["pop", "mf", "lightgcn", "lgn_early_review_clean", "lgn_late_review_clean",
                    "text_knn_meta", "hybrid_meta"] if k in runs]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed slot order
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
w = 0.84 / max(len(FIGM), 1)
for n, k in enumerate(FIGM):
    kw = dict(width=w, color=PALETTE[n], edgecolor="white", linewidth=0.6, label=LAB.get(k, k), zorder=3)
    axes[0].bar(np.arange(len(ulab)) + n * w, ug[ug.model == k]["ndcg@20"].values * 100, **kw)
    axes[1].bar(np.arange(len(ilab)) + n * w, ig[ig.model == k]["hit@20"].values * 100, **kw)
for ax in axes:
    ax.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
    ax.tick_params(length=0)
axes[0].set_xticks(np.arange(len(ulab)) + w * (len(FIGM) - 1) / 2, ["1–2", "3–5", "6–10", ">10"])
axes[0].set_xlabel("Training interactions of the test user")
axes[0].set_ylabel("NDCG@20 (×100)")
axes[0].set_title("(a) By user activity", fontsize=9)
axes[1].set_xticks(np.arange(len(ilab)) + w * (len(FIGM) - 1) / 2, ["≤10", "11–50", "51–200", ">200"])
axes[1].set_xlabel("Training interactions of the test item")
axes[1].set_ylabel("Item-level Hit@20 (×100, log scale)")
axes[1].set_yscale("log")
axes[1].set_title("(b) By item popularity", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(os.path.join(fd, "groups.pdf"))
fig.savefig(os.path.join(fd, "groups.png"), dpi=200)
print("saved figures")
