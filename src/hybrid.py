"""Score-level hybrid of LightGCN and SBERT-kNN.

score(u, i) = z_u(LightGCN_ui) + alpha * z_u(cos(p_u, t_i)), where z_u standardizes
a user's scores over the catalog and p_u is the mean text vector of the user's
training items. alpha is chosen on validation Recall@20 with seed 0 and then
applied to all seeds. Writes results/<name>/hybrid_<src>_s<seed>.npz in the
same format as run.py, plus a trade-off table over the alpha grid.

python src/hybrid.py elec review_clean meta review_leaky
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from recsys import metrics_from_topk, to_csr, topk_scores

name, srcs = sys.argv[1], sys.argv[2:]
dd, rd = os.path.join("data", name), os.path.join("results", name)
dev = "cuda"
inter = pd.read_parquet(os.path.join(dd, "interactions.parquet"))
info = json.load(open(os.path.join(dd, "info.json")))
nu, ni = info["n_users"], info["n_items_warm"]
tr, va, te = (inter[inter.split == s] for s in ("train", "val", "test"))
tu, ti = tr.uid.values, tr.iid.values
val_users, test_users = np.unique(va.uid.values), np.unique(te.uid.values)
val_truth, test_truth = to_csr(nu, va.uid.values, va.iid.values), to_csr(nu, te.uid.values, te.iid.values)
mask_val = to_csr(nu, tu, ti)
hist = pd.concat([tr, va])
mask_test = to_csr(nu, hist.uid.values, hist.iid.values)
item_pop = np.bincount(ti, minlength=ni)
pos = {u: n for n, u in enumerate(test_users)}
tp = te[te.uid.isin(pos)]
pr, pi = tp.uid.map(pos).values, tp.iid.values
tail = item_pop[pi] <= 10
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0]


def zrow(s):
    return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-8)


def ranker(U, I, P, T, alpha):
    def f(ub):
        ub_t = torch.as_tensor(ub, device=dev)
        s = zrow(U[ub_t] @ I.T)
        if alpha:
            s = s + alpha * zrow(P[ub_t] @ T.T)
        return s
    return f


seeds = sorted(int(f.split("_s")[-1][:-4]) for f in os.listdir(os.path.join(rd, "emb")) if f.startswith("lightgcn_s"))
rows = []
for src in srcs:
    T = F.normalize(torch.as_tensor(np.load(os.path.join(dd, f"text_{src}.npy"))[:ni], device=dev), dim=1)
    P = torch.zeros(nu, T.shape[1], device=dev).index_add_(0, torch.as_tensor(tu, device=dev),
                                                            T[torch.as_tensor(ti, device=dev)])
    P = F.normalize(P, dim=1)
    best_alpha = None
    for seed in seeds:
        z = np.load(os.path.join(rd, "emb", f"lightgcn_s{seed}.npz"))
        U = torch.as_tensor(z["U"].astype(np.float32), device=dev)
        I = torch.as_tensor(z["I"].astype(np.float32), device=dev)
        if best_alpha is None:  # select alpha on validation, seed 0
            vals = {}
            for a in ALPHAS:
                top = topk_scores(None, None, val_users, mask_val, 20, batch=512, extra=ranker(U, I, P, T, a))
                vals[a] = metrics_from_topk(top, val_truth, val_users)["recall@20"].mean()
                # descriptive trade-off on test for the same seed
                tt = topk_scores(None, None, test_users, mask_test, 20, batch=512, extra=ranker(U, I, P, T, a))
                m = metrics_from_topk(tt, test_truth, test_users)
                hit = (tt[pr] == pi[:, None]).any(1)
                rows.append({"src": src, "alpha": a, "val_recall@20": vals[a], "test_recall@20": m["recall@20"].mean(),
                             "test_ndcg@20": m["ndcg@20"].mean(), "tail_hit@20": hit[tail].mean(),
                             "coverage@20": len(np.unique(tt)) / ni, "avg_pop@20": item_pop[tt].mean()})
                print(rows[-1], flush=True)
            best_alpha = max(vals, key=vals.get)
            print(f"{src}: selected alpha {best_alpha}", flush=True)
        top = topk_scores(None, None, test_users, mask_test, 20, batch=512, extra=ranker(U, I, P, T, best_alpha))
        m = metrics_from_topk(top, test_truth, test_users)
        np.savez_compressed(os.path.join(rd, f"hybrid_{src}_s{seed}.npz"), users=test_users, top=top.astype(np.int32),
                            **{k: v.astype(np.float32) for k, v in m.items()})
        print(f"TEST hybrid_{src} s{seed} alpha {best_alpha}: R@20 {m['recall@20'].mean():.4f} "
              f"N@20 {m['ndcg@20'].mean():.4f}", flush=True)
    with open(os.path.join(rd, "selected.jsonl"), "a") as f:
        f.write(json.dumps({"family": f"hybrid_{src}", "alpha": best_alpha}) + "\n")
    # append this source's trade-off rows (keeps earlier sources if the run is interrupted)
    tp_csv = os.path.join(rd, "analysis", "hybrid_tradeoff.csv")
    old = pd.read_csv(tp_csv) if os.path.exists(tp_csv) else pd.DataFrame()
    old = old[old.src != src] if len(old) else old
    pd.concat([old, pd.DataFrame([r for r in rows if r["src"] == src])]).to_csv(tp_csv, index=False)
