"""Run experiments.

python run.py <name> --models pop mf lightgcn text_knn:review_clean text_bpr:meta \
    lgn_early:review_clean lgn_late:review_leaky --seeds 0 1 2 3 4

A model spec is kind[:text_source]. text_source in {review_clean, review_leaky, meta}.
Results: results/<name>/<kind>[_<src>]_s<seed>.npz (test top-20, per-user metrics)
and a JSON line appended to results/<name>/summary.jsonl.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from recsys import metrics_from_topk, norm_adj, to_csr, topk_scores, train_model

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--lr", type=float, default=5e-3)
ap.add_argument("--reg", type=float, default=1e-4)
ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--max_epochs", type=int, default=200)
ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--tag", default="")
ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--val_only", action="store_true")
ap.add_argument("--save_emb", action="store_true")
args = ap.parse_args()

dd = os.path.join("data", args.name)
rd = os.path.join("results", args.name)
os.makedirs(rd, exist_ok=True)
logf = open(os.path.join(rd, "train.log"), "a", encoding="utf-8")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


inter = pd.read_parquet(os.path.join(dd, "interactions.parquet"))
info = json.load(open(os.path.join(dd, "info.json")))
nu, ni = info["n_users"], info["n_items_warm"]  # main protocol: warm catalog only
tr = inter[inter.split == "train"]
va = inter[inter.split == "val"]
te = inter[inter.split == "test"]
tu, ti = tr.uid.values.astype(np.int64), tr.iid.values.astype(np.int64)
dev = "cuda"
data = {
    "n_users": nu, "n_items": ni, "train_u": tu, "train_i": ti,
    "A": norm_adj(nu, ni, tu, ti, dev),
    "val_users": np.unique(va.uid.values), "val_truth": to_csr(nu, va.uid.values, va.iid.values),
    "mask_val": to_csr(nu, tu, ti),
}
test_users = np.unique(te.uid.values)
test_truth = to_csr(nu, te.uid.values, te.iid.values)
hist = pd.concat([tr, va])
mask_test = to_csr(nu, hist.uid.values, hist.iid.values)
texts = {}


def get_text(src):
    if src not in texts:
        t = np.load(os.path.join(dd, f"text_{src}.npy"))[:ni]
        texts[src] = t.astype(np.float32)
    return texts[src]


def save(key, seed, top, extra):
    m = metrics_from_topk(top, test_truth, test_users)
    np.savez_compressed(os.path.join(rd, f"{key}_s{seed}.npz"), users=test_users, top=top.astype(np.int32),
                        **{k: v.astype(np.float32) for k, v in m.items()})
    summ = {"model": key, "seed": seed, "tag": args.tag, **{k: float(v.mean()) for k, v in m.items()}, **extra}
    with open(os.path.join(rd, "summary.jsonl"), "a") as f:
        f.write(json.dumps(summ) + "\n")
    log(f"TEST {key} s{seed}: R@10 {summ['recall@10']:.4f} N@10 {summ['ndcg@10']:.4f} "
        f"R@20 {summ['recall@20']:.4f} N@20 {summ['ndcg@20']:.4f} HR@10 {summ['hr@10']:.4f}")


log(f"== {time.ctime()} {vars(args)}")
log(f"users {nu:,} items {ni:,} train {len(tr):,} val {len(va):,} test {len(te):,} "
    f"test users {len(test_users):,}")

for spec in args.models:
    kind, _, src = spec.partition(":")
    key = kind + (f"_{src}" if src else "")
    if kind == "pop":
        pop = torch.as_tensor(np.bincount(ti, minlength=ni).astype(np.float32), device=dev)
        top = topk_scores(None, None, test_users, mask_test, 20,
                          extra=lambda ub: pop.unsqueeze(0).repeat(len(ub), 1))
        save(key, 0, top, {})
        continue
    if kind == "text_knn":
        T = F.normalize(torch.as_tensor(get_text(src), device=dev), dim=1)
        # user profile: mean text vector of the user's TRAIN items (same evidence the
        # trained models see; val items are only masked at test time)
        hu = torch.as_tensor(tu, device=dev)
        hi = torch.as_tensor(ti, device=dev)
        P = torch.zeros(nu, T.shape[1], device=dev).index_add_(0, hu, T[hi])
        P = F.normalize(P, dim=1)
        top = topk_scores(P, T, test_users, mask_test, 20)
        save(key, 0, top, {})
        continue
    for seed in args.seeds:
        text = get_text(src) if src else None
        U, I, extra = train_model(kind, data, text, seed=seed, lr=args.lr, reg=args.reg, batch=args.batch,
                                  max_epochs=args.max_epochs, patience=args.patience,
                                  eval_every=args.eval_every, log=log)
        if args.val_only:
            with open(os.path.join(rd, "tune.jsonl"), "a") as f:
                f.write(json.dumps({"model": key, "seed": seed, "lr": args.lr, "reg": args.reg, **extra}) + "\n")
            log(f"VAL {key} lr {args.lr} reg {args.reg}: {extra}")
        else:
            top = topk_scores(U, I, test_users, mask_test, 20)
            save(key, seed, top, extra)
            if args.save_emb:
                os.makedirs(os.path.join(rd, "emb"), exist_ok=True)
                np.savez(os.path.join(rd, "emb", f"{key}_s{seed}.npz"),
                         U=U.cpu().numpy().astype(np.float16), I=I.cpu().numpy().astype(np.float16))
        del U, I
        torch.cuda.empty_cache()
