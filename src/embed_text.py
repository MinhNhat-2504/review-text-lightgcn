"""Sentence-BERT item text embeddings (all-MiniLM-L6-v2, 384-d, as in the
original internship pipeline).

Three item text sources are produced, all aligned to the integer item id
`iid` used by the models:
  review_clean : mean embedding of the item's reviews written in the TRAIN
                 period only (ts < t_val). Items with no train review get 0.
  review_leaky : mean embedding over ALL reviews in the subset, including
                 validation and test reviews (what the original pipeline did).
  meta         : embedding of title / brand / category / features /
                 description from the product metadata.
Each review is encoded once; item means are accumulated from those vectors.

Usage: python embed_text.py <name>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

name = sys.argv[1]
out = os.path.join("data", name)
info = json.load(open(os.path.join(out, "info.json")))
inter = pd.read_parquet(os.path.join(out, "interactions.parquet"))
rev = pd.read_parquet(os.path.join(out, "reviews.parquet"))
meta = pd.read_parquet(os.path.join(out, "meta.parquet"))

n_items = int(inter.iid.max()) + 1
rev = rev.merge(inter[["user", "item", "ts", "iid", "split"]], on=["user", "item", "ts"], how="inner")
print(f"reviews {len(rev):,}  items {n_items:,}", flush=True)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
model.max_seq_length = 256


def encode(texts, bs=256):
    order = np.argsort([len(t) for t in texts])[::-1]  # length-sorted for speed
    embs = model.encode([texts[j] for j in order], batch_size=bs, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=True)
    res = np.empty_like(embs)
    res[order] = embs
    return res.astype(np.float32)


E = encode(rev.text.tolist())
iid = rev.iid.values
is_train = (rev.split == "train").values

sums = {"review_clean": np.zeros((n_items, 384), np.float32), "review_leaky": np.zeros((n_items, 384), np.float32)}
cnts = {k: np.zeros(n_items, np.int64) for k in sums}
np.add.at(sums["review_leaky"], iid, E)
np.add.at(cnts["review_leaky"], iid, 1)
np.add.at(sums["review_clean"], iid[is_train], E[is_train])
np.add.at(cnts["review_clean"], iid[is_train], 1)
for k in sums:
    m = cnts[k] > 0
    sums[k][m] /= cnts[k][m, None]
    np.save(os.path.join(out, f"text_{k}.npy"), sums[k])
    np.save(os.path.join(out, f"text_{k}_count.npy"), cnts[k])
    print(f"{k}: items with text {m.sum():,}/{n_items:,}", flush=True)

item_of = inter.drop_duplicates("iid").set_index("iid")["item"].sort_index()
mt = meta.set_index("item").reindex(item_of.values)["meta_text"].fillna("").tolist()
Em = encode(mt, bs=128)
Em[np.array([len(t) == 0 for t in mt])] = 0.0
np.save(os.path.join(out, "text_meta.npy"), Em)
print(f"meta: items with text {sum(len(t) > 0 for t in mt):,}/{n_items:,}", flush=True)
