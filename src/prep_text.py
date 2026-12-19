"""Pass 2: attach review text and item metadata text to the subset.

Review text is taken for exactly the (user, item, ts) rows kept in
interactions.parquet. Item metadata text (title, brand, category path,
feature bullets, description) comes from meta_Electronics.json.gz; it exists
when the item is listed, so it is not a function of future reviews.

Usage: python prep_text.py <name> <Electronics.json.gz> <meta_Electronics.json.gz>
"""
import gzip
import html
import json
import os
import re
import sys

import pandas as pd

name, rev_src, meta_src = sys.argv[1], sys.argv[2], sys.argv[3]
out = os.path.join("data", name)
inter = pd.read_parquet(os.path.join(out, "interactions.parquet"))
want = {(u, i, int(t)) for u, i, t in zip(inter.user, inter.item, inter.ts)}
items = set(inter.item)
print(f"want {len(want):,} reviews, {len(items):,} items", flush=True)

TAG = re.compile(r"<[^>]+>")


def clean(s, cap):
    s = html.unescape(TAG.sub(" ", s or ""))
    return " ".join(s.split())[:cap]


rows = []
with gzip.open(rev_src, "rt", encoding="utf-8") as f:
    for n, line in enumerate(f):
        r = json.loads(line)
        key = (r.get("reviewerID"), r.get("asin"), int(r.get("unixReviewTime", -1)))
        if key in want:
            summ = clean(r.get("summary"), 200)
            body = clean(r.get("reviewText"), 2000)
            rows.append((key[0], key[1], key[2], (summ + ". " + body).strip(". ")))
            want.discard(key)
        if n % 4_000_000 == 0:
            print(f"reviews: {n:,} lines, matched {len(rows):,}", flush=True)
rev = pd.DataFrame(rows, columns=["user", "item", "ts", "text"])
rev.to_parquet(os.path.join(out, "reviews.parquet"), index=False)
print(f"reviews matched {len(rev):,}; unmatched {len(want):,}", flush=True)

meta = {}
with gzip.open(meta_src, "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        a = r.get("asin")
        if a not in items or a in meta:
            continue
        title = clean(r.get("title"), 300)
        brand = clean(r.get("brand"), 80)
        cats = [clean(c, 60) for c in (r.get("category") or [])][:6]
        feat = clean(" ".join(r.get("feature") or []), 800)
        desc = clean(" ".join(r.get("description") or []), 800)
        meta[a] = {
            "item": a, "title": title, "brand": brand, "category": " > ".join(cats),
            "meta_text": ". ".join(x for x in [title, "Brand: " + brand if brand else "",
                                               " > ".join(cats), feat, desc] if x),
        }
m = pd.DataFrame(list(meta.values()))
m.to_parquet(os.path.join(out, "meta.parquet"), index=False)
print(f"meta found for {len(m):,}/{len(items):,} items; empty meta_text "
      f"{int((m.meta_text.str.len() == 0).sum()) if len(m) else 0}", flush=True)
