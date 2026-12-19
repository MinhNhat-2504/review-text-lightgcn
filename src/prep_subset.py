"""Build the experimental subset from the pass-1 interaction table.

Steps
1. keep the earliest review per (user, item) pair;
2. keep reviews inside a time window [--start, --end);
3. iterative k-core filtering (users >= --kcore, items >= --kcore);
4. global temporal split by two timestamp cut-offs chosen as quantiles of the
   interaction times (train < t_val <= val < t_test <= test);
5. val/test keep only users and items that already occur in train
   ("warm" protocol); interactions with new items in the test period are kept
   in a separate file for the cold-item analysis.

Output: data/<name>/interactions.parquet with columns
user, item, uid, iid, rating, ts, split  (split in {train, val, test, test_cold})
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/interactions_all.tsv")
ap.add_argument("--name", default="elec")
ap.add_argument("--start", default="2015-01-01")
ap.add_argument("--end", default="2019-01-01")
ap.add_argument("--kcore", type=int, default=10)
ap.add_argument("--val_q", type=float, default=0.80)
ap.add_argument("--test_q", type=float, default=0.90)
ap.add_argument("--stats_only", action="store_true")
args = ap.parse_args()

df = pd.read_csv(args.src, sep="\t", usecols=["user", "item", "rating", "ts"],
                 dtype={"user": "category", "item": "category", "rating": "float32", "ts": "int64"})
print(f"raw rows {len(df):,}  users {df.user.nunique():,}  items {df.item.nunique():,}")

df = df.sort_values("ts", kind="stable").drop_duplicates(["user", "item"], keep="first")
print(f"dedup rows {len(df):,}")

t0 = int(pd.Timestamp(args.start).timestamp())
t1 = int(pd.Timestamp(args.end).timestamp())
df = df[(df.ts >= t0) & (df.ts < t1)].copy()
df["user"] = df["user"].cat.remove_unused_categories()
df["item"] = df["item"].cat.remove_unused_categories()
print(f"window [{args.start},{args.end}) rows {len(df):,}  users {df.user.nunique():,}  items {df.item.nunique():,}")

k = args.kcore
while True:
    n0 = len(df)
    uc = df.groupby("user", observed=True).size()
    ic = df.groupby("item", observed=True).size()
    df = df[df.user.map(uc).astype(int).ge(k).values & df.item.map(ic).astype(int).ge(k).values]
    if len(df) == n0:
        break
nu, ni = df.user.nunique(), df.item.nunique()
print(f"{k}-core rows {len(df):,}  users {nu:,}  items {ni:,}  density {len(df)/nu/ni:.2e}  "
      f"mean/user {len(df)/nu:.1f}")
if args.stats_only:
    raise SystemExit

t_val = int(np.quantile(df.ts.values, args.val_q))
t_test = int(np.quantile(df.ts.values, args.test_q))
# make cut-offs day-aligned so that ties on the same day fall in one split
t_val, t_test = (t_val // 86400) * 86400, (t_test // 86400) * 86400
split = np.where(df.ts < t_val, "train", np.where(df.ts < t_test, "val", "test"))
df["split"] = split

tr = df[df.split == "train"]
tr_users, tr_items = set(tr.user), set(tr.item)
in_u = df.user.isin(tr_users)
in_i = df.item.isin(tr_items)
df.loc[(df.split == "test") & in_u & ~in_i, "split"] = "test_cold"
keep = (df.split == "train") | (in_u & in_i) | (df.split == "test_cold")
df = df[keep].copy()

users = sorted(tr_users)
items = sorted(tr_items)
cold_items = sorted(set(df.loc[df.split == "test_cold", "item"]) - tr_items)
u2i = {u: n for n, u in enumerate(users)}
i2i = {it: n for n, it in enumerate(items + cold_items)}  # cold items appended after warm ones
df["uid"] = df.user.astype(str).map(u2i).astype("int64")
df["iid"] = df.item.astype(str).map(i2i).astype("int64")
df["user"] = df.user.astype(str)
df["item"] = df.item.astype(str)

out = os.path.join("data", args.name)
os.makedirs(out, exist_ok=True)
df[["user", "item", "uid", "iid", "rating", "ts", "split"]].to_parquet(os.path.join(out, "interactions.parquet"), index=False)

info = {
    "args": vars(args),
    "t_val": t_val, "t_test": t_test,
    "t_val_date": str(pd.Timestamp(t_val, unit="s").date()),
    "t_test_date": str(pd.Timestamp(t_test, unit="s").date()),
    "n_users": len(users), "n_items_warm": len(items), "n_items_cold": len(cold_items),
    "counts": df.split.value_counts().to_dict(),
    "users_with_test": int(df[df.split == "test"].uid.nunique()),
    "users_with_val": int(df[df.split == "val"].uid.nunique()),
}
json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=2)
print(json.dumps(info, indent=2))
