"""Pass 1: stream the raw Amazon Electronics (2018) review dump and keep only
(user, item, rating, timestamp, text length) so that the subset can be chosen
without holding review text in memory.

Usage: python prep_pass1.py <Electronics.json.gz> <out.tsv>
"""
import gzip
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
n = bad = 0
with gzip.open(src, "rt", encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
    fout.write("user\titem\trating\tts\ttextlen\n")
    for line in fin:
        n += 1
        try:
            r = json.loads(line)
            u, i, t = r["reviewerID"], r["asin"], int(r["unixReviewTime"])
            y = float(r.get("overall", 0.0))
        except Exception:
            bad += 1
            continue
        txt = r.get("reviewText") or ""
        fout.write(f"{u}\t{i}\t{y}\t{t}\t{len(txt)}\n")
        if n % 2_000_000 == 0:
            print(f"{n:,} lines", flush=True)
print(f"done: {n:,} lines, {bad:,} unparsable", flush=True)
