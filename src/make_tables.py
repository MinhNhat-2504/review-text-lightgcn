"""Write LaTeX tables for the paper from results/<name>/analysis/*.csv.

python src/make_tables.py elec ../paper/tables
"""
import json
import os
import sys

import numpy as np
import pandas as pd

name, out = sys.argv[1], sys.argv[2]
ad = os.path.join("results", name, "analysis")
os.makedirs(out, exist_ok=True)
main = pd.read_csv(os.path.join(ad, "main_table.csv")).set_index("model")
tests = pd.read_csv(os.path.join(ad, "tests.csv"))
ba = pd.read_csv(os.path.join(ad, "beyond_acc.csv")).set_index("model")
ig = pd.read_csv(os.path.join(ad, "item_groups.csv"))
ug = pd.read_csv(os.path.join(ad, "user_groups.csv"))
info = json.load(open(os.path.join("data", name, "info.json")))
stats = json.load(open(os.path.join(ad, "stats.json")))

LAB = {"pop": "Pop", "mf": "BPR-MF", "lightgcn": "LightGCN",
       "text_knn_review_clean": "SBERT-kNN (review)", "text_knn_meta": "SBERT-kNN (meta)",
       "text_bpr_review_clean": "Text-BPR (review)", "text_bpr_meta": "Text-BPR (meta)",
       "lgn_early_review_clean": "LGN-Early (review)", "lgn_early_meta": "LGN-Early (meta)",
       "lgn_late_review_clean": "LGN-Late (review)", "lgn_late_meta": "LGN-Late (meta)",
       "hybrid_review_clean": "Hybrid (review)", "hybrid_meta": "Hybrid (meta)",
       "text_knn_review_leaky": "SBERT-kNN (review, leaky)", "lgn_early_review_leaky": "LGN-Early (review, leaky)",
       "lgn_late_review_leaky": "LGN-Late (review, leaky)", "hybrid_review_leaky": "Hybrid (review, leaky)"}
GROUPS = [("ID-based", ["pop", "mf", "lightgcn"]),
          ("Text only", ["text_knn_review_clean", "text_knn_meta", "text_bpr_review_clean", "text_bpr_meta"]),
          ("Graph + text", ["lgn_early_review_clean", "lgn_early_meta", "lgn_late_review_clean", "lgn_late_meta",
                            "hybrid_review_clean", "hybrid_meta"])]
METS = ["recall@10", "ndcg@10", "hr@10", "recall@20", "ndcg@20"]


def fmt(m, k):
    v = main.loc[m, k] * 100
    sd = main.loc[m, k + "_sd"] * 100
    return f"{v:.2f}" + (f"$\\pm${sd:.2f}" if main.loc[m, "n_seeds"] > 1 else "")


# ---------------------------------------------------------------- Table: main results
present = [m for _, ms in GROUPS for m in ms if m in main.index]
best = {k: max(present, key=lambda m: main.loc[m, k]) for k in METS}
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Test results on Amazon Electronics (warm catalog, full ranking; values $\times 100$, mean $\pm$ s.d. over five seeds; best per column in bold). Cov.\ is catalog coverage of the top-20 lists and Pop.\ the mean training count of recommended items.}",
     r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{lccccccr}", r"\toprule",
     r"Model & R@10 & N@10 & HR@10 & R@20 & N@20 & Cov.@20 & Pop.@20 \\", r"\midrule"]
for g, ms in GROUPS:
    ms = [m for m in ms if m in main.index]
    if not ms:
        continue
    L.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{g}}}}} \\")
    for m in ms:
        cells = [(r"\textbf{" + fmt(m, k) + "}") if best[k] == m else fmt(m, k) for k in METS]
        L.append(f"{LAB[m]} & " + " & ".join(cells) +
                 f" & {100*ba.loc[m,'coverage@20']:.1f}\\% & {ba.loc[m,'avg_pop@20']:.0f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(out, "main.tex"), "w").write("\n".join(L))

# ---------------------------------------------------------------- Table: paired tests
def pstr(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


T = tests[tests.metric == "ndcg@20"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Paired comparisons on test NDCG@20 (per-user values averaged over seeds). $\Delta$ is the mean difference A$-$B ($\times 100$) with a paired bootstrap 95\% CI; $p$ is a paired $t$-test after Holm correction over all comparisons; Seeds is the fraction of seeds in which A scores higher.}",
     r"\label{tab:tests}", r"\footnotesize", r"\begin{tabular}{llrrrrr}", r"\toprule",
     r"A & B & $\Delta\times100$ & 95\% CI & Rel. & $p_{\mathrm{Holm}}$ & Seeds \\", r"\midrule"]
for r in T.itertuples():
    L.append(f"{LAB.get(r.a, r.a)} & {LAB.get(r.b, r.b)} & {100*r.diff:+.3f} & "
             f"[{100*r.ci_lo:+.3f}, {100*r.ci_hi:+.3f}] & {r._7:+.1f}\\% & {pstr(r.p_holm)} & {r.seed_win:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(out, "tests.tex"), "w").write("\n".join(L))

# ---------------------------------------------------------------- Table: leakage audit
pairs = [("text_knn_review_clean", "text_knn_review_leaky"), ("lgn_early_review_clean", "lgn_early_review_leaky"),
         ("lgn_late_review_clean", "lgn_late_review_leaky"), ("hybrid_review_clean", "hybrid_review_leaky")]
igp = ig.pivot(index="model", columns="group", values="hit@20")
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Leakage audit: the same models with item review text built from training-period reviews only (clean) or from all reviews including validation and test reviews (leaky, as in the original pipeline). Tail Hit@20 is the item-level hit rate of test pairs whose item has at most ten training interactions ($\times 100$).}",
     r"\label{tab:leak}", r"\footnotesize", r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{2}{c}{R@20 ($\times100$)} & \multicolumn{2}{c}{N@20 ($\times100$)} & \multicolumn{2}{c}{Tail Hit@20 ($\times100$)} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Model & clean & leaky & clean & leaky & clean & leaky \\", r"\midrule"]
for c, l in pairs:
    if c in main.index and l in main.index:
        nm = LAB[c].replace(" (review)", "")
        L.append(f"{nm} & {100*main.loc[c,'recall@20']:.2f} & {100*main.loc[l,'recall@20']:.2f} & "
                 f"{100*main.loc[c,'ndcg@20']:.2f} & {100*main.loc[l,'ndcg@20']:.2f} & "
                 f"{100*igp.loc[c,'<=10']:.3f} & {100*igp.loc[l,'<=10']:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(out, "leak.tex"), "w").write("\n".join(L))

# ---------------------------------------------------------------- Table: subgroups
SUB = [m for m in ["pop", "mf", "lightgcn", "text_knn_meta", "lgn_early_review_clean", "lgn_early_meta",
                   "lgn_late_review_clean", "hybrid_review_clean", "hybrid_meta"] if m in main.index]
ugp = ug.pivot(index="model", columns="group", values="ndcg@20")
uord, iord = ["1-2", "3-5", "6-10", ">10"], ["<=10", "11-50", "51-200", ">200"]
nu = ug[ug.model == SUB[0]].set_index("group")["n_users"]
ni_ = ig[ig.model == SUB[0]].set_index("group")["n_pairs"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Subgroup results ($\times 100$). Left: NDCG@20 by the test user's number of training interactions. Right: item-level Hit@20 of test pairs by the training popularity of the item. Group sizes are given in the second header row.}",
     r"\label{tab:groups}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccc|cccc}", r"\toprule",
     r" & \multicolumn{4}{c|}{User training interactions} & \multicolumn{4}{c}{Item training interactions} \\",
     r"Model & 1--2 & 3--5 & 6--10 & $>$10 & $\le$10 & 11--50 & 51--200 & $>$200 \\",
     r"\emph{size} & " + " & ".join(f"{nu[g]:,}" for g in uord) + " & " + " & ".join(f"{ni_[g]:,}" for g in iord) + r" \\",
     r"\midrule"]
for m in SUB:
    L.append(f"{LAB[m]} & " + " & ".join(f"{100*ugp.loc[m,g]:.2f}" for g in uord) + " & " +
             " & ".join(f"{100*igp.loc[m,g]:.2f}" if igp.loc[m, g] >= 1e-3 else f"{100*igp.loc[m,g]:.3f}" for g in iord) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(out, "groups.tex"), "w").write("\n".join(L))

# ---------------------------------------------------------------- Table: hybrid trade-off
hp = os.path.join(ad, "hybrid_tradeoff.csv")
if os.path.exists(hp):
    h = pd.read_csv(hp)
    sel = {json.loads(l)["family"]: json.loads(l).get("alpha") for l in open(os.path.join("results", name, "selected.jsonl"))}
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Score-level hybrid of LightGCN and SBERT-kNN (seed 0) as the text weight $\alpha$ grows. Values $\times 100$ except Pop. The $\alpha$ selected on validation Recall@20 is marked with $^\dagger$; $\alpha=0$ is LightGCN.}",
         r"\label{tab:hybrid}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{l" + "r" * 9 + "}", r"\toprule",
         r"$\alpha$ & " + " & ".join(f"{a:g}" for a in sorted(h.alpha.unique())) + r" \\", r"\midrule"]
    for src, nm in [("meta", "metadata"), ("review_clean", "review (clean)")]:
        d = h[h.src == src].sort_values("alpha")
        if not len(d):
            continue
        a_sel = sel.get(f"hybrid_{src}")
        L.append(rf"\multicolumn{{10}}{{l}}{{\emph{{Text = {nm}}}}} \\")
        L.append("Val R@20 & " + " & ".join(f"{100*v:.2f}" + ("$^\\dagger$" if a == a_sel else "") for a, v in zip(d.alpha, d["val_recall@20"])) + r" \\")
        L.append("Test R@20 & " + " & ".join(f"{100*v:.2f}" for v in d["test_recall@20"]) + r" \\")
        L.append("Test N@20 & " + " & ".join(f"{100*v:.2f}" for v in d["test_ndcg@20"]) + r" \\")
        L.append("Tail Hit@20 & " + " & ".join(f"{100*v:.3f}" for v in d["tail_hit@20"]) + r" \\")
        L.append("Cov.@20 (\\%) & " + " & ".join(f"{100*v:.1f}" for v in d["coverage@20"]) + r" \\")
        L.append("Pop.@20 & " + " & ".join(f"{v:.0f}" for v in d["avg_pop@20"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "hybrid.tex"), "w").write("\n".join(L))

# ---------------------------------------------------------------- Table: data
tr = info["counts"]
L = [r"\begin{table}[t]", r"\centering", r"\caption{Experimental subset of Amazon Electronics (2016--2018, 5-core, global temporal split).}",
     r"\label{tab:data}", r"\footnotesize", r"\begin{tabular}{lrlr}", r"\toprule",
     f"Users (in training) & {info['n_users']:,} & Training interactions & {tr['train']:,} \\\\",
     f"Items (warm catalog) & {info['n_items_warm']:,} & Validation interactions & {tr['val']:,} \\\\",
     f"Density of training matrix & {tr['train']/info['n_users']/info['n_items_warm']*100:.4f}\\% & Test interactions & {tr['test']:,} \\\\",
     f"Validation users & {info['users_with_val']:,} & Test users & {info['users_with_test']:,} \\\\",
     f"Validation cut-off & {info['t_val_date']} & Test cut-off & {info['t_test_date']} \\\\",
     f"Median training reviews per item & {stats['median_train_reviews_per_item']:.0f} & Test pairs with new items (excluded) & {tr.get('test_cold', 0):,} \\\\",
     r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(out, "data.tex"), "w").write("\n".join(L))
print("tables written to", out)
