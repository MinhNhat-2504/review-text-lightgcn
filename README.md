# review-text-lightgcn

Code for the manuscript *When Does Review Text Help Graph Collaborative Filtering? A Leakage-Controlled Re-Evaluation of LightGCN with Sentence-BERT on Amazon Electronics*.

The code compares LightGCN with and without Sentence-BERT text from reviews or product metadata. It uses a global temporal split and builds item text only from reviews written before the validation cut-off. It also has a leaky control that builds item text from all reviews.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
```

A CUDA GPU is recommended. The experiments ran on one 8 GB laptop GPU. Run one GPU job at a time.

## Data

Download `Electronics.json.gz` (reviews) and `meta_Electronics.json.gz` from the Amazon Review Data (2018) page: https://nijianmo.github.io/amazon/ . The data are not redistributed here.

## Pipeline

Run all commands from the repository root with `PYTHONPATH=src`.

```bash
# 1. Stream the raw reviews into a (user, item, rating, ts, textlen) table
python src/prep_pass1.py <path>/Electronics.json.gz data/interactions_all.tsv

# 2. 2016-2018 window, 5-core, global temporal split 80/10/10
#    -> data/elec/interactions.parquet, data/elec/info.json
python src/prep_subset.py --start 2016-01-01 --end 2019-01-01 --kcore 5

# 3. Attach review text and item metadata text
python src/prep_text.py elec <path>/Electronics.json.gz <path>/meta_Electronics.json.gz

# 4. Sentence-BERT (all-MiniLM-L6-v2) item embeddings:
#    review_clean (train-period reviews), review_leaky (all reviews), meta
python src/embed_text.py elec
```

## Models

`src/run.py elec --models <kind>[:<text source>]` trains and evaluates a model. Each run writes `results/elec/<model>_s<seed>.npz` (top-20 lists and per-user metrics) and appends a line to `results/elec/summary.jsonl`.

| kind | description | selected `--reg` |
|---|---|---|
| `pop` | most popular items in training | none |
| `mf` | BPR matrix factorization | 0.03 |
| `lightgcn` | LightGCN, 3 layers | 0.01 |
| `text_knn:<src>` | cosine to the user's mean text profile (untrained) | none |
| `text_bpr:<src>` | item = W t_i, BPR | 0.001 |
| `lgn_early:<src>` | LightGCN with e_i = v_i + W t_i before propagation | 0.01 |
| `lgn_late:<src>` | fusion MLP after propagation, trained with BPR | 0.01 |

`<src>` is one of `review_clean`, `review_leaky` or `meta`.

Hyperparameters were chosen on validation Recall@20 with seed 0. [tune.sh](scripts/legacy/tune.sh) and [tune_cf.sh](scripts/legacy/tune_cf.sh) hold the grids (`--val_only`). The original queue, resume and tuning scripts are in [scripts/legacy](scripts/legacy/). They expect Git Bash, a Windows virtual environment at `.venv` and the repository root as the working directory.

The final runs use these settings:

```bash
python src/run.py elec --models lightgcn --seeds 0 1 2 3 4 --reg 0.01 --lr 0.005 \
  --eval_every 2 --patience 8 --max_epochs 300 --tag final --save_emb
```

`src/master_queue.py elec` runs the remaining final configurations one at a time and can be restarted.

Score-level hybrid of LightGCN and SBERT-kNN. It needs the LightGCN embeddings saved with `--save_emb`. The text weight α is chosen on validation.

```bash
python src/hybrid.py elec meta review_clean review_leaky
```

## Analysis

```bash
python src/analyze.py elec                    # tables, paired tests, subgroups, figures/groups.pdf
python src/make_tables.py elec <out_dir>      # LaTeX tables
```

`results/elec/analysis/` holds the final CSV outputs used in the manuscript. The statistics are:
- a paired t-test on per-user metrics averaged over seeds, with Holm correction;
- a paired bootstrap 95% CI.

## Layout

```
src/prep_*.py, embed_text.py   data preparation
src/recsys.py                  models, training loop, full-ranking evaluation
src/run.py, hybrid.py          experiments
src/analyze.py, make_tables.py statistics, figures, tables
results/elec/                  selected settings, summaries, analysis CSVs
figures/                       subgroup figure
```
