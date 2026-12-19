#!/bin/bash
# Validation-only hyper-parameter grid (seed 0, lr 5e-3); selection by val Recall@20.
for m in "$@"; do
  for reg in 0.001 0.01 0.03 0.1; do
    PYTHONPATH=src .venv/Scripts/python src/run.py elec --models $m --seeds 0 --lr 0.005 --reg $reg \
      --eval_every 2 --patience 8 --max_epochs 300 --val_only --tag tune
  done
done
