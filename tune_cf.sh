#!/bin/bash
# Validation-only grid for the ID-based models (seed 0).
for m in mf lightgcn; do
  for lr in 0.005 0.001; do
    for reg in 0.0001 0.001 0.01; do
      PYTHONPATH=src .venv/Scripts/python src/run.py elec --models $m --seeds 0 --lr $lr --reg $reg \
        --eval_every 2 --patience 5 --max_epochs 120 --val_only --tag tune
    done
  done
done
