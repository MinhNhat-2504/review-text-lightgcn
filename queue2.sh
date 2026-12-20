#!/bin/bash
# Remaining runs, sequential (alongside the LGN-Early job).
export PYTHONPATH=src
PY=.venv/Scripts/python
R=results/elec
$PY src/hybrid.py elec review_clean review_leaky > $R/hybrid_rest.out 2>&1
$PY src/run.py elec --models text_bpr:review_clean text_bpr:meta --seeds 0 1 2 3 4 --lr 0.005 --reg 0.001 \
  --eval_every 2 --patience 8 --max_epochs 300 --tag final > $R/final_text_bpr.out 2>&1
$PY src/run.py elec --models lgn_late:review_clean lgn_late:meta lgn_late:review_leaky --seeds 0 1 2 3 4 --lr 0.005 --reg 0.01 \
  --eval_every 2 --patience 8 --max_epochs 300 --tag final > $R/final_late.out 2>&1
echo QUEUE DONE
