#!/bin/bash
# Resume LGN-Early finals one seed per process, with one retry on transient CUDA errors.
export PYTHONPATH=src
for spec in "lgn_early:meta 2" "lgn_early:meta 3" "lgn_early:meta 4" \
            "lgn_early:review_leaky 0" "lgn_early:review_leaky 1" "lgn_early:review_leaky 2" \
            "lgn_early:review_leaky 3" "lgn_early:review_leaky 4"; do
  set -- $spec
  for try in 1 2; do
    .venv/Scripts/python src/run.py elec --models $1 --seeds $2 --lr 0.005 --reg 0.01 --eval_every 2 \
      --patience 8 --max_epochs 300 --tag final >> results/elec/final_early.out 2>&1 && break
    echo "retry $1 $2" >> results/elec/final_early.out
  done
done
echo EARLY DONE
