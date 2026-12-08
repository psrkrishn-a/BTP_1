#!/bin/bash
# usage: run_w2v_cv.sh <model clean|noisy> <gpu> <fold> [fold ...]
M=$1; G=$2; shift 2
for k in "$@"; do
  f=results/cv/w2v_${M}_s0/fold${k}_padded/adapt_w2v_padded_phrase_seed0.csv
  if [ -f "$f" ]; then echo "fold $k done, skip"; continue; fi
  mkdir -p results/cv/w2v_${M}_s0
  echo "=== w2v $M fold $k ==="
  CUDA_VISIBLE_DEVICES=$G python scripts/w2v_tta.py --fold $k --model $M > results/cv/w2v_${M}_s0/fold${k}.log 2>&1 \
    || echo "fold $k FAILED"
done
echo done
