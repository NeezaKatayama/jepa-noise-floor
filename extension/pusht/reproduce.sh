#!/bin/bash
set -eu
cd "$(dirname "$0")"
python dataset.py
for seed in {0..4}; do
  for reg in sig vic; do
    python fit.py "$seed" "$reg"
  done
done
python evaluate.py dev
python evaluate.py test
python report.py
