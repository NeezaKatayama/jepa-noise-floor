#!/bin/bash
# Compare regenerated outputs in an isolated copy. Run from extension/v13.
set -euo pipefail
cd "$(dirname "$0")"
src="$PWD"
tmpdir=$(mktemp -d)
echo "Scratch directory $tmpdir"
mkdir -p "$tmpdir/extension/v13/runs" "$tmpdir/cache"
cp ../../{train,run,env,floor}.py "$tmpdir/"
cp -R weights *.py "$tmpdir/extension/v13/"
cp runs/random.json "$tmpdir/extension/v13/runs/"
cd "$tmpdir/extension/v13"
cache="$tmpdir/cache"
workers=()
for split in train fit test; do
  python vision.py "$cache" data "$split" &
  workers+=("$!")
done
python decisions.py "$cache" bank &
workers+=("$!")
for worker in "${workers[@]}"; do wait "$worker"; done
python decisions.py "$cache" labels
workers=()
for seed in 0 1 2 3 4; do
  (python freeze.py "$cache" "$seed" && python replan.py "$cache" "$seed") &
  workers+=("$!")
done
for worker in "${workers[@]}"; do wait "$worker"; done
for mode in one observed roll; do python decisions.py "$cache" "$mode"; done
python "$src/check13.py" runs
