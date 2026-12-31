#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cache=$(mktemp -d)
echo "Training tensors and weights in $cache"
for part in train fit test;do python vision.py "$cache" data "$part";done
python planning.py "$cache" bank
python shortcut.py "$cache"
for method in one observed roll;do
  python vision.py "$cache" "$method"
  python planning.py "$cache" "$method"
  python blockrank.py "$cache" "$method"
done
python followup.py
python control.py "$cache" bank
for method in one observed roll;do python control.py "$cache" "$method";done
python posthoc.py
