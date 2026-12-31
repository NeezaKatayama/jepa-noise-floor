#!/usr/bin/env bash
# Run in an isolated copy. "refit" uses the archived checkpoints. "train" regenerates them.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-refit}
case "$mode" in
  refit|train) ;;
  *) echo "Use bash rerun14.sh refit or bash rerun14.sh train";exit 2 ;;
esac
source_dir="$PWD"
work=$(mktemp -d)
echo "Scratch directory $work"
workdir="$work/extension/v14"
cache="$work/cache"
mkdir -p "$workdir"/{runs,pixel} "$cache"
cp ../../{train,run,env,floor}.py "$work/"
cp -R weights *.py "$workdir/"
cp runs/{frozen-*,random,choices,replan-*}.json "$workdir/runs/"
if [[ "$mode" == refit ]];then
  cp checkpoints14/*.pt "$cache/"
  test "$(find "$cache" -name 'cnn-*.pt'|wc -l)" -eq 40
  test "$(find "$cache" -name 'maskopen-*.pt'|wc -l)" -eq 10
fi
cd "$workdir"
for split in train fit test; do
  python vision.py "$cache" data "$split"
  python pixels14.py "$cache" mix "$split"
  python pixels14.py "$cache" open "$split"
  python openmask14.py "$cache" "$split"
done
python color14.py "$cache" mask "$cache" prepare
python color14.py "$cache" maskopen "$cache" prepare
# Recreate and check the shared action bank before reusing its outcomes.
python decisions.py "$cache" bank
python - "$source_dir" <<'PY'
import sys,json,numpy as np
from pathlib import Path
old,new = [json.loads((Path(d)/'runs/choices.json').read_text()) for d in (sys.argv[1],'.')]
for k in ('hit','nearest'):
    assert old[k]==new[k]
for k in ('initial','coverage'):
    assert np.allclose(old[k],new[k],rtol=0,atol=1e-10)
PY
workers=()
for s in 0 1 2 3 4;do
  (
    python evaluate14.py "$cache" mask "$s" "$cache"
    python directions14.py "$cache" mask "$s" "$cache"
    python openmask14.py "$cache" "$s"
    python color14.py "$cache" mask "$cache" "$s"
    python color14.py "$cache" maskopen "$cache" "$s"
    for seed in "$s" "$((s+5))";do
      python train14.py "$cache" "$seed"
      for policy in mix open;do
        python evaluate14.py "$cache" "$policy" "$seed"
        python directions14.py "$cache" "$policy" "$seed"
        python control14.py "$cache" "$policy" "$seed"
      done
    done
    for ((j=s;j<50;j+=5));do
      python privileged14.py "$j"
      python matched14.py "$j"
    done
  ) &
  workers+=("$!")
done
for worker in "${workers[@]}"; do wait "$worker";done
python replay14.py
python summarize14.py
python audit14.py
python - "$source_dir" <<'PY'
from pathlib import Path
import numpy as np,sys,csv
for name in ['forecasts14','geometry14','choices14','placement14','contrasts14']:
    path=Path(name+'.csv')
    a,b=[list(csv.reader(p.open())) for p in [Path(sys.argv[1])/path,path]]
    assert len(a)==len(b) and a[0]==b[0]
    for i,(old,new) in enumerate(zip(a,b)):
        assert len(old)==len(new)
        for x,y in zip(old,new):
            if x!=y:
                assert np.isclose(float(x),float(y),rtol=1e-8,atol=1e-7),(path,i,x,y)
print('All five summaries match within numerical tolerances.')
PY
