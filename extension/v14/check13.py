"""Compare all new cached outputs with a full rerun, allowing float roundoff."""
from pathlib import Path
import json
import math
import sys


def check(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max(check(a[k], b[k]) for k in a)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max(check(i,j) for i,j in zip(a,b))
    if isinstance(a, float):
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b) <= 1e-12, (a,b)
        return abs(a-b)
    assert a == b, (a,b)
    return 0.


root = Path(__file__).resolve().parent/'runs'
files = [p for key in ('choices*','frozen-*','replan-*') for p in root.glob(key+'.json')]
assert len(files)==36
diff = max(check(json.loads(p.read_text()), json.loads((Path(sys.argv[1])/p.name).read_text()))
           for p in files)
print('Compared',len(files),'files. Largest absolute difference',diff)
