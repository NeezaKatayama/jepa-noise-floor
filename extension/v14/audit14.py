"""Check public summaries against raw episode logs using independent arithmetic."""
import json
import csv
from pathlib import Path
from statistics import mean
import math


def read(name):
    return json.loads(Path('pixel',name+'.json').read_text())


def rows(name):
    with open(name+'14.csv') as f:
        return list(csv.DictReader(f))


def close(value,expected):
    assert math.isclose(float(value),float(expected),abs_tol=1e-7), (value,expected)


for name in ['forecast','control','direction','swap','empty','action','matched','reference']:
    needed = dict(forecast=60,control=40,direction=50,swap=20,empty=2,action=2,matched=50,reference=50)
    assert len(list(Path('pixel').glob(name+'-*.json')))==needed[name],name
for group in ['mask','maskopen','mix','open']:
    n = 5 if group.startswith('mask') else 10
    policy = 'open' if group in ('open','maskopen') else 'mix'
    for arm in ['observed','roll']:
        y = read('action-'+policy)[2]
        scores = []
        for s in range(n):
            rec = read(f'forecast-{group}-{arm}-{s}')
            misses,extra,positives = rec['refit']
            assert positives==y and len(misses)==len(extra)==400
            count = sum(misses)+sum(extra)
            if group=='mask':
                archived = json.loads(Path(f'runs/frozen-{s}.json').read_text())
                assert archived[arm+'/observed']['errors']==count
            scores.append(count/36)
        comparison = next(r for r in rows('contrasts') if r['pipeline']==group and r['metric']=='refit')
        close(comparison['first' if arm=='observed' else 'second'],mean(scores))
bank = json.loads(Path('runs/choices.json').read_text())
for r in rows('choices'):
    data = read('control-'+r['pipeline']+'-'+r['arm']+'-'+r['seed'])
    for rule in ['contact','goal']:
        for k in ['hit','coverage']:
            value = mean(bank[k][j][p] for j,p in enumerate(data[rule]))
            close(r[rule+'_'+k+'_pct'],100*value)
    table = next(v for v in rows('placement') if all(v[k]==r[k] for k in ['pipeline','arm','seed']))
    peak = [trial[1] for trial in data['trials']]
    assert len(peak)==50
    close(table['peak_pct'],100*mean(peak))
    for threshold in [25,50,75,95]:
        close(table['over'+str(threshold)+'_pct'],2*sum(p>threshold/100 for p in peak))
print('All 274 follow-up logs present. Forecast contrasts, action choices and coverage verified.')
