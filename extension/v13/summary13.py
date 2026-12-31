"""Paired contrasts in percentage points. Resample episodes, not windows."""
from pathlib import Path
import csv
import json
import numpy as np


def read(name):
    return json.loads(Path('runs',name+'.json').read_text())


def save(name,header,rows):
    with open(name+'.csv','w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(rows)


contrasts = []
def compare(metric, a, b, data):
    delta = data[a]-data[b]
    assert delta.shape[0] == 5
    rng = np.random.default_rng(13000)
    boot = []
    for _ in range(100):
        i = rng.integers(5,size=(100,5,1))
        j = rng.integers(delta.shape[1],size=(100,1,delta.shape[1]))
        boot.extend(delta[i,j].mean((1,2)))
    ci = np.quantile(boot,[.025,.975])
    contrasts.append([metric,a,b,delta.mean(),*ci,int((delta.mean(1)>0).sum())])
    print(metric,a,b, np.round([delta.mean(),*ci],3), contrasts[-1][-1])


runs = [read(f'frozen-{s}') for s in range(5)]
errors = {}
rows = []
for key in runs[0]:
    x = np.array([r[key]['by_episode'] for r in runs])
    assert x.shape == (5,400) and x.min()>=0 and x.max()<=9
    for s,r in enumerate(runs):
        assert r[key]['n']==3600 and r[key]['errors']==x[s].sum()
        assert r[key]['positive']==read(f'observed-{s}')['8']['positive']
        rows.append([*key.split('/'),s,x[s].sum(),x[s].mean()*100/9])
    errors[key] = x*100/9
    print(key,errors[key].mean(),x.sum())
save('frozen','encoder refit seed mistakes error_pct',rows)
for mode in ['observed','detached','roll']:
    compare('error','observed/'+mode,'roll/'+mode,errors)
for source in ['observed/','roll/']:
    for a,b in [('observed','detached'),('detached','roll'),('observed','roll')]:
        compare('error',source+a,source+b,errors)

bank = read('choices')
initial = np.asarray(bank['initial'])*100
print('initial coverage',initial.mean())
picks = {'nearest':np.tile(bank['nearest'],(5,1))}
for label in ['contact','goal']:
    for model in ['one','observed','roll']:
        picks[label+'/'+model] = np.array([read(f'choices-{model}-{s}')[label] for s in range(5)])
rows = []
for metric in ['hit','coverage']:
    x = np.array(bank[metric])*100.
    assert x.shape==(300,16) and x.min()>=0 and x.max()<=100.00001
    if metric=='coverage':
        print('starts with a successful option',int((x.max(1)>95).sum()))
    outcomes = {'uniform':np.tile(x.mean(1),(5,1)), 'oracle':np.tile(x.max(1),(5,1))}
    for k,j in picks.items():
        assert j.shape==(5,300) and np.all((j>=0)&(j<16))
        outcomes[k] = x[np.arange(300),j]
    for k,y in outcomes.items():
        print(metric,k,round(y.mean(),4))
        rows.append([metric,k,y.mean(),*y.mean(1)])
    for a in ['contact','goal']:
        for b in ['one','observed']:
            compare(metric,a+'/roll',a+'/'+b,outcomes)
        for b in ['nearest','uniform']:
            compare(metric,a+'/roll',b,outcomes)
    compare(metric,'goal/roll','contact/roll',outcomes)
save('choices','metric score mean_pct seed0 seed1 seed2 seed3 seed4',rows)

random = np.array(read('random'))
peak = {'random':np.tile(random[:,1]*100,(5,1))}
native = [['random','uniform','all',int(random[:,2].sum()),random[:,1].mean()*100]]
for arm in ['one','observed','roll']:
    for kind in ['original','replan']:
        trials = np.array([read(f'{arm}-{s}')['native'] if kind=='original'
                           else read(f'replan-{arm}-{s}') for s in range(5)])
        assert trials.shape==(5,50,3) and np.allclose(trials[:,:,0],random[:,0])
        assert np.all(trials[:,:,1]>=trials[:,:,0])
        assert np.array_equal(trials[:,:,2],trials[:,:,1]>.95)
        peak[kind+'/'+arm] = trials[:,:,1]*100
        for s,z in enumerate(trials):
            native.append([kind,arm,s,int(z[:,2].sum()),z[:,1].mean()*100])
        print(kind,arm,trials[:,:,2].sum(),trials[:,:,1].mean()*100)
for name in ['replan/one','replan/observed','original/roll','random']:
    compare('peak','replan/roll',name,peak)
save('replan','score model seed successes peak_pct',native)
save('contrasts13','metric first second difference_pp lower_pp upper_pp positive_seeds',contrasts)
