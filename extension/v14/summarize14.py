"""Audit all v14 prediction logs. Use paired, crossed seed and episode sampling."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

BASE = Path('pixel')
ARMS = ('observed','roll')
PHYS = ('pusher','block','angle','gap')
N = 10000


def load(name):
    return json.loads((BASE/(name+'.json')).read_text())


def write(name,header,rows):
    with open(name+'.csv','w',newline='') as file:
        writer = csv.writer(file,lineterminator='\n')
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([round(float(v),8) if isinstance(v,(float,np.floating)) else v for v in row])


@lru_cache(None)
def counts(n,axis):
    g = np.random.default_rng(14000+axis)
    return g.multinomial(n,np.ones(n)/n,size=N).astype(float)


def aggregate(w,values):
    result = np.einsum('bc,sc->bs',w,values,optimize=False)
    assert np.isfinite(result).all()
    assert np.allclose(result[:5],np.stack([(values*row).sum(1) for row in w[:5]]))
    return result


def contrast(group,metric,a,b,scale=1):
    """First minus second. Inputs are seed-by-case values or numerator/denominator pairs."""
    def evaluate(x):
        if isinstance(x,tuple):
            num,den = x
        else:
            num,den = x,np.ones_like(x)
        assert num.shape==den.shape and num.ndim==2
        s,m = num.shape
        assert np.isfinite(num).all() and np.isfinite(den).all()
        w = counts(m,1)
        by_seed = num.sum(1)/den.sum(1)
        draws = aggregate(w,num)/aggregate(w,den)
        boot = (counts(s,0)*draws).sum(1)/s
        return by_seed,boot
    sa,da = evaluate(a)
    sb,db = evaluate(b)
    diff = (sa-sb)*scale
    bounds = np.quantile((da-db)*scale,[.025,.975])
    assert np.isfinite(bounds).all()
    intervals.append([group,metric,sa.mean()*scale,sb.mean()*scale,diff.mean(),
                      *bounds,len(sa),int((diff>0).sum())])


def check(c):
    assert c.shape==(3,400)
    fn,fp,pos = c
    assert np.all(c>=0) and np.all(fn<=pos) and np.all(fp<=9-pos)
    return (fn+fp).sum()/36,50*(fn.sum()/pos.sum()+fp.sum()/(3600-pos.sum())),pos.sum()/36


def balanced_compare(group,a,b):
    # With common targets across seeds, the balanced reduction is the mean of
    # the paired miss-rate and false-alarm-rate differences in each draw.
    ns = len(a)
    assert np.array_equal(a[:,2],b[:,2])
    estimates = []
    draws = []
    for j,den in enumerate([a[:,2],9-a[:,2]]):
        w = counts(400,1)
        estimates.append((a[:,j]-b[:,j]).sum(1)/den.sum(1))
        draws.append(aggregate(w,a[:,j]-b[:,j])/aggregate(w,den))
    d = 100*np.mean(estimates,axis=0)
    boot = 100*(counts(ns,0)*np.mean(draws,axis=0)).mean(1)
    means = [np.mean([check(c)[1] for c in arm]) for arm in [a,b]]
    assert abs(means[0]-means[1]-d.mean())<1e-8
    intervals.append([group,'balanced',*means,d.mean(),*np.quantile(boot,[.025,.975]),ns,int((d>0).sum())])


def forecast(group,n):
    policy = {'mask':'mix','maskopen':'open'}.get(group,group)
    action = np.asarray(load('action-'+policy))
    forecasts.append([group,'action','fixed','actions',*check(action)])
    arms = {}
    settings = ['original','refit','standard','white']
    settings += ['gap','rand0','rand1','rand2'] if group=='mask' else ['swap','shuffle']
    if group=='maskopen':
        settings = ['original','refit','white']
    if group.startswith('mask'):
        settings.append('swap')
    for arm in ARMS:
        batch = []
        for s in range(n):
            row = load(f'forecast-{group}-{arm}-{s}')
            assert (group,arm,s)==(row['policy'],row['arm'],row['seed'])
            if group!='maskopen':
                row.update(load(f'direction-{group}-{arm}-{s}'))
            if group.startswith('mask'):
                row['swap'] = load(f'swap-{group}-{arm}-{s}')
            for kind in settings:
                c = np.asarray(row[kind])
                assert np.array_equal(c[2],action[2])
                forecasts.append([group,arm,s,kind,*check(c)])
            spectrum = row['spectrum']
            values = np.asarray(spectrum['raw'])
            after = np.asarray(spectrum['white'])
            assert len(values)==16 and np.all(np.diff(values)>=0)
            raw_cond = values[-1]/max(values[0],1.e-20)
            adjusted = after[-1]/max(after[0],1.e-20)
            diag = row['physical']
            r2 = 1-np.sum(diag['sse'],axis=1)/np.sum(diag['sst'],axis=1)
            physical.append([group,arm,s,raw_cond,adjusted,spectrum['clipped'],*r2])
            batch.append(row)
        arrays = {key:np.asarray([r[key] for r in batch]) for key in settings}
        for key in ['sse','sst']:
            arrays[key] = np.asarray([r['physical'][key] for r in batch])
        arms[arm] = arrays

    a,b = [arms[arm] for arm in ARMS]
    assert np.allclose(a['sst'],b['sst'])
    def rate(c):
        return c[:,:2].sum(1)/9
    for kind in settings:
        contrast(group,kind,rate(a[kind]),rate(b[kind]),100)
    balanced_compare(group,a['refit'],b['refit'])
    # Each sampled episode carries all nine overlapping windows. Use shared class denominators.
    for j,metric in enumerate(['miss','false_alarm']):
        def ratio(c):
            return (c[:,j], c[:,2] if j==0 else 9-c[:,2])
        contrast(group,metric,ratio(a['refit']),ratio(b['refit']),100)
    for k in ['white','standard']:
        if k not in settings: continue
        contrast(group,'attenuation_'+k,rate(a['refit'])-rate(b['refit']),
                 rate(a[k])-rate(b[k]),100)
    for j,k in enumerate(PHYS):
        def r2(c):
            return (c['sst'][:,j]-c['sse'][:,j],c['sst'][:,j])
        contrast(group,'r2_'+k,r2(b),r2(a))
    if group=='mask':
        for arm,q in arms.items():
            random = np.mean([rate(q['rand'+str(j)]) for j in range(3)],axis=0)
            contrast(group,'gap_vs_random_'+arm,rate(q['gap']),random,100)
    for arm,q in arms.items():
        for k in ['swap','shuffle']:
            if k in q:
                contrast(group,k+'_minus_refit_'+arm,rate(q[k]),rate(q['refit']),100)


def interaction(policy):
    # The first five seeds share randomly drawn window indices across visual pipelines.
    def reduction(group):
        out = []
        for arm in ARMS:
            v = np.asarray([load(f'forecast-{group}-{arm}-{s}')['refit'] for s in range(5)])
            out.append(v[:,:2].sum(1)/9)
        return out[0]-out[1]
    contrast(policy,'mask_minus_rgb',reduction('mask' if policy=='mix' else 'maskopen'),
             reduction(policy),100)


def placement(group,arm,seed,trial):
    data = np.asarray(trial)
    assert data.shape==(50,3) and np.allclose(data[:,0],initial)
    assert (data[:,0]<=data[:,1]).all()
    assert np.array_equal(data[:,1]>.95,data[:,2])
    outcome = np.column_stack([data[:,1],data[:,1]>.25,data[:,1]>.5,data[:,1]>.75,data[:,2]])
    placement_rows.append([group,arm,seed,*list(outcome.mean(0)*100),int(data[:,2].sum())])
    return outcome


def control(group,n):
    results = {}
    for arm in ARMS:
        batch = []
        for s in range(n):
            row = load(f'control-{group}-{arm}-{s}')
            assert (group,arm,s)==(row['policy'],row['arm'],row['seed'])
            values = []
            for kind in ['contact','goal']:
                pick = np.asarray(row[kind])
                assert pick.shape==(300,) and pick.min()>=0 and pick.max()<16
                for metric in ['hit','coverage']:
                    values.append(np.array(bank[metric])[np.arange(300),pick])
            choices.append([group,arm,s,*list(np.mean(values,axis=1)*100)])
            plan = placement(group,arm,s,row['trials'])
            batch.append((np.stack(values),plan))
        results[arm] = tuple(map(np.stack,zip(*batch)))
    (x,p),(y,q) = (results[a] for a in ARMS)
    for i,label in enumerate(['contact_hit','contact_cov','goal_hit','goal_cov']):
        contrast(group,label,y[:,i],x[:,i],100)
    contrast(group,'peak',q[:,:,0],p[:,:,0],100)
    contrast(group,'vs_nearest',y[:,0],np.tile(nearest,(n,1)),100)


def save():
    write('forecasts14','pipeline arm seed setting error_pct balanced_pct positive_pct',forecasts)
    write('geometry14','pipeline arm seed condition_raw condition_white floored pusher_R2 block_R2 angle_R2 gap_R2',physical)
    write('choices14','pipeline arm seed contact_hit_pct contact_coverage_pct goal_hit_pct goal_coverage_pct',choices)
    write('placement14','pipeline arm seed peak_pct over25_pct over50_pct over75_pct over95_pct successes',placement_rows)
    write('contrasts14','pipeline metric first second first_minus_second low high seeds positive_seeds',intervals)


forecasts,physical,intervals,choices,placement_rows = [],[],[],[],[]
bank = json.loads(Path('runs/choices.json').read_text())
nearest = np.array(bank['hit'])[np.arange(300),bank['nearest']]
baseline = json.loads(Path('runs/random.json').read_text())
initial = np.asarray(baseline)[:,0]

if __name__=='__main__':
    placement('random','fixed',0,baseline)
    for kind in ['matched','reference']:
        trials = []
        for i in range(50):
            r = load(f'{kind}-{i}')
            assert r['index']==i and len(r['actions'])+1==len(r['coverage'])<=61
            trials.append([r['coverage'][0],max(r['coverage']),int(r['success'])])
        placement(kind,'fixed',0,trials)
    for group,n in [('mask',5),('maskopen',5),('mix',10),('open',10)]:
        forecast(group,n)
        if group=='maskopen': continue
        if group!='mask':
            control(group,n)
        else:
            for arm in ARMS:
                for s in range(n):
                    placement('mask',arm,s,json.loads(Path(f'runs/replan-{arm}-{s}.json').read_text()))
    for policy in ['mix','open']:
        interaction(policy)
    save()
    for row in intervals:
        if row[1] in ['refit','white','standard','original','gap_vs_random_roll','contact_hit','peak']:
            print(*row[:2],np.round(row[2:7],3),row[-1])
