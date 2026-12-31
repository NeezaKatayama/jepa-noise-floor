"""Recreate v15 estimates and paired intervals using only the archived logs."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

BASE = Path('v15runs')
ARMS = ('observed','roll')
VIEWS = ('rgb','blur','masks')
N = 10000
intervals = []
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
    return d,boot



def batch(tag,n):
    out = [[load(f'{tag}-{a}-{s}') for s in range(n)] for a in ARMS]
    for a,rows in zip(ARMS,out):
        assert all(r['seed']==i and r['arm']==a for i,r in enumerate(rows))
    return out


def errors(c):
    return c[:,:2].sum(1)/9.


def predictive():
    rows,interactions,balanced = [],{},{}
    def record(view,arm,s,key,c,rank,fitpos):
        err,bal,prev = check(c)
        assert c[2].sum()==(539 if view in ('open','maskopen','act-open') else 1826)
        miss = 100*c[0].sum()/c[2].sum()
        fp = 100*c[1].sum()/(3600-c[2].sum())
        rows.append([view,arm,s,key,err,bal,miss,fp,prev,rank,fitpos])
    for view in (*VIEWS,'mask','maskopen','mix','open'):
        n = 5 if view in ('mask','maskopen') else 10
        new = view in VIEWS
        raw = batch(('new-' if new else 'prior-')+view,n)
        for key in (['original','refit','white','equal'] if new else ['refit','equal']):
            pair = []
            for arm,models in zip(ARMS,raw):
                arr = []
                for s,r in enumerate(models):
                    if new:
                        c = r['refit']['equal'] if key=='equal' else r[key]['ordinary']
                    else:
                        c = r['equal' if key=='equal' else 'ordinary']
                    c = np.asarray(c)
                    record(view,arm,s,key,c,r['rank'],r['fitting_positives'])
                    arr.append(c)
                pair.append(np.asarray(arr))
            a,b = pair
            assert np.all(a[:,2]==a[0,2]) and np.array_equal(a[:,2],b[:,2])
            contrast(view+'-'+key,'error',errors(a),errors(b),100)
            balanced[view,key] = balanced_compare(view+'-'+key,a,b)
            if new and key=='refit':
                interactions[view] = errors(a)-errors(b)
            if key=='equal':
                # Compare reweighted readouts to commands alone with matched episodes.
                policy = 'open' if view in ('open','maskopen') else 'mix'
                fixed = np.asarray(load('action-'+policy)['equal'])
                for arm,arr in zip(ARMS,pair):
                    balanced_compare('actions-minus-'+view+'-'+arm,np.broadcast_to(fixed,arr.shape),arr)
    for policy in ('mix','open'):
        for key,c in load('action-'+policy).items():
            record('act-'+policy,'fixed',0,key,np.asarray(c),'','')
    for a,b in [('rgb','blur'),('masks','rgb')]:
        contrast(a+'-minus-'+b,'difference_in_reductions',interactions[a],interactions[b],100)
    # Same reset seeds across policies. Resample the class denominators separately.
    for lhs,rhs in [('mask','maskopen'),('mix','open')]:
        a,ab = balanced[lhs,'equal']
        b,bb = balanced[rhs,'equal']
        intervals.append([lhs+'-minus-'+rhs,'difference_in_balanced_reductions',a.mean(),
                          b.mean(),(a-b).mean(),*np.quantile(ab-bb,[.025,.975]),len(a),int((a>b).sum())])
    write('forecasts15','view origin seed setting error_pct balanced_pct miss_pct false_alarm_pct prevalence_pct rank fitting_positives',rows)


def mechanism():
    rows = []
    data = batch('gap',5)
    outcomes = {}
    for arm,models in zip(ARMS,data):
        for key in ['white','gap','rand','four','fourrand']:
            keys = [key+str(i) for i in range(3)] if 'rand' in key else [key]
            arrays = {}
            for metric in ['linear','nonlinear','forecast']:
                vals = np.array([[r[k][metric] for k in keys] for r in models])
                if metric=='forecast':
                    for c in vals.reshape(-1,3,400):
                        check(c)
                    arrays[metric] = errors(vals.mean(1))
                else:
                    sst = np.array([r['sst'] for r in models])
                    arrays[metric] = (sst-vals.mean(1),sst)
            outcomes[arm,key] = arrays
            for s,r in enumerate(models):
                vals = [num[s].sum()/den[s].sum() for num,den in
                        [arrays['linear'],arrays['nonlinear']]]
                rows.append([arm,s,key,r['rank'],*vals,100*arrays['forecast'][s].mean()])
        for lhs,rhs in [('gap','rand'),('four','fourrand'),('four','white'),('gap','white')]:
            for metric in ['linear','nonlinear','forecast']:
                contrast(arm+'-'+lhs+'-minus-'+rhs,metric,outcomes[arm,lhs][metric],
                         outcomes[arm,rhs][metric],100 if metric=='forecast' else 1)
    for key in ['white','gap','four','rand','fourrand']:
        for metric in ['linear','nonlinear','forecast']:
            contrast('roll-minus-observed-'+key,metric,outcomes['roll',key][metric],
                     outcomes['observed',key][metric],100 if metric=='forecast' else 1)
    write('probes15','origin seed removal rank linear_R2 nonlinear_R2 error_pct',rows)


def control():
    starts = load('starts')
    v = np.asarray(starts['traces'])
    assert v.shape==(200,17,9) and np.all(v[:,:,0]<.95)
    assert np.allclose(v[:,:,0],v[:,:1,0]) and np.allclose(v[:,-1,:],v[:,-1,:1])
    peak,end = v.max(2),v[:,:,-1]
    targets = np.array([v[:,:,0],peak,end,peak>.95,end>.95])*100.
    results = []
    def collect(view,arm,seed,objective,m):
        results.append([view,arm,seed,objective,*m.mean(1)])
    uniform = targets[:,:,:16].mean(2)
    collect('uniform','fixed',0,'random',uniform)
    collect('hold','fixed',0,'hold',targets[:,:,16])
    for i in (1,2):
        ix = targets[i,:,:16].argmax(1)
        collect('oracle','fixed',0,['','peak','end'][i],targets[:,np.arange(200),ix])
    actions = {}
    for view in ('actions','mask',*VIEWS):
        if view=='actions':
            raw = [[load('near-actions-fixed-0')]]
        else:
            raw = batch('near-'+view,5 if view=='mask' else 10)
        for models in raw:
            for r in models:
                extra = load(f"adapt-{view}-{r['arm']}-{r['seed']}")
                assert all(extra[k]==r[k] for k in ('view','arm','seed'))
                r.update(extra)
        before = {}
        for objective in ['coverage','contact','adapted']:
            pair = []
            for models in raw:
                vals = []
                for r in models:
                    ix = np.array(r[objective])
                    assert np.array_equal(ix,np.array(r[objective+'_scores']).argmax(1)) and ix.max()<16
                    m = targets[:,np.arange(200),ix]
                    collect(view,r['arm'],r['seed'],objective,m)
                    vals.append(m)
                a = np.array(vals)
                pair.append(a)
                arm = models[0]['arm']
                if view=='actions':
                    actions[objective] = a
                else:
                    for k,metric in [(3,'crossing'),(4,'endpoint_success')]:
                        contrast('near-'+view+'-'+arm+'-'+objective+'-minus-actions',metric,a[:,k],
                                 np.broadcast_to(actions[objective][:,k],a[:,k].shape))
                if objective=='coverage':
                    before[arm] = a
                if objective=='adapted':
                    for k,metric in enumerate(['peak','end','crossing','endpoint_success'],1):
                        contrast('adapted-minus-ordinary-'+view+'-'+arm,metric,a[:,k],before[arm][:,k])
                for k,metric in enumerate(['peak','end','crossing','endpoint_success'],1):
                    contrast('near-'+view+'-'+models[0]['arm']+'-'+objective+'-minus-uniform',metric,
                             a[:,k],np.broadcast_to(uniform[k],a[:,k].shape))
            if len(pair)==2:
                for k,metric in enumerate(['peak','end','crossing','endpoint_success'],1):
                    contrast('near-'+view+'-'+objective+'-roll-minus-observed',metric,pair[1][:,k],pair[0][:,k])
    write('near15','view origin seed selection initial_pct peak_pct endpoint_pct crossing_pct endpoint_success_pct',results)
    native,first = [],None
    for view in VIEWS:
        pair = []
        for models in batch('native-'+view,10):
            a = np.array([r['trials'] for r in models])
            assert a.shape==(10,50,3)
            if first is None:
                first = a[0,:,0]
            assert np.allclose(a[:,:,0],first) and np.all((a[:,:,1]>.95)==a[:,:,2])
            pair.append(a)
            for r,t in zip(models,a):
                native.append([view,r['arm'],r['seed'],100*t[:,1].mean(),
                               *[int((t[:,1]>h).sum()) for h in (.25,.5,.75,.95)]])
        contrast('native-'+view+'-roll-minus-observed','peak',pair[1][:,:,1],pair[0][:,:,1],100)
    write('native15','view origin seed peak_pct over25 over50 over75 successes',native)


if __name__=='__main__':
    predictive()
    mechanism()
    control()
    write('intervals15','group metric first second difference low high seeds positive',intervals)
    print('Verified all cells and wrote',len(intervals),'paired contrasts')
