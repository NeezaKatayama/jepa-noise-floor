"""Paired error growth, native Push-T and separate candidate-ranking statistics."""
import json,csv
from pathlib import Path
import numpy as np
def save(name,headers,rows):
    with open(name+'.csv','w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(headers.split());w.writerows(rows)
def stats(x):
    rng=np.random.default_rng(1010)
    means=x[rng.integers(len(x),size=(100000,len(x)))].mean(1)
    return [x.mean(),*np.quantile(means,[.025,.975]),int((x>0).sum())]
d=np.genfromtxt('counts.csv',names=True,delimiter=',')
rows=[]
for key in ['one','roll','oneBlind','rollBlind','supervised','dense9','dense10']:
    change=(d[key+'_fixed20']-d[key+'_fixed9'])/40
    rows.append([key,*stats(change)])
    if key=='one':one=change
    if key=='roll':rows.append(['one_minus_roll',*stats(one-change)])
print(rows[:3],flush=True)
save('growth','comparison mean_pp low_pp high_pp positive_seeds',rows)
def read(a):return json.loads(Path('runs/'+a+'.json').read_text())
random=np.array(read('random'))
assert len(random)==50 and (random[:,0]<.95).all()
print('random',random.mean(0))
rows=[];arrays={}
for arm in ['one','observed','roll']:
    values=[]
    for s in range(5):
        r=read(f'{arm}-{s}')
        assert (r['seed'],r['mode'])==(s,arm)
        c=np.array(r['native']);b=np.array(r['rank'])
        assert np.allclose(c[:,0],random[:,0]) and (b[:,3]<.5).all()
        if arm=='one' and s==0:
            ref=b[:,[0,1,3,5]]
            print('bank',len(b),'chance',b[:,5].mean(),'initial',b[:,3].mean())
            print('n and positives',[(r[k]['n'],r[k]['positive']) for k in ('4','8')])
        assert np.array_equal(ref,b[:,[0,1,3,5]])
        v=[]
        for k in ['4','8']:
            t=r[k];assert sum(t['by_episode'])==t['errors']
            v.extend([t['errors']/t['n'],t['balanced']])
        v.extend([c[:,2].mean(),c[:,1].mean(),(b[:,4]>.95).mean(),(b[:,1]==b[:,2]).mean(),b[:,4].mean()])
        block=np.array(read(f'block-{arm}-{s}'))
        assert np.array_equal(block[:,:2],b[:,:2])
        v.extend([(block[:,3]>.95).mean(),block[:,3].mean()])
        rows.append([arm,s,*v]);values.append(v)
    arrays[arm]=np.array(values)*100
    print(arm,'means',arrays[arm].mean(0).round(4),'sds',arrays[arm].std(0,ddof=1).round(4))
save('push_scores','arm seed err4 balanced4 err8 balanced8 native_success peak_coverage bank_success retrieval bank_coverage block_success block_coverage',rows)
for name in ['one','observed']:
    diff=arrays['roll']-arrays[name]
    print('unrolled minus',name,diff[:,[0,2,4,6]].round(2))
# Crossed resampling of fixed probe runs and shared test cases. Conditions remain paired.
rng=np.random.default_rng(2027)
rows=[]
for name in ['one','observed']:
    for score in ['4','8','native','bank','block']:
        def outcomes(arm,s):
            r=read(f'{arm}-{s}')
            if score=='block':return (np.array(read(f'block-{arm}-{s}'))[:,3]>.95).astype(float)
            if score=='native':return np.array(r['native'])[:,2]
            if score=='bank':return (np.array(r['rank'])[:,4]>.95).astype(float)
            h=r[score];assert h['n']==400*(17-int(score))
            return np.array(h['by_episode'])/(17-int(score))
        delta=np.stack([outcomes('roll',s)-outcomes(name,s) for s in range(5)])*100
        n=delta.shape[1];boots=[]
        for _ in range(100):
            u=rng.integers(5,size=(100,5,1));v=rng.integers(n,size=(100,1,n))
            boots.extend(delta[u,v].mean((1,2)))
        rows.append([name,score,delta.mean(),*np.quantile(boots,[.025,.975])])
save('push_differences','reference metric roll_minus_reference_pp low high',rows)
