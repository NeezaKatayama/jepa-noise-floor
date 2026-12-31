from pathlib import Path
import json,csv,numpy as np
def load(name):return json.loads(Path('rgb/'+name+'.json').read_text())
rnd=np.array(load('random'))
def metrics(trials):
    v=np.array(trials)
    assert np.allclose(v[:,0],rnd[:,0]) and len(v)==50
    return [v[:,2].sum(),v[:,1].mean()]
print('random',metrics(rnd),'initial',rnd[:,0].mean())
out={}
with open('image_scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('method seed n positive error balanced successes mean_peak_coverage'.split())
    w.writerow(['random','','','','','',*metrics(rnd)])
    for a in ('one','observed','roll'):
        values=[]
        for s in range(5):
            r=load(f'{a}-{s}')
            assert r['mode']==a and r['seed']==s
            row=[r[k] for k in ['n','positive','error','balanced']]+metrics(r['trials'])
            w.writerow([a,s,*row]);values.append(row)
        out[a]=np.array(values)
        print(a,out[a].mean(0),out[a].std(0,ddof=1))
for a in ['one','observed']:print('roll minus',a,(out['roll']-out[a])[:,2:])
