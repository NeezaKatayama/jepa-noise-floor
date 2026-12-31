from fit import encoder,mlp,tag
from pathlib import Path
import json,sys,csv,torch
from torch.nn import functional as F
import numpy as np

def read(split):
    X,_,y,ids=torch.load(split+'.pt',weights_only=True,mmap=True)
    return X,y,ids

def features(enc,x):
    with torch.no_grad():
        return torch.cat([enc(part.float()/255) for part in x.split(128)])

def score(reg,s,size,w,n,t):
    enc=encoder()
    key=tag(reg,s,size,w,n)
    enc.load_state_dict(torch.load('weights/'+key+'.pt',weights_only=True))
    enc.eval()
    z=features(enc,train_x)
    z2=features(enc,eval_x)
    scale=z.var(0).mean().sqrt()
    def noise(x,b):
        return x+t*scale*torch.randn(x.shape,generator=torch.Generator().manual_seed(b+s))
    z=noise(z,900)
    z2=noise(z2,1900 if validation else 2900)
    # Same MLP protocol as run.probe, retaining predictions by episode.
    mu=z.mean(0); sd=z.std(0)+1e-6
    z=(z-mu)/sd
    torch.manual_seed(0)
    m=mlp(32,1,64)
    opt=torch.optim.Adam(m.parameters(),3e-3)
    for _ in range(500):
        j=torch.randint(0,len(z),(1024,))
        loss=F.binary_cross_entropy_with_logits(m(z[j])[:,0],train_y[j])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): yh=(m((z2-mu)/sd)[:,0]>0).float()
    assert torch.isfinite(loss) and torch.isfinite(z2).all()
    err=yh!=eval_y
    ba=1-np.mean([err[eval_y==k].double().mean().item() for k in (0,1)])
    return dict(method=reg,seed=s,episodes=size,weight=w,updates=n,tau=t,
        error=err.double().mean().item(),balanced_accuracy=ba.item(),
        errors_by_episode=torch.bincount(eval_ids-eval_ids.min(),weights=err.float()).int().tolist())

if __name__=='__main__':
    validation=sys.argv[1]=='dev'
    assert sys.argv[1] in ('dev','test')
    X,Y,ids=read('dev')
    train_x,train_y=X[ids<760],Y[ids<760]
    if validation:
        eval_x,eval_y,eval_ids=X[ids>=760],Y[ids>=760],ids[ids>=760]
    else:
        selected=json.loads(Path('selection.json').read_text())
        eval_x,eval_y,eval_ids=read('test')
    assert len(eval_ids.unique())==(100 if validation else 200)
    constant=float(train_y.mean()>.5)
    baseline=torch.bincount(eval_ids-eval_ids.min(),weights=(eval_y!=constant).float()).int()
    out=dict(constant=constant,counts=torch.bincount(eval_ids-eval_ids.min()).tolist(),baseline=baseline.tolist(),
             probe_n=len(train_y),rows=[])
    for reg in ('sig','vic'):
        if validation:
            cases=[(560,w,3000,.5) for w in (.1,1,10)]
        else:
            cases=[(size,1,n,t) for size in (140,560) for n in (600,3000) for t in (0,.5)]
            if selected[reg]!=1:
                cases.extend((560,selected[reg],3000,t) for t in (0,.5))
        for case in cases:
            for s in range(5):out['rows'].append(score(reg,s,*case))
            print(reg,case,np.mean([r['error'] for r in out['rows'][-5:]]),flush=True)
    Path(sys.argv[1]+'.json').write_text(json.dumps(out,allow_nan=False))
    if validation:
        def mean(reg,w):
            return np.mean([r['error'] for r in out['rows'] if r['method']==reg and r['weight']==w])
        choice={reg:min((.1,1,10),key=lambda w:mean(reg,w)) for reg in ('sig','vic')}
        Path('selection.json').write_text(json.dumps(choice))
        print(choice,flush=True)
