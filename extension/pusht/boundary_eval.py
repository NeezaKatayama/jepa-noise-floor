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
    z2=noise(z2,1900 if validation else 3900)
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
    X,Y,ids=read('dev')
    train_x,train_y=X[ids<760],Y[ids<760]
    selection={}
    for validation in (True,False):
        if validation:
            eval_x,eval_y,eval_ids=X[ids>=760],Y[ids>=760],ids[ids>=760]
            out=json.loads(Path('dev.json').read_text())
            weights=(30,100)
        else:
            eval_x,eval_y,eval_ids=read('fresh')
            assert set(eval_ids.tolist())==set(range(1060,1260))
            out=dict(counts=torch.bincount(eval_ids-1060).tolist(),rows=[],constant_error=float((eval_y!=float(train_y.mean()>.5)).double().mean()))
            weights=(10,30,100)
        for reg in ('sig','vic'):
            for w in weights:
                rows=[score(reg,s,560,w,3000,.5) for s in range(5)]
                print(validation,reg,w,np.mean([r['error'] for r in rows]),flush=True)
                out['rows'].extend(rows)
            if validation:
                selection[reg]=min((.1,1,10,30,100),key=lambda w:np.mean([r['error'] for r in out['rows'] if r['method']==reg and r['weight']==w]))
        if validation:
            Path('boundary_selection.json').write_text(json.dumps(selection))
        Path('boundary_dev.json' if validation else 'boundary_fresh.json').write_text(json.dumps(out,allow_nan=False))
