"""Recompute the archived decoders plus two input controls."""
from pathlib import Path
import json,sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run import train,probe,rollout,contact
for s in map(int,sys.argv[1:]):
    n,_,_=train('sig',10.,16,s)
    S,A,O=rollout(12000,9,90000+s)
    with torch.no_grad():
        z=n.enc(O)
        p=z[:,0]
        for k in range(9): p=n.f(p,A[:,k])
    y=contact(S)[:,9]
    a,b=slice(4000,8000),slice(8000,None)
    def score(x):return probe(x[a],y[a],x[b],y[b])
    cal=(p-z[:,9])[:4000]
    iso=z[:,9]+torch.randn(p.shape,generator=torch.Generator().manual_seed(80000+s))*cal.square().mean().sqrt()
    r=dict(seed=s,actual=score(p),iso=score(iso),raw=score(torch.cat([O[:,0],A],1)),encoded=score(torch.cat([z[:,0],A],1)),actions=score(A))
    print(r,flush=True)
    Path(f'control-{s}.json').write_text(json.dumps(r))
