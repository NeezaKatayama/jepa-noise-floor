import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exp_c import train_c,data
from run import TAUS,probe
import torch
for s in map(int,sys.argv[1:]):
    n,_=train_c('sig',100.,4,s)
    _,_,C,O=data(16000,1,70000+s)
    with torch.no_grad(): z=n.enc(O[:,0])
    g=torch.Generator().manual_seed(s)
    for t in TAUS[:6]:
        x=z+t*z.var(0).mean().sqrt()*torch.randn(z.shape,generator=g)
    err=probe(x[:8000],C[:8000,0],x[8000:],C[8000:,0],steps=800)
    Path(f'a4-{s}.json').write_text(json.dumps(dict(seed=s,error=err)))
