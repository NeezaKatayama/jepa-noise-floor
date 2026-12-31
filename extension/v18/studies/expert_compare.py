"""External Push-T check. Same archived histories, actions, labels and ridge protocol.
The public weights may have seen these expert episodes during pretraining.
"""
import sys,json,csv
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
root=Path(sys.argv[1]).resolve()
archive=root/"extension/v7"
sys.path.insert(0,str(archive));sys.path.insert(0,str(root))
from train import mlp,sigreg
import os
here=Path.cwd()
os.chdir(archive)
from grouped import Z,A,Y,P,cal,tr,te,D,predict
os.chdir(here)
assert (len(cal),len(tr),len(te))==(444,888,888)
torch.set_num_threads(1)
W=Z[:,:3]
mu,sd=W[cal].mean((0,1)),W[cal].std((0,1)).clamp_min(1e-6)
X=(Z-mu)/sd

def rollout(z,f,a):
    ctx=list(z[:,:3].unbind(1))
    for h in range(3):
        r=f(torch.cat([*ctx[-3:],a[:,h:h+3].flatten(1)],1))
        ctx.append(ctx[-1]+r)
    return torch.stack([ctx[3],ctx[5]],1)

def fit(s):
    torch.manual_seed(s)
    enc=mlp(192,16)
    f=mlp(3*16+30,16)
    opt=torch.optim.AdamW([*enc.parameters(),*f.parameters()],lr=.001,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=1500)
    g=torch.Generator().manual_seed(999+s)
    proj=torch.Generator().manual_seed(2000+s)
    for _ in range(1500):
        i=cal[torch.randint(len(cal),(64,),generator=g).numpy()]
        z=enc(X[i])
        pred=rollout(z,f,A[i])
        loss=F.mse_loss(pred,z[:,3:])+10*sigreg(torch.cat([z[:,2],z[:,4]]),proj)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    assert torch.isfinite(loss)
    with torch.no_grad():
        return rollout(enc(X[:,:3]),f,A)

def measure(p):
    rates=[]
    for k in (0,1):
        y=Y[:,k]
        label=y[te].numpy()
        error=predict(p[:,k],y,True)!=label
        rates.append(float(50*sum(error[label==v].mean() for v in (0,1))))
    return rates
res=[["LeWM","fixed",*measure(P)],["future_frame","fixed",*measure(Z[:,3:])]]
for s in range(5):
    res.append(["compact",s,*measure(fit(s))])
with open("expert_comparison.csv","w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["model","seed","one_block_balanced_error_pct","three_block_balanced_error_pct"])
    w.writerows(res)
print("reference",res[:2],"compact",np.mean([r[2:] for r in res[2:]],axis=0))
