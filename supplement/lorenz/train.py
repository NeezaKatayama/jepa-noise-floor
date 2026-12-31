import torch,torch.nn as nn,torch.nn.functional as F,sys,json,time,numpy as np
from env import *
torch.set_num_threads(1)
def mlp(i,o,h=128): return nn.Sequential(nn.Linear(i,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,o))
def sigreg(z,g,K=64):
    u=F.normalize(torch.randn(z.shape[1],K,generator=g),dim=0); t=torch.linspace(.25,4,10)
    x=(z@u)[...,None]*t; w=torch.exp(-t*t/2)
    err=((x.cos().mean(0)-w)**2+x.sin().mean(0)**2)*w
    return torch.trapezoid(err,t,dim=-1).mean()*len(z)/100     # n-scaled as in Epps-Pulley, constant absorbed in lambda
def vc(z):
    zc=z-z.mean(0); C=zc.T@zc/(len(z)-1)
    return F.relu(1-(zc.var(0)+1e-4).sqrt()).mean()+ (C-torch.diag(torch.diag(C))).pow(2).sum()/z.shape[1]*.04
M=.9
def modesig(z,c,g):                                              # oracle labels; target: +-M on axis 0, unit total variance
    l=0; s=torch.ones(z.shape[1]); s[0]=(1-M*M)**.5
    for k in(0,1):
        m=c==k
        mu=torch.zeros(z.shape[1]); mu[0]=M*(2*k-1)
        l=l+m.float().mean()*sigreg((z[m]-mu)/s,g)
    return l
class JEPA(nn.Module):
    def __init__(s,d): super().__init__(); s.enc=mlp(65,d); s.pred=mlp(d+1,d); s.d=d
    def f(s,z,a): return z+s.pred(torch.cat([z,a[...,None]],-1))
def train(reg,lam,d,seed,steps=3000,bs=512):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed+999)
    S,A,O=rollout(20000,12,seed+10); C=contact(S)
    n=JEPA(d); opt=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    for i in range(steps):
        e=torch.randint(0,20000,(bs,),generator=g); t=torch.randint(0,12,(bs,),generator=g)
        z=n.enc(O[e,t]);z1=n.enc(O[e,t+1]); lp=F.mse_loss(n.f(z,A[e,t]),z1)
        Z=torch.cat([z,z1]); c=torch.cat([C[e,t],C[e,t+1]])
        r={"sig":lambda:sigreg(Z,g),"vic":lambda:vc(Z),"mode":lambda:modesig(Z,c,g)}[reg]()
        opt.zero_grad(); (lp+lam*r).backward(); opt.step(); sch.step()
    return n.eval(),lp.item(),r.item()
