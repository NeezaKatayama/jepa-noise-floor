"""Exp A: every partition of Gaussian space obeys the floor. Bayes error by nested MC."""
import numpy as np, json
from floor import floor
from scipy.stats import norm, chi2
rng=np.random.default_rng(0)
def sets(d):
    r2=chi2.ppf(.5,d); c=norm.ppf(.75)
    S={"half-space":lambda h:h[...,0]>0,
       "ball":lambda h:(h**2).sum(-1)>r2,
       "slab":lambda h:np.abs(h[...,0])>c,
       "stripes":lambda h:np.sin(3*h[...,0])>0}
    if d>1: S["XOR"]=lambda h:h[...,0]*h[...,1]>0
    return S
out=[]
for d in(1,2,8,32):
  for tau in(.05,.1,.2,.3,.5):
    r=1/np.sqrt(1+tau**2); s=np.sqrt(1-r*r)
    for n,A in sets(d).items():
      e=[]
      for _ in range(10):
        y=rng.normal(size=(1500,1,d)); h=r*y+s*rng.normal(size=(1500,400,d))
        # split halves: decide on one, evaluate on the other -> upward-biased only slightly, never below Bayes in expectation
        a=A(h); q1=a[:,:200].mean(1)>.5; q2=a[:,200:].mean(1)
        e.append(np.where(q1,1-q2,q2).mean())
      out.append(dict(d=d,tau=tau,set=n,err=float(np.mean(e)),se=float(np.std(e)/10**.5),floor=floor(.5,tau)))
json.dump(out,open("a.json","w"))
print("min err-floor in SE:",min((o["err"]-o["floor"])/o["se"] for o in out))
for o in out:
  if o["tau"]==.1: print(o["d"],o["set"],round(o["err"],4),round(o["floor"],4))
