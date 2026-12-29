"""Switching-rate bound: sets under a stationary Gaussian AR(1) with coefficient rho, d=8."""
import numpy as np; from scipy.stats import chi2,norm
r=np.random.default_rng(1);d=8;n=1000000
for rho in(.9,.95,.99):
    x=r.normal(size=(n,d));y=rho*x+(1-rho**2)**.5*r.normal(size=(n,d)); q=chi2.ppf(.5,d);k=norm.ppf(.75)
    f={"half":lambda h:h[:,0]>0,"ball":lambda h:(h**2).sum(1)>q,"slab":lambda h:abs(h[:,0])>k,"xor":lambda h:h[:,0]*h[:,1]>0}
    b=np.arccos(rho)/np.pi; print(rho,"bound",round(b,4),"sojourn",round(1/b,1),{k:round((g(x)!=g(y)).mean(),4) for k,g in f.items()})
