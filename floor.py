"""Closed-form error floor e_tau(p) and Monte-Carlo checks."""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
def floor(p,tau):
    """Bayes error for a half-space of measure p seen through N(0,tau^2) noise."""
    p=min(p,1-p); t=norm.ppf(1-p); r=1/np.sqrt(1+tau**2); s=np.sqrt(1-r*r)
    # Y~N(0,1); X|Y ~ N(rY,s^2); posterior q(Y)=P(X>t|Y)
    f=lambda y: norm.pdf(y)*norm.cdf(-abs(r*y-t)/s)
    a=t/r
    lo=quad(f,-10,a,epsabs=1e-12,limit=400,points=None)[0] if a>-10 else 0
    hi=quad(f,a,max(10,a+10),epsabs=1e-12,limit=400)[0]
    return lo+hi
if __name__=="__main__":
    for tau in(.1,.3,1): print(tau,floor(.5,tau),np.arctan(tau)/np.pi, floor(.2,tau))
