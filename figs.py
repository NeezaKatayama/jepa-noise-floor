import json,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import norm,t as T; from collections import defaultdict; from floor import floor
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"legend.frameon":False})
def load(p):
    D=defaultdict(list)
    for w in "01":
        for l in open(f"{p}{w}.jsonl"): r=json.loads(l); D[r["reg"],r["lam"],r["d"]].append(r)
    return D
B,C=load("b"),load("c"); TA=np.array([0,.05,.1,.2,.3,.5,1.])
a=json.load(open("a.json"))
f,ax=plt.subplots(1,2,figsize=(6.3,2.5)); x=np.linspace(.01,1,100)
ax[0].plot(x,[floor(.5,t) for t in x],"k",lw=2,label="Gaussian latent: floor, $p=1/2$"); ax[0].plot(x,[floor(.2,t) for t in x],"k--",lw=1.2,label="Gaussian latent: floor, $p=0.2$")
for m,c in((.9,"#d55e00"),(.99,"#0072b2")): ax[0].plot(x,norm.cdf(-m/np.sqrt(1-m*m+x*x)),color=c,label=f"two-mode latent, $m={m}$")
ax[0].set(yscale="log",ylim=(1e-6,.5),xlabel=r"latent noise $\tau$",ylabel="mode error"); ax[0].legend(fontsize=6.5,loc="lower right"); ax[0].set_title("(a) unit-variance latents",fontsize=8)
for s,mk,c in(("half-space","o","k"),("ball","s","#0072b2"),("slab","^","#d55e00"),("XOR","D","#009e73"),("stripes","v","#cc79a7")):
    r=[o for o in a if o["set"]==s and o["d"]==32]; ax[1].plot([o["tau"] for o in r],[o["err"] for o in r],mk,ms=4,color=c,label=s,mfc="none")
ax[1].plot(np.linspace(.001,.5,50),np.arctan(np.linspace(.001,.5,50))/np.pi,"k",label="floor"); ax[1].set(xlabel=r"latent noise $\tau$",ylabel="Bayes mode error"); ax[1].legend(fontsize=6.5); ax[1].set_title("(b) partitions of Gaussian space, $d=32$",fontsize=8)
f.tight_layout(); f.savefig("tex/figures/fig1.pdf")
def panel(D,name,cfg):
    f,ax=plt.subplots(1,2,figsize=(6.3,2.6),sharey=True)
    for i,d in enumerate((4,16)):
        for (r,l),c,lab,ls in cfg:
            v=np.array([q["mlp"] for q in D[r,l,d]]); m,s=v.mean(0),v.std(0,ddof=1)
            ax[i].plot(TA,m,ls,color=c,marker="o",ms=2.5,lw=1.1,label=lab); ax[i].fill_between(TA,m-s,m+s,color=c,alpha=.15,lw=0)
        ax[i].plot(TA,np.mean([q["floor"] for q in D["sig",1.,d]],0),"k",lw=2,label="floor (exact Gaussian)")
        ax[i].set(xlabel=r"injected latent noise $\tau$",title=f"latent dimension $d={d}$"); ax[i].title.set_fontsize(8)
    ax[0].set_ylabel("mode error of MLP probe"); ax[1].legend(fontsize=6.3,loc="upper left"); f.tight_layout(); f.savefig(f"tex/figures/{name}.pdf")
bl=["#9ecae1","#4292c6","#08519c","#08306b"]
panel(C,"fig2",[(("vic",1.),"#d55e00","VICReg","-"),(("sig",1.),bl[0],r"SIGReg $\lambda=1$","-"),(("sig",10.),bl[1],r"SIGReg $\lambda=10$","-"),(("sig",100.),bl[3],r"SIGReg $\lambda=100$","-")])
panel(B,"fig3",[(("vic",1.),"#d55e00","VICReg","-"),(("sig",.1),bl[0],r"SIGReg $\lambda=0.1$","-"),(("sig",1.),bl[1],r"SIGReg $\lambda=1$","-"),(("sig",10.),bl[3],r"SIGReg $\lambda=10$","-"),(("mode",1.),"#009e73",r"mode-wise SIGReg $\lambda=1$","-")])
ms=lambda v,k=2:f"{np.mean(v):.{k}f} \\pm {np.std(v,ddof=1):.{k}f}"
N={"sig":"SIGReg","vic":"VICReg","mode":"Mode-wise SIGReg"}
def cert(r): return max((f-e)/2 for f,e in zip(r["floor"][1:],r["mlp"][1:]))
for nm,D in(("C",C),("B",B)):
    out=[]
    for k in sorted(D,key=lambda k:(k[2],k[0],k[1])):
        v=D[k]; g=lambda q,i=None,kk=3:ms([r[q] if i is None else r[q][i] for r in v],kk)
        row=[str(k[2]),N[k[0]],f"${k[1]:g}$",f"${g('mlp',0)}$",f"${g('mlp',5)}$",f"${g('mlp',6)}$",(lambda q: f"${ms(q,3)}$" if np.mean(q)>0 else "none")([cert(r) for r in v])]
        if nm=="B": row=row[:3]+[f"${g('mlp',0)}$",f"${g('mlp',5)}$",(lambda q: f"${ms(q,3)}$" if np.mean(q)>0 else "none")([cert(r) for r in v]),f"${g('ro_tau',4,2)}$",f"${g('ro_err',4)}$",f"${g('succ',None,2)}$"]
        out.append(" & ".join(row)+r" \\"); print(nm,len(v),k,"tvr",g("tv_rand"),"part",g("part",None,1),row[3:])
    i=len(out)//2; open(f"tex/table{nm}.tex","w").write("\n".join(out[:i])+"\n\\midrule\n"+"\n".join(out[i:])+"\n")
print("floors C",[floor(.5,t) for t in(.5,1)],"B p",np.mean([r["p"] for v in B.values() for r in v]),np.mean([r["floor"] for r in B["sig",1.,4]],0))
z=[(o["err"]-o["floor"])/o["se"] for o in a]; print("MC n",len(z),"halfspace mean abs dev",np.mean([abs(o["err"]-o["floor"]) for o in a if o["set"]=="half-space"]),"max shortfall",min(o["err"]-o["floor"] for o in a))
