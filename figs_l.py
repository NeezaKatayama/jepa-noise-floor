import json,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.ticker import FixedLocator,FixedFormatter,NullFormatter
plt.rcParams.update({"font.size":8,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"legend.frameon":False})
D=defaultdict(list)
for w in"01":
    for l in open(f"d{w}.jsonl"): r=json.loads(l);D[r["H"],r["d"],r["reg"],r["lam"]].append(r)
out=[]
for k in sorted(D):
    v=D[k]; m=lambda q,n:f"${np.mean([r[q] for r in v]):.{n}f} \\pm {np.std([r[q] for r in v],ddof=1):.{n}f}$"; e=[r["mlp"][5] for r in v]
    row=[str(k[0]),str(k[1]),{"sig":"SIGReg","vic":"VICReg"}[k[2]],f"${k[3]:g}$",m("one",3),m("Dstsp",2),m("DH",3),m("sw",3),f"${np.mean(e):.3f} \\pm {np.std(e,ddof=1):.3f}$"]
    out.append(" & ".join(row)+r" \\"); print(len(v),k,row[4:],"range Dstsp",min(r["Dstsp"] for r in v),max(r["Dstsp"] for r in v),"alive",np.mean([r["alive"] for r in v]),"floor",v[0]["floor"][5])
open("tex/tableD.tex","w").write("\n".join(out[:6])+"\n\\midrule\n"+"\n".join(out[6:])+"\n")
f,ax=plt.subplots(1,2,figsize=(6.3,2.4))
for (H,d,r,l),v in sorted(D.items()):
    c={"vic":"#d55e00","sig":"#4292c6" if l==1 else "#08306b"}[r]; mk="o" if d==4 else "^"
    for a,q,s in((ax[0],"Dstsp",.0),(ax[1],"DH",0)): a.scatter([x["one"] for x in v],[x[q] for x in v],marker=mk,s=14,facecolors=c if H==10 else "none",edgecolors=c,lw=.8)
for a,y,t,ref in((ax[0],r"$D_{\rm stsp}$ (attractor geometry)","(a)",.0111),(ax[1],r"$D_H$ (power spectrum)","(b)",.0229)):
    a.axhline(ref,color="k",ls=":",lw=.8); a.set(yscale="log",xscale="log",xlabel="one-step latent error (relative)",ylabel=y); a.set_title(t,fontsize=8,loc="left"); a.xaxis.set_major_locator(FixedLocator([.01,.02,.05,.1])); a.xaxis.set_major_formatter(FixedFormatter(["0.01","0.02","0.05","0.1"])); a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_minor_formatter(NullFormatter()); a.set_xlim(.009,.11)
from matplotlib.lines import Line2D as L
ax[1].legend(handles=[L([],[],marker="s",ls="",color=c,label=n,ms=4) for c,n in(("#d55e00","VICReg"),("#4292c6",r"SIGReg $\lambda=1$"),("#08306b",r"SIGReg $\lambda=10$"))]+[L([],[],marker="o",mfc="none",ls="",color="gray",label="1-step training",ms=4),L([],[],marker="o",ls="",color="gray",label="10-step training",ms=4)],fontsize=6,loc="center left",bbox_to_anchor=(1,.5))
ax[1].yaxis.set_major_locator(FixedLocator([.02,.05,.1,.2,.5])); ax[1].yaxis.set_major_formatter(FixedFormatter(["0.02","0.05","0.1","0.2","0.5"]))
f.tight_layout(); f.savefig("tex/figures/fig4.pdf")
