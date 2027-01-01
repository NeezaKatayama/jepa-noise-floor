"""Vector diagrams for the comparison and the paired reductions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.lines as lines
import csv,sys
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans",
                     "mathtext.fontset":"dejavusans","axes.spines.top":False,
                     "axes.spines.right":False})
blue="#205689"
teal="#007467"
ink="#172F43"
gray="#526675"
orange="#A1431E"
pale="#edf3f7"
def save(f,name):
    f.savefig("figures/"+name+".pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(f)
def design():
    f=plt.figure(figsize=(7.3,2.05),facecolor="white")
    ax=f.add_axes([0,0,1,1])
    ax.set(xlim=(0,730),ylim=(0,205))
    ax.axis("off")
    def txt(x,y,s,size=10,bold=False,c=ink,ha="center"):
        ax.text(x,y,s,fontsize=size,ha=ha,va="center",color=c,fontweight="bold" if bold else "normal")
    for x,title in [(94,"A    Train jointly"),(333,"B    Keep only the adapter"),(600,"C    Classify contact")]:
        txt(x,190,title,10,True)
    def box(x,y,w,h,c):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0,rounding_size=4",fc=c,ec="none"))
    def edge(x,y,x2,y2):
        ax.annotate("",(x2,y2),(x,y),arrowprops=dict(arrowstyle="-|>",color=gray,lw=1.15,mutation_scale=10,shrinkA=1.2,shrinkB=1.8))
    for y,c,b,s,t in [(133,blue,"#e8f1fa","O-cut","Observed inputs"),(54,teal,"#ddf2ec","P-cut","Predicted inputs")]:
        box(94,y,182,59,b)
        txt(94,y+10,s,10.4,True,c)
        txt(94,y-11,t,9.5,False,c)
        edge(187,y,232,99 if y>80 else 89)
    box(333,94,198,103,pale)
    txt(333,119,"Freeze each encoder",10,True)
    txt(333,95,"Discard its transition",9.6)
    txt(333,72,"Use the same fit budget",9.6)
    for y,s,t in [(133,"Forecast","Refit dynamics, then roll out"),(54,"Final image","Encode the real last frame")]:
        box(600,y,252,59,"#f1f3f5")
        txt(600,y+10,s,10,True)
        txt(600,y-11,t,9.2)
        edge(433,99 if y>80 else 89,472,y)
    txt(365,8,"Both training rules stop the gradient at intermediate inputs. Each readout has its own fit.",9.4,False,gray)
    save(f,"design")
def dots():
    f=plt.figure(figsize=(7.25,2.78))
    from matplotlib.ticker import MaxNLocator
    arms=[("obs_cut","roll_cut","A   Intermediate inputs detached"),("obs","roll","B   Full gradients")]
    vals=[]
    for a,b,_ in arms:
        X=[]
        for s in range(10,20):
            with np.load(f"runs/{a}-{s}.npz") as i,np.load(f"runs/{b}-{s}.npz") as j:
                X.append([(i[k].sum()-j[k].sum())/72 for k in ("obs","endpoint")])
        vals.append(np.array(X))
    v=np.array(vals)
    low=min(v.min()-.5,-.5)
    high=max(v.max()+.5,.5)
    ticks=MaxNLocator(5).tick_values(low,high)
    for j,(x,(_,_,title)) in enumerate(zip(vals,arms)):
        ax=f.add_axes([.08+.49*j,.236,.41,.63])
        ax.set_title(title,loc="left",color=ink,fontsize=10.7,pad=8,fontweight="bold")
        ax.set_xticks(ticks[(ticks>=low)&(ticks<=high)])
        ax.set(xlim=(low,high),ylim=(19.6,9.4),yticks=np.arange(10,20))
        ax.tick_params(axis="both",length=0,labelsize=8.6,pad=4,colors=gray)
        ax.set_ylabel("Seed",color=gray,size=9)
        ax.grid(axis="x",linewidth=.5,color="#dae3eb")
        ax.axvline(0,color="#778998",lw=1)
        for i,(xf,xi) in enumerate(x,10):
            ax.plot([xf,xi],[i,i],lw=1.2,color="#99aebe",zorder=1)
            ax.scatter(xf,i,s=22,color=teal,marker="o",zorder=4)
            ax.scatter(xi,i,s=25,facecolor="white",edgecolor=orange,marker="s",lw=1.25,zorder=3)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#a4b4bf")
        ax.set_xlabel("Error reduction (percentage points)",fontsize=8.8,labelpad=3,color=ink)
    f.legend(handles=[lines.Line2D([],[],ls="",marker="o",color=teal,label="Forecast, fresh observed transition",ms=5.4),
                      lines.Line2D([],[],ls="",marker="s",markerfacecolor="white",color=orange,label="Actual final image",ms=5.4)],
             ncol=2,frameon=False,fontsize=9.2,loc="lower center",bbox_to_anchor=(.5,-.02))
    save(f,"paired")
if __name__=="__main__":
    design()
    if "--design" not in sys.argv:dots()
