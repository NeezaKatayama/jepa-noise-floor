"""Generate displayed numbers without hand-copying table entries."""
from pathlib import Path
import csv
import numpy as np
from analyze19 import A,B,S

def rows(file):
    with (Path("results")/(file+".csv")).open() as f:
        return list(csv.DictReader(f))
def pick(file,**keys):
    chosen=[r for r in rows(file) if all(str(v)==r[k] for k,v in keys.items())]
    assert len(chosen)==1,(file,keys)
    return chosen[0]
def f(x,n=2):
    v=f"{float(x):.{n}f}"
    if float(v)==0:v=f"{0:.{n}f}"
    return v
def ci(x,key="gain",n=2):
    return "$"+f(x[key],n)+r"\;["+f(x["lo"],n)+","+f(x["hi"],n)+"]$"
def line(*v):
    return " & ".join(map(str,v))+r"\\"
def save(key,r):
    Path("tables",key+".tex").write_text("\n".join(r+[r"\bottomrule"])+"\n")
def rc(what,m):
    return pick("rgb_contrasts",contrast=what,fit=m)
def rate(a,m):
    return f(pick("rgb",encoder=a,fit=m)["error"])
def one(kind,h,lo=0,hi=19):
    return pick("oned",seed_min=lo,seed_max=hi,time="long"+str(h),contrast=kind)
names=dict(zip(A,["O","O-cut","P-cut","P"]))
def main():
    Path("tables").mkdir(exist_ok=True)
    matrix=[]
    for a in ("obs_cut","roll_cut","obs","roll"):
        if a=="obs":matrix.append(r"\midrule")
        matrix.append(line(names[a],*[rate(a,m) for m in (*B,"endpoint")]))
    save("matrix",matrix)
    primary=[]
    for label,k in [("Detached","cut"),("Full","full")]:
        t=rc(k,"obs")
        primary.append(line(label,ci(t),ci(rc(k,"endpoint")),ci(rc(k+"_minus_endpoint","obs")),t["favorable"]+"/10"))
    save("primary",primary)
    warm=[]
    for m,name in (("obs","Observed"),("roll","Feedback")):
        warm.append(line(name,rate(m,"original"),rate(m,"continue_"+m),rate(m,m),ci(rc("original_to_warm_"+m,m))))
    save("continued",warm)
    direct=[]
    for k,l,n in (("commands","Commands","3,600"),("fit","Initial RGB + commands","3,600"),("train","Initial RGB + commands","21,600")):
        r=pick("rgb",encoder="direct",fit=k)
        m="commands" if k=="commands" else "direct_"+k
        direct.append(line(l,n,f(r["error"]),ci(rc(m,"roll_cut")),ci(rc(m,"roll"))))
    save("direct",direct)
    fixed=[]
    for method in ("obs_cut","roll_cut","obs","roll"):
        r=pick("fixed",encoder=method)
        fixed.append(line(names[method],f(r["step4"]),f(r["step8"]),ci(r,"growth"),rate(method,"obs")))
    save("fixed",fixed)
    diag=[]
    labels={"rank":"Effective rank","trace":r"$\mathrm{tr}(C)$","e1":r"$V_1$","e4":r"$V_4$","e8":r"$V_8$",
            "we1":r"$Q_1$","we4":r"$Q_4$","we8":r"$Q_8$","jac":r"$\|J\|_2$","wjac":r"$\|J_w\|_2$"}
    assoc=[]
    for k,label in labels.items():
        q=pick("metrics",fit="obs",metric=k)
        cut,full=[pick("association",contrast=m,metric=k) for m in ("cut","full")]
        n=2 if k in ("rank","trace") else 3
        if k in ("e1","jac"):diag.append(r"\midrule")
        diag.append(line(label,*[f(q[a],n) for a in ("obs_cut","roll_cut","obs","roll")],f(cut["pearson"]),f(full["pearson"])))
        if k in ("e1","jac"):assoc.append(r"\midrule")
        def loo(r):
            return "$["+f(r["leave_one_min"])+","+f(r["leave_one_max"])+"]$"
        assoc.append(line(label,ci(cut,"change",n),f(cut["spearman"]),loo(cut),f(full["spearman"]),loo(full)))
    save("metrics",diag)
    save("associations",assoc)
    onelines=[]
    for k,n in (("original","Original"),("replaced","Replaced")):
        for key,name in (("first","Observed"),("second","Feedback")):
            onelines.append(line(n if key=="first" else "",name,*[f(one(k,h)[key]) for h in (9,15,20)]))
        if k=="original":onelines.append(r"\midrule")
    save("oned",onelines)
    subset=[]
    for lo,hi in [(0,3),(4,19),(0,19)]:
        q=one("replaced",20,lo,hi)
        subset.append(line(f"{lo}--{hi}",f(one("original",20,lo,hi)["gain"]),f(q["first"]),f(q["second"]),ci(q) if lo else (ci(q) if hi==19 else f(q["gain"])),q["favorable"]+"/"+str(hi-lo+1)))
    save("subset",subset)
    cohort=[]
    for q in rows("cohorts"):
        cohort.append(line(q["first_seed"]+"--"+q["last_seed"],"Prior" if q["starts"]=="prior" else "New",f(q["observed"]),f(q["roll"]),ci(q),q["favorable"]+"/10"))
    save("cohort",cohort)
    variations=[]
    for s in S:
        val=lambda a,k:float(pick("rgb_seeds",seed=s,encoder=a,fit=k)["error"])
        variations.append(line(s,*[f(val(a,"obs")) for a in ("obs_cut","roll_cut","obs","roll")],
                      *[f(val(a,"endpoint")-val(b,"endpoint")) for a,b in (("obs_cut","roll_cut"),("obs","roll"))]))
    save("seeds",variations)
    extra=[]
    for label,k in (("O-cut vs.\\ P-cut","cut"),("O vs.\\ P","full"),("Difference","interaction"),
                    ("O vs.\\ O-cut","detach_obs"),("P vs.\\ P-cut","detach_pred")):
        extra.append(line(label,*[ci(rc(k,m)) for m in B]))
    save("extra",extra)
if __name__=="__main__":main()
