"""Recompute paper results from the records. Works without model weights."""
import csv,json
from pathlib import Path
from functools import lru_cache
import numpy as np

A=("obs","obs_cut","roll_cut","roll")
B=("obs","roll_cut","roll")
S=tuple(range(10,20))
OUT=Path("results")
def write(name,cols,rows):
    with (OUT/(name+".csv")).open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(cols.split())
        for r in rows:
            assert len(r)==len(cols.split())
            w.writerow(r)
def load(path):
    return json.loads(Path(path).read_text())
@lru_cache(None)
def W(n,stream,draws=10000):
    return np.random.default_rng(19000+stream).multinomial(n,np.full(n,1/n),size=draws)/n
def pair(d):
    # rows = matched fits, columns = entire episodes. Reuse indices on both sides.
    s,n=d.shape
    if n==1:
        means=(W(s,0,100000)*d[:,0]).sum(1)
    else:
        means=(np.einsum("bi,si->bs",W(n,1),d)*W(s,0)).sum(1)
    assert np.isfinite(means).all()
    return [d.mean(),*np.quantile(means,[.025,.975]),int((d.mean(1)>0).sum())]
def stats(a,b):
    return [a.mean(),b.mean(),*pair(a-b)]

def oned():
    counts={}
    raw=[]
    for rule in ("obs","roll"):
        for s in range(20):
            name="observed" if rule=="obs" else "roll"
            d=load(f"oned/{name}-{s}.json")
            assert d["origin"]==name and d["seed"]==s and d["n"]==4000
            for m in ("original","replaced"):
                raw.append([s,rule,m,*[d[m][k] for k in ("short9","long9","long15","long20")]])
            if s<4 and rule=="obs":
                r=load(f"continuation/observed-{s}.json")
                assert r["original"]==d["original"] and r["seed"]==s
                raw.append([s,rule,"continued",*[r["continued"][k] for k in ("short9","long9","long15","long20")]])
    write("oned_counts","seed encoder fit short9 long9 long15 long20",raw)
    for _,a,m,*vs in raw:
        for k,v in zip(("short9","long9","long15","long20"),vs):
            counts.setdefault((a,m,k),[]).append(v/40.)
    contrasts=[]
    for h in ("short9","long9","long15","long20"):
        def arr(a,m):
            return np.asarray(counts[a,m,h])[:,None]
        for start,end in ((0,20),(0,4),(4,20)):
            o,p,r,u=[arr(a,m)[start:end] for a,m in
                      (("obs","original"),("roll","original"),("obs","replaced"),("roll","replaced"))]
            for key,x,y in [("original",o,p),("replaced",r,u),("obs_changes",o,r),("roll_changes",p,u),("attenuation",o-p,r-u)]:
                contrasts.append([start,end-1,h,key,*stats(x,y)])
        c=arr("obs","continued")
        for key,x,y in [("continuation",arr("obs","original")[:4],c),("continued_vs_fresh",c,arr("obs","replaced")[:4])]:
            contrasts.append([0,3,h,key,*stats(x,y)])
    write("oned","seed_min seed_max time contrast first second gain lo hi favorable",contrasts)

def corr(x,y):
    return float(np.corrcoef(x,y)[0,1])
def ranks(x):
    return np.array([np.sum(x<t)+.5*np.sum(x==t) for t in x])

def image():
    d={}
    count=None
    pos=None
    for s in S:
        for a in A+("direct",):
            with np.load(f"runs/{a}-{s}.npz") as z:
                r={k:z[k] for k in z.files}
            d[a,s]=r
            if count is None:count,pos=r["count"],r["positive"]
            assert np.array_equal(count,r["count"]) and np.array_equal(pos,r["positive"])
            assert all(np.isfinite(v).all() for v in r.values())
    assert np.all(count==9) and count.shape==(800,) and pos.sum()==3821
    def e(a,k):
        v=np.array([d[a,s][k] for s in S])
        assert v.shape==(10,800) and (v>=0).all() and (v<=count).all()
        return 100.*v/count
    def metric(a,k):
        return np.array([d[a,s][k].mean() for s in S])
    assert all(d['direct',s]["nfit"]==3600 and d['direct',s]["ntrain"]==21600 for s in S)
    assert np.all(e("direct","commands")==e("direct","commands")[0])
    rates=[]
    seeds=[]
    stage=B+("original","endpoint")
    for a in A+("direct",):
        ms=("fit","train","commands") if a=="direct" else stage
        if a in ("obs","roll"):ms+=("continue_obs",)
        if a=="roll":ms+=("continue_roll",)
        for m in ms:
            x=e(a,m)
            rates.append([a,m,x.mean(),x.mean(1).std(ddof=1),*pair(x)[1:3]])
            seeds.extend([s,a,m,v] for s,v in zip(S,x.mean(1)))
    write("rgb","encoder fit error sd lo hi",rates)
    write("rgb_seeds","seed encoder fit error",seeds)
    con=[]
    def contrast(key,fit,x,y):
        con.append([key,fit,*stats(x,y)])
    for label,a,b in (("cut","obs_cut","roll_cut"),("full","obs","roll"),
                      ("detach_obs","obs","obs_cut"),("detach_pred","roll","roll_cut")):
        for m in stage:
            contrast(label,m,e(a,m),e(b,m))
        for m in B:
            contrast(label+"_minus_endpoint",m,e(a,m)-e(b,m),e(a,"endpoint")-e(b,"endpoint"))
    for m in B:
        contrast("interaction",m,e("obs",m)-e("roll",m),e("obs_cut",m)-e("roll_cut",m))
        def excess(a,b):
            return (e(a,m)-e(b,m))-(e(a,"endpoint")-e(b,"endpoint"))
        contrast("excess_interaction",m,excess("obs","roll"),excess("obs_cut","roll_cut"))
    for a in A:
        contrast("direct_fit",a,e("direct","fit"),e(a,"obs"))
        contrast("direct_train",a,e("direct","train"),e(a,"obs"))
        contrast("commands",a,e("direct","commands"),e(a,"obs"))
    for a in ("obs","roll"):
        for m in (("obs",) if a=="obs" else ("roll","obs")):
            contrast("original_to_warm_"+m,a,e(a,"original"),e(a,"continue_"+m))
            contrast("warm_to_fresh_"+m,a,e(a,"continue_"+m),e(a,m))
    contrast("continued_own","original_rules",e("obs","continue_obs"),e("roll","continue_roll"))
    contrast("continued_both","obs",e("obs","continue_obs"),e("roll","continue_obs"))
    write("rgb_contrasts","contrast fit first second gain lo hi favorable",con)
    keys=["rank","trace","e1","e4","e8","we1","we4","we8","jac","wjac"]
    diag=[]
    associations=[]
    raw=[]
    for a in A:
        for m in B+("original",):
            for s in S:
                r=d[a,s]
                eig=r["eig"]
                prob=eig/eig.sum()
                assert np.isclose(eig.sum(),r["trace"]) and np.isclose(r["rank"],np.exp(-(prob*np.log(prob)).sum()))
                raw.append([s,a,m,r[m].sum()/72,*[r[k if k in ("rank","trace") else m+"_"+k].mean() for k in keys]])
    write("metrics_seeds","seed encoder fit contact "+" ".join(keys),raw)
    for m in B+("original",):
        for k in keys:
            col=k if k in ("rank","trace") else m+"_"+k
            diag.append([m,k,*[metric(a,col).mean() for a in A]])
            if m!="obs":continue
            for label,a,b in (("cut","obs_cut","roll_cut"),("full","obs","roll")):
                x=metric(a,col)-metric(b,col)
                y=(e(a,m)-e(b,m)).mean(1)
                leave=[corr(np.delete(x,j),np.delete(y,j)) for j in range(10)]
                associations.append([label,k,*pair(x[:,None]),corr(x,y),corr(ranks(x),ranks(y)),min(leave),max(leave)])
    write("metrics","fit metric "+" ".join(A),diag)
    write("association","contrast metric change lo hi positive pearson spearman leave_one_min leave_one_max",associations)

def limits():
    # Previous, independently archived evidence. Keep this out of the new sample.
    base=Path("../v18/studies")
    ctrl=[]
    ref=np.array(load("../v13/runs/random.json"))
    for mode in ("coverage","pose"):
        for a in ("observed","roll"):
            m=np.array([load(base/f"planning/{a}-{mode}-{s}.json") for s in range(10)])
            assert m.shape==(10,50,3) and not m[:,:,2].any()
            assert np.allclose(m[:,:,0],ref[None,:,0])
            ctrl.append([mode,a,*stats(100*m[:,:,1],100*np.broadcast_to(ref[:,1],m[:,:,1].shape))])
    write("planning","objective origin learned random learned_minus_random lo hi positive",ctrl)
    f={}
    for a in ("observed","roll"):
        for k in ("fresh","frame8"):
            f[a,k]=np.array([load(base/f"fetchruns/{a}-{s}.json")[k] for s in range(10)])
    pos=f["observed","fresh"][0,2]
    assert all(np.all(v[:,2]==pos) for v in f.values())
    def ber(k):
        delta=f["observed",k]-f["roll",k]
        val=0.
        draws=0.
        for j,n in enumerate((pos,9-pos)):
            num=delta[:,j]
            val+=50*num.sum(1)/n.sum()
            draws+=50*np.einsum("bi,si->bs",W(400,1),num)/np.einsum("bi,i->b",W(400,1),n)[:,None]
        return val.mean(),(draws*W(10,0)).sum(1)
    x,u=ber("fresh")
    y,v=ber("frame8")
    write("fetch","forecast final_state interaction lo hi",[[x,y,x-y,*np.quantile(u-v,[.025,.975])]])

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    limits()
    image()
    oned()
