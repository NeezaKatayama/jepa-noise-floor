"""Step-four fixed-head diagnostic and cross-evaluation of old and new model pairs."""
from evaluate19 import sample,score,readout
from fit19 import Path,torch,np,sys,load,fit_score,mlp,transition,adapter,encode,ORIGINS,time
import argparse

def states(f,z,w):
    i,t,u=w[:3]
    p=z[i,t]
    for k in range(8):
        p=transition(f,p,u[:,k])
        if k==3:
            at4=p
    return at4,p

def windows4(w,contacts):
    i,t,u,y,c=w
    return (i,t,u,contacts[i,t+3],c)

def main(a):
    a.out.mkdir(exist_ok=True,parents=True)
    zfit,x,wf,w=sample(a.cache,a.features,a.testfile)
    wf4=windows4(wf,load(a.cache,"mix","fit")[2])
    w4=windows4(w,torch.from_numpy(np.load(a.testfile)["y"]))
    d=np.load(a.previous)
    assert np.array_equal(d["seeds"],np.arange(4900000,4900800))
    from eval15 import windows
    xo=torch.from_numpy(d["x"])
    wo=windows((xo,*[torch.from_numpy(d[k]) for k in ("a","y","n")],torch.zeros(800,17,8)))
    assert len(wo[0])==len(w[0])==7200
    old=np.load("../v18/holdout/scores.npz")
    assert np.array_equal(old["hits"],d["y"]) and np.array_equal(old["actions"],d["a"])
    while True:
        waiting=0
        for seed in range(20):
            for origin in (("obs","roll") if seed<10 else ORIGINS):
                key=f"{origin}-{seed}"
                dest=a.out/(key+".npz")
                if dest.exists():continue
                if seed<10:
                    name="observed" if origin=="obs" else "roll"
                    path=Path(f"../v18/studies/dino/{name}-{seed}.pt")
                    es,_,fs=torch.load(path,map_location="cpu",weights_only=True)
                else:
                    path=a.nets/(key+".pt")
                    if not path.is_file():
                        waiting+=1
                        continue
                    model=torch.load(path,map_location="cpu",weights_only=True)
                    es,fs=model["adapter"],model["obs"]
                enc,f=adapter(),mlp(18,16)
                enc.load_state_dict(es)
                f.load_state_dict(fs)
                enc.requires_grad_(False).eval()
                f.requires_grad_(False).eval()
                z4,z8=states(f,encode(enc,zfit),wf)
                t4,t8=states(f,encode(enc,x),w)
                out={}
                if seed>=10:
                    h=fit_score(z4,wf4[3])
                    with torch.no_grad():
                        out["step4"]=score(h(t4),w4)
                        out["step8"]=score(h(t8),w)
                        out["positives4"]=int(w4[3].sum())
                if origin in ("obs","roll"):
                    _,earlier=states(f,encode(enc,xo),wo)
                    head=fit_score(z8,wf[3])
                    with torch.no_grad():
                        out["prior"]=score(head(earlier),wo)
                        out["current"]=score(head(t8),w)
                    if seed<10:
                        expected=score(torch.from_numpy(old[f"{name}_{seed}_fresh"]),wo)
                        assert np.array_equal(expected,out["prior"])
                    elif (Path("runs")/(key+".npz")).exists():
                        assert np.array_equal(np.load(Path("runs")/(key+".npz"))["obs"],out["current"])
                np.savez_compressed(dest,**out)
                print(key,flush=True)
        if not a.watch or waiting==0:
            break
        time.sleep(10)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("cache","features","testfile","previous","nets","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--watch",action="store_true")
    main(p.parse_args())
