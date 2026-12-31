"""Post hoc evaluation on the same native starts as planning.native."""
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F
from decisions import features, load, readout, restore, transition, Task


def coverage_score(net,fit,labels):
    z,_,ids = features(net,fit,8)
    i,t = torch.nonzero(torch.arange(9)[None,:]+8<=fit[-1][:,None]).T
    assert torch.equal(i,ids)
    mu,sd = z.mean(0), z.std(0)+1e-6
    score = readout((z-mu)/sd,labels[i,t+8],F.mse_loss)
    return lambda p: score((p-mu)/sd)[:,0]


from vision import frames

@torch.no_grad()
def evaluate(net,score,preprocess=frames):
    env=Task(obs_type="pixels")
    enc,f=net
    trials=[]
    for j in range(50):
        x,_=env.reset(seed=1500000+j)
        best=initial=float(env._get_coverage())
        for k in range(15):
            g=torch.Generator().manual_seed(1600000+15*j+k)
            a=torch.rand((64,2,2),generator=g)*472+20
            start=enc(*preprocess([x])).expand(64,-1)
            for it in range(3):
                z=start
                for t in range(8):z=transition(f,z,a[:,t//4]/256-1)
                dist=-score(z)
                assert torch.isfinite(dist).all()
                elite=a[dist.topk(8,largest=False).indices]
                target=elite[0,0]
                if it<2:
                    more=elite.mean(0)+elite.std(0).clamp_min(12)*torch.randn(56,2,2,generator=g)
                    a=torch.cat([elite,more.clamp(20,492)])
            for _ in range(4):
                env.hit=False
                x,_,done,trunc,info=env.step(target.numpy())
                best=max(best,float(info['coverage']))
                if done or trunc:break
            if done or trunc:break
        trials.append([initial,best,int(info['is_success'])])
    env.close()
    return trials


if __name__ == '__main__':
    cache = Path(sys.argv[1])
    seed = int(sys.argv[2])
    fit,labels = (load(cache,k) for k in ('fit','coverage'))
    for arm in ('one','observed','roll'):
        net = restore(Path('weights'),arm,seed)
        trials = evaluate(net,coverage_score(net,fit,labels))
        ref = json.loads(Path('runs/random.json').read_text())
        assert len(trials)==len(ref)==50
        assert all(abs(a[0]-b[0])<1e-8 for a,b in zip(trials,ref))
        Path(f'runs/replan-{arm}-{seed}.json').write_text(json.dumps(trials,allow_nan=False)+'\n')
        print(arm,seed,sum(x[2] for x in trials),sum(x[1] for x in trials)/50,flush=True)
