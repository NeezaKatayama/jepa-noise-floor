"""RGB scoring on the unchanged 300-start action bank and 50 native starts."""
from evaluate14 import (Path,sys,json,torch,Task,pixels,load,restore,ORIGINS,
                        transition,encoded,windows,forecast,fit_score,write)
from replan import evaluate


def bank():
    env = Task(obs_type='pixels')
    initial = []
    outcomes = json.loads(Path('runs/choices.json').read_text())
    for j in range(300):
        x,_ = env.reset(seed=2500000+j)
        assert abs(env._get_coverage()-outcomes['initial'][j])<1e-10
        initial.append(x.copy())
    env.close()
    actions = 20+472*torch.rand(300,16,2,2,generator=torch.Generator().manual_seed(2600000))
    return pixels(initial),actions/256-1


@torch.no_grad()
def choose(net,scores,options):
    x,u = options
    enc,f = net
    z = enc(x)[:,None].expand(-1,16,-1)
    for k in range(8):
        z = transition(f,z,u[:,:,k//4])
    v = torch.stack([h(z) for h in scores])
    assert v.shape==(2,300,16) and torch.isfinite(v).all()
    return v.argmax(2).tolist()


def run(folder,policy,seed):
    fit = load(folder,policy,'fit')
    w = windows(fit)
    options = bank()
    for arm in ORIGINS:
        net = restore(folder,policy,arm,seed)
        z = forecast(encoded(net[0],fit),net[1],w)
        h = fit_score(z,w[3])
        goal = fit_score(z,w[4],coverage=True)
        contact,coverage = choose(net,[h,goal],options)
        trials = evaluate(net,goal,preprocess=lambda images:(pixels(images),))
        row = dict(policy=policy,arm=arm,seed=seed,contact=contact,goal=coverage,trials=trials)
        ref = json.loads(Path('runs/random.json').read_text())
        assert len(trials)==50 and all(abs(a[0]-b[0])<1e-10 for a,b in zip(trials,ref))
        write(f'control-{policy}-{arm}-{seed}',row)
        print(policy,arm,seed,sum(t[2] for t in trials),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
