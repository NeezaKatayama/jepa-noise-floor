"""Exploratory control for the support of the coverage regression targets."""
from near15 import (Path, sys, json, np, torch, OUT, OLD, write, fit_score, restore, mask_restore,
                    frames, prepare, ARMS, transition)


def inputs(folder,name):
    bank = json.loads((OUT/(name+'.json')).read_text())
    x = torch.load(folder/(name+'.pt'),weights_only=True)
    u = torch.tensor(bank['commands'],dtype=torch.float32)[:,:16]/256-1
    assert len(x)==len(u)
    return x,u


@torch.no_grad()
def features(pair,view,net):
    x,u = pair
    if view=='actions':
        return u.repeat_interleave(4,2).flatten(2)
    enc,f = net
    if view=='mask':
        z = enc(*frames(x.numpy()))
    else:
        z = enc(prepare(x,view).float()/255)
    q = z[:,None].expand(-1,16,-1)
    for k in range(8):
        q = transition(f,q,u[:,:,k//4])
    return q


def run(folder,view,seeds):
    train,test = [inputs(folder,name) for name in ('extra','starts')]
    bank = json.loads((OUT/'extra.json').read_text())
    assert bank['base']==7200000 and len(train[0])==225 and len(test[0])==200
    y = torch.tensor(bank['traces'],dtype=torch.float32)[:,:16,-1].reshape(-1)
    assert len(y)==3600
    for s in seeds:
        for arm in (('fixed',) if view=='actions' else ARMS):
            key = f'adapt-{view}-{arm}-{s}'
            if (OUT/(key+'.json')).exists():
                continue
            if view=='actions':
                net = None
            elif view=='mask':
                net = mask_restore(OLD/'weights',arm,s)
            else:
                net = restore(folder,view,arm,s)
            x = features(train,view,net).flatten(0,1)
            h = fit_score(x,y,coverage=True)
            with torch.no_grad():
                values = h(features(test,view,net))
            assert values.shape==(200,16) and torch.isfinite(values).all()
            write(key,dict(view=view,arm=arm,seed=s,adapted=values.argmax(1).tolist(),
                           adapted_scores=values.tolist()))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],map(int,sys.argv[3:]))
