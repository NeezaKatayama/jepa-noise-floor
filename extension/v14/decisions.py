"""Fresh Push-T candidates. Scores use no outcome from the decision bank."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from vision import Task, frames, commands, load, transition, mlp
from planning import restore, features


def fitting_coverage(fit):
    _, _, actions, hits, lengths = fit
    labels = torch.zeros(len(lengths), 17)
    env = Task(obs_type='pixels')
    for i, n in enumerate(lengths):
        seed = 1200000+i
        rng = np.random.default_rng(seed)
        _, info = env.reset(seed=seed)
        for t in range(int(n)):
            if t % 4 == 0:
                a = commands(info, rng)
            assert torch.equal(torch.tensor(a, dtype=torch.float32)/256-1, actions[i,t])
            env.hit = False
            _, _, _, _, info = env.step(a)
            assert env.hit == bool(hits[i,t])
            labels[i,t+1] = float(info['coverage'])
    env.close()
    return labels


def generate(folder):
    env = Task(obs_type='pixels')
    actions = 20+472*torch.rand(300,16,2,2,generator=torch.Generator().manual_seed(2600000))
    images, hit, coverage, init = [], [], [], []
    for i, candidates in enumerate(actions.numpy()):
        hr, cr = [], []
        for k, pair in enumerate(candidates):
            obs, _ = env.reset(seed=2500000+i)
            if k == 0:
                images.append(obs.copy())
                init.append(float(env._get_coverage()))
            else:
                assert np.array_equal(obs, images[-1])
            for a in pair.repeat(4,0):
                env.hit = False
                _, _, _, _, info = env.step(a)
            hr.append(bool(env.hit))
            cr.append(float(info['coverage']))
        hit.append(hr)
        coverage.append(cr)
        if (i+1)%50 == 0:
            print('starts',i+1,flush=True)
    env.close()
    x,d = frames(images)
    u = actions/256-1
    nearest = ((u[:,:,1]-d[:,None,[1,3]])**2).sum(-1).argmin(1)
    torch.save((x,d,u),folder/'decisions.pt')
    row = dict(initial=init,hit=hit,coverage=coverage,nearest=nearest.tolist())
    Path('runs/choices.json').write_text(json.dumps(row,allow_nan=False)+'\n')


def readout(z,y,objective):
    torch.manual_seed(0)
    head = mlp(16,1,64)
    opt = torch.optim.Adam(head.parameters(),.003)
    for _ in range(500):
        j = torch.randint(len(z),(256,))
        loss = objective(head(z[j])[:,0],y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


def fit_and_pick(net, fit, labels, bank):
    z, y, ids = features(net,fit,8)
    i,t = torch.nonzero(torch.arange(9)[None,:]+8<=fit[-1][:,None]).T
    assert torch.equal(i, ids) and torch.equal(y,fit[3][i,t+7])
    mu, sd = z.mean(0), z.std(0)+1e-6
    z = (z-mu)/sd
    hit = readout(z,y,F.binary_cross_entropy_with_logits)
    goal = readout(z,labels[i,t+8],F.mse_loss)
    with torch.no_grad():
        x,d,a = bank
        enc, f = net
        p = enc(x,d)[:,None].expand(-1,16,-1)
        for k in range(8):
            p = transition(f,p,a[:,:,k//4])
        p = (p-mu)/sd
        scores = torch.stack([hit(p)[:,:,0],goal(p)[:,:,0]])
        assert torch.isfinite(scores).all()
        picks = scores.argmax(2).tolist()
        return dict(contact=picks[0],goal=picks[1])


if __name__ == '__main__':
    folder, job = Path(sys.argv[1]), sys.argv[2]
    if job == 'bank':
        generate(folder)
    elif job == 'labels':
        torch.save(fitting_coverage(load(folder,'fit')),folder/'coverage.pt')
    else:
        assert job in ('one','observed','roll')
        data = [load(folder,k) for k in ('fit','coverage','decisions')]
        for s in range(5):
            row = fit_and_pick(restore(Path('weights'),job,s),*data)
            Path(f'runs/choices-{job}-{s}.json').write_text(json.dumps(row)+'\n')
            print(job,s,flush=True)
