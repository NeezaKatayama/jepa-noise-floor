"""Cross frozen encoder origins with fresh transition training on Push-T."""
from pathlib import Path
import json
import sys
import torch
from torch.nn import functional as F
from planning import restore, contact_score
from vision import load, mlp, transition

ORIGINS = ('observed', 'roll')
MODES = ('observed', 'detached', 'roll')


@torch.no_grad()
def encode(enc, data):
    x, d, a, _, n = data
    pairs = zip(x.flatten(0, 1).split(512), d.flatten(0, 1).split(512))
    z = torch.cat([enc(u, v) for u, v in pairs]).reshape(len(n), 17, 16)
    return z, a, torch.nonzero(torch.arange(13)[None, :] + 4 <= n[:, None])


def refit(cache, mode, seed):
    z, actions, valid = cache
    torch.manual_seed(3000 + seed)
    f = mlp(18, 16)
    opt = torch.optim.AdamW(f.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .002, total_steps=3000)
    g = torch.Generator().manual_seed(999 + seed)
    for _ in range(3000):
        i, t = valid[torch.randint(len(valid), (64,), generator=g)].T
        torch.randint(4, (64,), generator=g)  # match vision.train's unused shift
        p = z[i, t]
        outputs = []
        for k in range(4):
            if mode == 'observed':
                p = z[i, t+k]
            elif mode == 'detached':
                p = p.detach()
            p = transition(f, p, actions[i, t+k])
            outputs.append(p)
        target = z[i[:, None], t[:, None] + torch.arange(1, 5)]
        loss = F.mse_loss(torch.stack(outputs, 1), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    assert torch.isfinite(loss)
    return f.eval()


def run(folder, seed):
    train, fit, test = [load(folder, split) for split in ('train', 'fit', 'test')]
    results = {}
    for origin in ORIGINS:
        enc, _ = restore(Path('weights'), origin, seed)
        enc.requires_grad_(False)
        initial = [v.detach().clone() for v in enc.parameters()]
        cache = encode(enc, train)
        for mode in MODES:
            pred = refit(cache, mode, seed)
            row = contact_score((enc, pred), fit, test, 8)
            assert row['n'] == 3600 and sum(row['by_episode']) == row['errors']
            assert all(torch.equal(a, b) for a, b in zip(initial, enc.parameters()))
            results[origin + '/' + mode] = row
            print(seed, origin, mode, row['errors'], flush=True)
    Path(f'runs/frozen-{seed}.json').write_text(json.dumps(results, allow_nan=False)+'\n')


if __name__ == '__main__':
    for s in map(int, sys.argv[2:]):
        run(Path(sys.argv[1]), s)
