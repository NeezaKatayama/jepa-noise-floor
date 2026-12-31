"""Evaluate the ten-target observed-input control on the long test set.

Use the original training schedule from v13/controls.py and the readout
and evaluation splits from v13/experiment.py. Run from any directory.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "v13"
sys.path.insert(0, str(BASE))
from experiment import JEPA, F, contact, errors, readout, rollout, sigreg, torch


def fit_observed(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 999)
    _, actions, observations = rollout(20000, 12, seed + 10)
    short = rollout(12000, 9, 90000 + seed)
    net = JEPA(16)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=3000)
    for _ in range(3000):
        episode = torch.randint(0, 20000, (512,), generator=g)
        start = torch.randint(0, 3, (512,), generator=g)
        ix = start[:, None] + torch.arange(11)
        z = net.enc(observations[episode[:, None], ix])
        a = actions[episode[:, None], ix[:, :10]]
        pred = net.f(z[:, :10], a)
        loss = F.mse_loss(pred, z[:, 1:]) + 10 * sigreg(torch.cat([z[:, 0], z[:, -1]]), g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
    assert torch.isfinite(loss)
    return net.eval(), short, loss.item()


def evaluate(seed):
    net, (states, actions, observations), loss = fit_observed(seed)
    with torch.no_grad():
        p = net.enc(observations[:, 0])
        for k in range(9):
            p = net.f(p, actions[:, k])
    labels = contact(states[:, 9])
    # Fit the classifier and its standardization ONLY on the original split.
    frozen = readout(p, labels)
    result = dict(seed=seed, n=4000, short9=errors(frozen, p, labels), loss=loss)
    states, actions, observations = rollout(12000, 20, 190000 + seed)
    with torch.no_grad():
        p = net.enc(observations[:, 0])
        for k in range(20):
            p = net.f(p, actions[:, k])
            h = k + 1
            if h in (9, 15, 20):
                labels = contact(states[:, h])
                result[f"fixed{h}"] = errors(frozen, p, labels)
                result[f"positive{h}"] = int(labels[8000:].sum())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="*", type=int, default=list(range(20)))
    parser.add_argument("--out", type=Path, default=HERE / "observed")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for s in args.seeds:
        if not 0 <= s < 20:
            raise ValueError(s)
        row = evaluate(s)
        path = args.out / f"seed-{s}.json"
        path.write_text(json.dumps(row, allow_nan=False) + "\n")
        print(row, flush=True)
