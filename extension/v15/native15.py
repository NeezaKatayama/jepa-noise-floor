"""Run the previous closed-loop placement protocol for each new network."""
from near15 import (Path, sys, torch, np, OUT, write, load, windows, forecast,
                    fit_score, native_codes, restore, prepare)
from replan import evaluate


def run(folder,reference,view,arm,s):
    fit = load(reference,'mix','fit')
    wf = windows(fit)
    net,f = restore(folder,view,arm,s)
    x = native_codes(net,folder,view,'fit')
    p = forecast(x,f,wf)
    h = fit_score(p,wf[4],coverage=True)
    def preprocess(images):
        return (prepare(torch.from_numpy(np.stack(images)),view).float()/255,)
    trials = evaluate((net,f),h,preprocess=preprocess)
    assert len(trials)==50 and all((t[1]>.95)==bool(t[2]) for t in trials)
    write(f'native-{view}-{arm}-{s}',dict(view=view,arm=arm,seed=s,trials=trials))


if __name__=='__main__':
    for seed in map(int,sys.argv[5:]):
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],seed)
