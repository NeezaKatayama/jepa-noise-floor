"""Summarize the distribution of coverage targets before any action ranking."""
from eval15 import Path, sys, load, windows, write
import torch

if __name__=='__main__':
    labels = {}
    for policy in ('mix','open'):
        for split in ('fit','test'):
            d = load(Path(sys.argv[1]),policy,split)
            w = windows(d)
            y,c = w[3:]
            labels[policy+'-'+split] = dict(n=len(y),positive=int(y.sum()),mean=float(c.mean()),
                    maximum=float(c.max()),over75=int((c>.75).sum()),over95=int((c>.95).sum()))
    write('support',labels)
    print(labels)
