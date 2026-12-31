"""Additional fixed grid. Same five initializations and minibatches as v4."""
from pathlib import Path
import sys,torch
import fit
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    fit.X,fit.A,_,fit.ids=torch.load('train.pt',mmap=True,weights_only=True)
    for w in (30,100):
        fit.run(int(sys.argv[1]),sys.argv[2],560,w)
