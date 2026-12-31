"""Fit a single channel basis from unlabelled training patches only."""
from pathlib import Path
import numpy as np, sys, torch
torch.set_num_threads(2)
work=Path(sys.argv[1])
def tokens(split):
    return torch.from_numpy(np.load(work/f"tokens-{split}.npy",mmap_mode='c'))
train=tokens("train")
assert train.shape==(40800,64,384)
if len(sys.argv)>2:
    basis=np.load(sys.argv[2])
    mu,W,val=[torch.from_numpy(basis[k]) for k in ("mu","W","eigenvalues")]
    assert mu.shape==(384,) and W.shape==(384,64) and torch.isfinite(W).all()
else:
    Y=train[::20].reshape(-1,384).double()
    mu=Y.mean(0)
    val,vec=torch.linalg.eigh(torch.cov(Y.T))
    assert val[-64]>0
    W=vec[:,-64:]/val[-64:].sqrt()
    W=W*torch.sign(W[W.abs().argmax(0),torch.arange(64)])
np.savez(work/"basis.npz",mu=mu.numpy(),W=W.numpy(),eigenvalues=val.numpy())
print("PCA variance fraction",float(val[-64:].sum()/val.sum()),flush=True)
for split in ("train","fit","test"):
    z=tokens(split)
    out=np.lib.format.open_memmap(work/f"reduced-{split}.npy",dtype=np.float32,mode="w+",shape=(len(z),64,64))
    for i in range(0,len(z),256):
        proj=(z[i:i+256].float()-mu.float())@W.float()
        assert torch.isfinite(proj).all()
        out[i:i+len(proj)]=proj.numpy()
    out.flush()
    print(split,len(z),flush=True)
