"""Generate frozen LeWM features on the original expert archive."""
import sys
from pathlib import Path
import hdf5plugin,h5py,numpy as np,torch
from replay import Task,labels
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'information'))
from transfer import model

def sample(b,n,s):
    rng=np.random.default_rng(7100)
    keys,group=np.unique(s[b].astype(float).round(3),axis=0,return_inverse=True)
    ids=rng.permutation(len(keys))
    pieces=np.split(ids,[len(ids)//5,3*len(ids)//5])
    print('groups',list(map(len,pieces)),flush=True)
    out=[]
    for k,part in enumerate(pieces):
        for g in part:
            choices=np.flatnonzero((group==g)&(n>=26))
            for i in rng.choice(choices,min(12,len(choices)),replace=False):
                t=rng.integers(n[i]-25)
                out.append((k,g,i,t))
    return np.array(out).T

@torch.inference_mode()
def main(data,weights,device):
    torch.set_num_threads(1)
    m=model(weights).to(device)
    f=h5py.File(data,rdcc_nbytes=50000000)
    b,n,a,s=[f[key][:] for key in ('ep_offset','ep_len','action','state')]
    assert len(b)==18685 and len(a)==2336736 and b[-1]+n[-1]==len(a)
    v=torch.from_numpy(a)
    valid=v[~torch.isnan(v).any(1)]
    mu,sd=valid.mean(0),valid.std(0)
    print('valid',len(valid),mu.tolist(),sd.tolist(),flush=True)
    split,g,i,t=sample(b,n,s)
    j=b[i]+t
    acts=v[j[:,None]+np.arange(25)]
    assert torch.isfinite(acts).all()
    A=((acts-mu)/sd).reshape(-1,5,10)
    env=Task()
    zlist=[];ys=[];ds=[]
    for start in range(0,len(i),16):
        pixels=[]
        for episode,offset in zip(i[start:start+16],t[start:start+16]):
            r=b[episode]
            y,d=labels(env,s[r:],a[r:],offset)
            ys.append(y);ds.append(d)
            pixels.append(f['pixels'][r+offset+np.array([0,5,10,15,25])])
        x=torch.from_numpy(np.stack(pixels)).flatten(0,1).permute(0,3,1,2).float()/255
        assert x.shape[1:]==(3,224,224)
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        for batch in x.split(32):
            token=m.encoder(batch.to(device),interpolate_pos_encoding=True).last_hidden_state[:,0]
            zlist.append(m.projector(token).cpu())
        if start%160==0:print(start,len(i),np.max(ds,axis=0),flush=True)
    Z=torch.cat(zlist).reshape(-1,5,192)
    preds=[]
    for z,act in zip(Z.split(64),A.split(64)):
        ctx=z[:,:3].to(device)
        u=m.action_encoder(act.to(device))
        for k in range(3):
            p=m.predict(ctx[:,-3:],u[:,k:k+3])[:,-1:]
            ctx=torch.cat([ctx,p],1)
        preds.append(ctx[:,[3,5]].cpu())
    P=torch.cat(preds)
    assert torch.isfinite(P).all() and torch.isfinite(Z).all()
    print('max discrepancies',np.max(ds,axis=0),flush=True)
    np.savez_compressed('expert.npz',Z=Z.numpy(),P=P.numpy(),A=A.numpy(),Y=np.array(ys,np.float32),
                        I=i,T=t,G=g,S=split,D=ds,mean=mu.numpy(),sd=sd.numpy(),valid=len(valid))
if __name__=='__main__':main(*sys.argv[1:])
