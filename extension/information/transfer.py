"""Frozen LeWM checkpoint on independent simulated Push-T episodes."""
import os,sys,hashlib
from pathlib import Path
os.environ['SDL_VIDEODRIVER']='dummy'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pixels import Task
import numpy as np,torch
from torch import nn
from transformers import ViTConfig,ViTModel
from module import ARPredictor,Embedder,MLP
from jepa import JEPA
F=nn.functional
def model(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'
    enc=ViTModel(ViTConfig(image_size=224,patch_size=14,hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768),add_pooling_layer=False)
    pred=ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,depth=6,heads=16,mlp_dim=2048,dim_head=64,dropout=.1)
    proj=lambda:MLP(192,2048,192,norm_fn=nn.BatchNorm1d)
    m=JEPA(enc,pred,Embedder(input_dim=10,emb_dim=192),proj(),proj())
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return m.eval()

def episode(env,i):
    seed=560000+i
    rng=np.random.default_rng(seed)
    x,info=env.reset(seed=seed)
    frames=[x]; acts=[]; labels=[]
    for k in range(25):
        if k<10:
            if k%5==0: goal=info['block_pose'][:2]+rng.normal(0,35,2)
            a=((goal-info['pos_agent'])/100).clip(-1,1)
        else:
            if k==10:
                # Open-loop future actions chosen at the forecast origin.
                v=(info['block_pose'][:2]-info['pos_agent'])/100
                future=(v*.55+rng.normal(0,.26,(3,2))).clip(-1,1)
            a=future[(k-10)//5]
        acts.append(a)
        env.hit=False
        x,_,done,trunc,info=env.step(info['pos_agent']+100*a)
        if k+1 in (5,10,15,25):frames.append(x)
        if k+1 in (15,25):labels.append(env.hit)
        if (done or trunc) and k<24:return None
    return np.stack(frames),np.array(acts),np.array(labels),seed

@torch.inference_mode()
def main(path,device):
    m=model(path).to(device)
    env=Task(obs_type='pixels')
    chunks=[];i=0
    while len(chunks)<125:
        batch=[]
        while len(batch)<16:
            r=episode(env,i);i+=1
            if r is not None:batch.append(r)
        X,A,Y,I=[np.stack(x) for x in zip(*batch)]
        x=torch.from_numpy(X).flatten(0,1).permute(0,3,1,2).float()/255
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        x=F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        z=torch.cat([m.projector(m.encoder(v.to(device),interpolate_pos_encoding=True).last_hidden_state[:,0]).cpu() for v in x.split(32)]).reshape(16,5,192)
        chunks.append((z,torch.tensor(A).float(),torch.tensor(Y).float(),torch.tensor(I)))
        if len(chunks)%10==0:print(len(chunks)*16,flush=True)
    env.close()
    Z,A,Y,I=[torch.cat(x) for x in zip(*chunks)]
    cal=A[:400].reshape(-1,2)
    actions=((A-cal.mean(0))/cal.std(0)).reshape(-1,5,10)
    preds=[]
    for z,a in zip(Z.split(64),actions.split(64)):
        ctx=z[:,:3].to(device)
        a=m.action_encoder(a.to(device))
        for j in range(3):
            next_z=m.predict(ctx[:,-3:],a[:,j:j+3])[:,-1:]
            ctx=torch.cat([ctx,next_z],1)
        preds.append(ctx[:,[3,5]].cpu())
    P=torch.cat(preds)
    assert torch.isfinite(P).all() and torch.isfinite(Z).all()
    np.savez_compressed('transfer.npz',Z=Z.numpy(),P=P.numpy(),A=actions.numpy(),Y=Y.numpy(),I=I.numpy())
    print(Y.mean(0),Z.std(),P.std(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
