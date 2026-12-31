"""Exploratory ridge sensitivity with fixed expert windows and class labels."""
import csv,sys
from grouped import D,Z,P,A,Y,cal,tr,te,predict,np,torch

def balanced(x,y):
    e=predict(x,y,True)!=y[te].numpy()
    return np.mean([e[y[te].numpy()==k].mean() for k in (0,1)])

@torch.inference_mode()
def restandardize(path,device):
    from transfer import model
    net=model(path).to(device)
    raw=A.reshape(len(A),25,2)*torch.tensor(D['sd'])+torch.tensor(D['mean'])
    c=raw[cal].reshape(-1,2)
    alt=((raw-c.mean(0))/c.std(0)).reshape(-1,5,10)
    forecasts=[]
    for z,a in zip(Z.split(64),alt.split(64)):
        ctx=z[:,:3].to(device)
        act=net.action_encoder(a.to(device))
        for j in range(3):
            p=net.predict(ctx[:,-3:],act[:,j:j+3])[:,-1:]
            ctx=torch.cat([ctx,p],1)
        forecasts.append(ctx[:,[3,5]].cpu())
    return torch.cat(forecasts)

if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,'../information')
        alt=restandardize(*sys.argv[1:])
        np.save('alternate.npy',alt.numpy())
    else:alt=torch.from_numpy(np.load('alternate.npy'))
    with open('robustness.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('norm horizon forecast cal_rms primary_iso mean_iso sd_iso'.split())
        for norm,est in [('full',P),('local',alt)]:
            for k,h in enumerate([1,3]):
                z,p,y=Z[:,k+3],est[:,k],Y[:,k]
                rms=(z[cal]-p[cal]).square().mean().sqrt()
                def noise(seed):
                    return balanced(z+rms*torch.randn(z.shape,generator=torch.Generator().manual_seed(seed)),y)
                draws=[noise(71000+100*h+i) for i in range(20)]
                w.writerow([norm,h,balanced(p,y),rms.item(),noise(31000+h),np.mean(draws),np.std(draws,ddof=1)])
