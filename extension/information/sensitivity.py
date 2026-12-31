"""Secondary analysis: independent draws, calibration scale and a 10% higher scale."""
from readout import predict,Z,P,Y,te
import torch,numpy as np,csv
with open('sensitivity.csv','w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['h','scale_factor','draw','balanced_error'])
    for k,h in enumerate([1,3]):
        z=Z[:,k+3];p=P[:,k];y=Y[:,k];label=y[te].numpy()
        rms=(p[:400]-z[:400]).square().mean().sqrt()
        for factor in (1.,1.1):
            errors=[]
            for i in range(20):
                g=torch.Generator().manual_seed(90100+h*20+i)
                u=z+factor*rms*torch.randn(z.shape,generator=g)
                err=predict(u,y,True)!=label
                value=np.mean([err[label==v].mean() for v in (0,1)])
                errors.append(value);w.writerow([h,factor,i,value])
            print(h,factor,np.mean(errors),np.std(errors,ddof=1))
