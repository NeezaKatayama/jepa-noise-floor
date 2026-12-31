import numpy as np,json,csv
from pathlib import Path
selection=json.loads(Path('boundary_selection.json').read_text())
with open('boundary_summary.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['set','method','weight','selected','mean_error_pct','sd_pp','balanced_accuracy_pct','vs10_pp','lo95_pp','hi95_pp','better_seeds','seed0_pct','seed1_pct','seed2_pct','seed3_pct','seed4_pct'])
    for split in ('dev','fresh'):
        data=json.loads(Path(f'boundary_{split}.json').read_text())
        counts=np.array(data['counts'])
        print(split,sum(counts),data.get('constant_error'))
        rng=np.random.default_rng(194)
        ix=rng.integers(5,size=(20000,5))
        ep=rng.integers(len(counts),size=(20000,len(counts)))
        for reg in ('sig','vic'):
            def get(weight):
                rows=[r for r in data['rows'] if r['method']==reg and r['weight']==weight]
                assert [r['seed'] for r in rows]==list(range(5))
                E=np.array([r['errors_by_episode'] for r in rows])
                assert np.allclose(E.sum(1)/counts.sum(),[r['error'] for r in rows])
                return E,100*np.mean([r['balanced_accuracy'] for r in rows])
            ref=get(10)[0]
            for weight in ((.1,1,10,30,100) if split=='dev' else (10,30,100)):
                e,ba=get(weight)
                values=100*e.sum(1)/counts.sum()
                d=e-ref
                boot=np.take_along_axis(d[ix].mean(1),ep,axis=1).sum(1)/counts[ep].sum(1)*100
                row=[values.mean(),values.std(ddof=1),ba,100*d.sum(1).mean()/counts.sum(),*np.quantile(boot,[.025,.975]),(d.sum(1)<0).sum()]
                print(reg,weight,np.round(row,3))
                w.writerow([split,reg,weight,selection[reg]==weight,*row,*values])
