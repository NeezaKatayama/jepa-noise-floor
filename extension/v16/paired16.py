"""Audit v13 transfers and analyze the two original scoring rules by initial overlap."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'v13'
MATCHED = HERE.parent/'v15'
N = 10_000


def read(name):
    return json.loads((BASE/'runs'/(name+'.json')).read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def paired_draws(x):
    """Resample the crossed training seeds and entire starts within this group."""
    n,m = x.shape
    assert n==5 and m>0
    rng = np.random.default_rng(13000)
    means = []
    for _ in range(N//100):
        seed = rng.integers(n,size=(100,n,1))
        start = rng.integers(m,size=(100,1,m))
        means.extend(x[seed,start].mean((1,2)))
    return np.quantile(means,[.025,.975])


def compare():
    bank = read('choices')
    initial = 100*np.asarray(bank['initial'])
    outcomes = 100*np.asarray(bank['coverage'])
    assert outcomes.shape==(300,16) and initial.shape==(300,)
    assert initial.min()==0 and np.isfinite(outcomes).all()
    assert outcomes.max()<=95
    result = {}
    for kind in ('contact','goal'):
        i = np.array([read(f'choices-roll-{s}')[kind] for s in range(5)])
        assert i.shape==(5,300) and i.min()>=0 and i.max()<16
        result[kind] = outcomes[np.arange(300),i]
    delta = result['goal']-result['contact']
    y = []
    for name,idx in [('zero',initial==0),('positive',initial>0),('all',initial>=0)]:
        sub = delta[:,idx]
        lo,hi = paired_draws(sub)
        net = result['goal'][:,idx]-initial[idx]
        y.append([name,int(idx.sum()),initial[idx].mean(),outcomes[idx].mean(),
                  result['contact'][:,idx].mean(),result['goal'][:,idx].mean(),
                  sub.mean(),lo,hi,sub.mean()*idx.mean(),int((sub.mean(1)>0).sum()),net.mean(),*paired_draws(net)])
    assert y[0][1]+y[1][1]==300
    assert np.isclose(y[-1][6],sum(row[9] for row in y[:2]))
    prior = next(r for r in rows(BASE/'contrasts13.csv')
                 if (r['metric'],r['first'],r['second'])==('coverage','goal/roll','contact/roll'))
    expected = [float(prior[k]) for k in ('difference_pp','lower_pp','upper_pp')]
    np.testing.assert_allclose(y[-1][6:9],expected,rtol=0,atol=1e-10)
    with (HERE/'overlap16.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('initial_group starts initial_pct uniform_pct contact_pct coverage_pct gain_pp low_pp high_pp contribution_pp positive_seeds change_from_initial_pp net_low_pp net_high_pp'.split())
        w.writerows(y)
    for row in y:
        print(row[0],np.round(row[1:],4))
    # The main text retains v13's aggregate interval. Only the subgroup rows are new.
    with (HERE/'overlaprows16.tex').open('w') as f:
        for name,n,ini,u,c,g,d,lo,hi,*other in y[:2]:
            label = 'Zero' if name=='zero' else 'Positive'
            print(f'{label} & {n} & {ini:.2f} & {u:.2f} & {c:.2f} & {g:.2f} & '+
                  f'${d:.2f}\\,[{lo:.2f},{hi:.2f}]$'+r'\\',file=f)
        print(r'\bottomrule',file=f)


def validate():
    for mode in ('observed','detached','roll'):
        data = np.array([[read(f'frozen-{s}')[origin+'/'+mode]['by_episode']
                          for s in range(5)] for origin in ('observed','roll')])
        assert data.shape==(2,5,400) and data.min()>=0 and data.max()<=9
        reduced = (data[0]-data[1]).sum(1)/36
        assert (reduced>0).all()
        if mode=='observed':
            assert data.sum((1,2)).tolist()==[4041,3300]
        print(mode, 'reduction by seed',np.round(reduced,3))
    scores=np.genfromtxt(BASE/'counts.csv',delimiter=',',names=True)
    for k in ('one','roll'):
        assert len(scores)==20 and scores[k+'_positive9'].sum()==scores['one_positive9'].sum()
    d9=(scores['one_fixed9']-scores['roll_fixed9'])/40
    d20=(scores['one_fixed20']-scores['roll_fixed20'])/40
    assert (d20>d9).all() and np.isclose((d20-d9).mean(),7.15)
    for view,err in [('rgb',[42.23,43.18]),('blur',[41.93,41.04]),('masks',[36.80,24.54])]:
        r=next(r for r in rows(MATCHED/'intervals15.csv') if r['group']==view+'-refit' and r['metric']=='error')
        assert int(r['seeds'])==10 and [round(float(r[k]),2) for k in ['first','second']]==err
    print('Checked the encoder contrasts, horizon comparison and matched-input reference.')


if __name__=='__main__':
    validate()
    compare()
