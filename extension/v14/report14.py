"""Generate all new table rows from checked CSV summaries."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

TITLE = dict(mask='Masks, mixed',maskopen='Masks, uniform',mix='RGB, mixed',open='RGB, uniform')
ARM = dict(observed='Observed',roll='Unrolled')
ORDER = list(TITLE)


def data(name):
    with open(name+'14.csv') as f:
        return list(csv.DictReader(f))


def mean(rows,column,**which):
    selected = [float(x[column]) for x in rows if all(x[k]==s for k,s in which.items())]
    assert len(selected)>0 and np.isfinite(selected).all()
    return np.mean(selected)


def fmt(values,digits=2):
    return [f'{x:.{digits}f}' for x in values]


def write(name,rows):
    lines = [r'\midrule' if not row else ' & '.join(row)+r'\\' for row in rows]
    lines.append(r'\bottomrule')
    Path(name+'14.tex').write_text('\n'.join(lines)+'\n')


f = data('forecasts')
c = {(r['pipeline'],r['metric']):r for r in data('contrasts')}
a = data('choices')
p = data('placement')
g = data('geometry')


def result(group,key):
    return [float(c[group,key][k]) for k in ('first','second','first_minus_second','low','high')]


def ci(values):
    u,v,d,l,h = fmt(values)
    return [u,v,'$'+d+rf'\ [{l}, {h}]$']


rows = []
for group in ORDER:
    for m,label in [('refit','Error'),('balanced','Balanced')]:
        rows.append([TITLE[group] if m=='refit' else '',label,*ci(result(group,m))])
    if group!='open': rows.append([])
write('primary',rows)
rows = []
for group in ORDER:
    for arm in ARM:
        row = [TITLE[group] if arm=='observed' else '',ARM[arm]]
        for mode in ['original','refit','swap','shuffle','actions']:
            if mode=='shuffle' and group.startswith('mask'):
                row.append('---')
                continue
            aa = arm if mode!='actions' else 'action'
            vals = [mean(f,key,pipeline=group,arm=aa,setting=mode) for key in ['error_pct','balanced_pct']]
            row += [' / '.join(fmt(vals,1))]
        rows.append(row)
write('sensitivity',rows)
rows = []
for group in ORDER:
    for arm in ARM:
        row = [TITLE[group] if arm=='observed' else '',ARM[arm]]
        vals = [mean(g,k+'_R2',pipeline=group,arm=arm) for k in ('pusher','block','angle','gap')]
        rows.append(row+fmt(vals,3))
write('readouts',rows)
rows = []
for group in ['mix','open']:
    for arm in ARM:
        vals = [mean(a,k,pipeline=group,arm=arm) for k in ('contact_hit_pct','contact_coverage_pct','goal_hit_pct','goal_coverage_pct')]
        rows.append([TITLE[group] if arm=='observed' else '',ARM[arm]]+fmt(vals))
write('selection',rows)
rows = []
for group,label in [('random','Random'),('mask','Masks, mixed'),('mix','RGB, mixed'),('open','RGB, uniform'),
                    ('matched','Simulator, same search'),('reference','Simulator, pose search')]:
    if group=='matched':
        rows.append([])
    for arm in (['fixed'] if group in ['random','matched','reference'] else ARM):
        vals = [mean(p,k,pipeline=group,arm=arm) for k in ('peak_pct','over25_pct','over50_pct','over75_pct','over95_pct')]
        rows.append([label if arm!='roll' else '',ARM.get(arm,'---')]+fmt(vals,1))
write('native',rows)

fig,ax = plt.subplots(figsize=(6.35,2.6),layout='constrained')
ax.axvline(0,color='#424d58',lw=.85)
for j,(key,title,color,marker) in enumerate([('refit','Original coordinates','#214e77','o'),
                                           ('standard','Standardized','#ad5527','s'),
                                           ('white','Whitened','#0a7966','D')]):
    for i,group in enumerate(ORDER):
        if (group,key) not in c:
            continue
        _,_,m,l,h = result(group,key)
        y = (3-i)*1.05+(1-j)*.21
        ax.errorbar(m,y,xerr=[[m-l],[h-m]],marker=marker,color=color,
                    ms=4,elinewidth=1.1,capsize=2,label=title if i==0 else None)
for i in range(3):
    ax.axhline(1.05*(i+.5),lw=.6,c='#dfe5eb')
ax.set_ylim(-.48,3.65)
ax.set_yticks(np.arange(4)*1.05,[TITLE[k] for k in reversed(ORDER)])
ax.tick_params(labelsize=8,length=0,pad=5)
ax.spines[['right','top','left']].set_visible(False)
ax.grid(axis='x',alpha=.18)
ax.set_xlabel('Error reduction with an unrolled encoder (percentage points)',size=8.5)
ax.legend(loc='lower center',bbox_to_anchor=(.45,1.01),ncols=3,frameon=False,fontsize=8)
fig.savefig('figures/refit14.pdf',metadata={'CreationDate':None})
