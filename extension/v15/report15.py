"""Typeset tables directly from the numerical output of summarize15.py."""
from pathlib import Path
import csv
from statistics import mean

NAMES = {'rgb':'Native RGB','blur':'Averaged RGB','masks':'Mask maps',
         'mask':'Engineered','mix':'Small RGB','open':'Small RGB','maskopen':'Engineered',
         'actions':'Commands only'}
ARMS = ['observed','roll']
NEW = ['rgb','blur','masks']


def read(file):
    with open(file+'15.csv') as f:
        return list(csv.DictReader(f))


def rows(file,items):
    text = ''.join((' & '.join(a)+r'\\' if isinstance(a,list) else a)+'\n' for a in items)
    Path(file+'rows15.tex').write_text(text+r'\bottomrule'+'\n')


def avg(data,col,**kwargs):
    return mean(float(r[col]) for r in data if all(r[k]==v for k,v in kwargs.items()))


def number(x,n=2):
    return f'{float(x):.{n}f}'.replace('-',r'$-$')


def change(r):
    return '$'+f"{float(r['difference']):.2f}\\;[{float(r['low']):.2f},{float(r['high']):.2f}]"+'$'


def probes():
    data = read('probes')
    items = []
    for key,name in [('white','None'),('gap','Gap, 1'),('rand','Random, 1'),
                     ('four','Gap functions, 4'),('fourrand','Random, 4')]:
        line = [name]
        for arm in ARMS:
            for col,n in [('linear_R2',3),('nonlinear_R2',3),('error_pct',2)]:
                line.append(number(avg(data,col,origin=arm,removal=key),n))
        items.append(line)
    rows('gap',items)


def main(inter):
    items = []
    for j,k in enumerate(['refit','original','white']):
        if j:
            items.append(r'\midrule')
        for view in NEW:
            r = inter[view+'-'+k,'error']
            items.append([{'refit':'Fresh','original':'Original','white':'Whitened'}[k],
                          NAMES[view],number(r['first']),number(r['second']),change(r),r['positive']+'/10'])
    rows('errors',items)
    data = read('forecasts')
    items = []
    for policy in ['mix','open']:
        if items:
            items.append(r'\midrule')
        name = 'Mixed' if policy=='mix' else 'Uniform'
        act = avg(data,'balanced_pct',view='act-'+policy,setting='equal')
        items.append([name,'Commands only',number(act),'---','---'])
        for view in [('mask' if policy=='mix' else 'maskopen'),policy]:
            r = inter[view+'-equal','balanced']
            items.append([name,NAMES[view],number(r['first']),number(r['second']),change(r)])
    rows('policy',items)
    items = []
    for view in [*NEW,'mask','maskopen','mix','open']:
        a = inter[view+'-refit','balanced']
        b = inter[view+'-equal','balanced']
        items.append([NAMES[view],('Uniform' if view in ('maskopen','open') else 'Mixed'),
                      *[number(r[col]) for r in (a,b) for col in ('first','second')]])
    rows('balance',items)


def controls(inter):
    data = read('near')
    items = []
    for view,goal,name in [('hold','hold','Hold'),('uniform','random','Uniform choice'),('oracle','peak','Best peak'),
                           ('oracle','end','Best endpoint')]:
        v = [number(avg(data,col,view=view,selection=goal)) for col in ['crossing_pct','endpoint_success_pct']]
        items.append([name,'---',*v,'---','---'])
    for view in ['actions',*NEW,'mask']:
        items.append(r'\midrule')
        for arm in (['fixed'] if view=='actions' else ARMS):
            name = {'observed':'Observed','roll':'Unrolled','fixed':'---'}[arm]
            items.append([NAMES[view],name,*[number(avg(data,col,view=view,origin=arm,selection=sel))
                         for sel in ('coverage','adapted') for col in ['crossing_pct','endpoint_success_pct']]])
    rows('near',items)
    data = read('native')
    items = []
    for view in NEW:
        r = inter['native-'+view+'-roll-minus-observed','peak']
        items.append([NAMES[view],number(r['second']),number(r['first']),change(r),
                      *[str(sum(int(x['successes']) for x in data if x['view']==view and x['origin']==arm))
                        for arm in ARMS]])
    rows('native',items)


if __name__=='__main__':
    contrasts = {(r['group'],r['metric']):r for r in read('intervals')}
    main(contrasts)
    probes()
    controls(contrasts)
