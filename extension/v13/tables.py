import csv
from decimal import Decimal, ROUND_HALF_UP
def fmt(v,n=3):
    return str(Decimal(str(round(float(v),8))).quantize(Decimal(10)**-n,rounding=ROUND_HALF_UP))
rows=list(csv.DictReader(open('paired.csv')))
def diff(r):
    return '$'+fmt(r['difference_pp'])+r'$ & $['+fmt(r['low'])+', '+fmt(r['high'])+']$'
with open('pairedtable.tex','w') as f:
    print(r'\begin{tabular}{lrr}\toprule Comparison & Reduction & 95\% interval\\\midrule',file=f)
    for i,name in [(0,'One step to unrolled'),(1,'Observed to unrolled'),(3,'Observed to unrolled, both detached'),(4,'Detached to full unrolling')]:
        r=rows[i]
        v=[fmt(-float(r[k])) for k in ['difference_pp','high','low']]
        print(name+' & '+v[0]+' & $['+v[1]+', '+v[2]+r']$\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
s={r['condition']:r['mean_pct'] for r in csv.DictReader(open('summary.csv'))}
with open('longtable.tex','w') as f:
    print(r'''\begin{tabular}{llrrrr}\toprule
Readout & Horizon & One step & Unrolled & Difference & 95\% interval\\\midrule''',file=f)
    for i,r in enumerate(rows[5:11]):
        if i==3:print(r'\midrule',file=f)
        print(('Fixed' if i<3 else 'Refitted')+' & '+['9','15','20'][i%3]+' & '+fmt(s[r['second']])+' & '+fmt(s[r['first']])+' & '+diff(r)+r'\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
audit=list(csv.DictReader(open('labels.csv')))
assert len(audit)==20
with open('supervision.tex','w') as f:
    print(r'\begin{tabular}{lrrrr}\toprule Training & Labels & Step 9 & Step 15 & Step 20\\\midrule',file=f)
    for name,k,b in [('One-step JEPA','one','fixed_readout'),('Unrolled JEPA','roll','fixed_readout'),('Unrolled JEPA, no touch','rollBlind','fixed_readout'),('Terminal label','supervised','terminal'),('Dense 9','dense9','dense9'),('Dense 10','dense10','dense10')]:
        n={int(r[b]) for r in audit}
        assert len(n)==1
        if k=='supervised':print(r'\midrule',file=f)
        print(name+' & '+format(n.pop(),',')+' & '+' & '.join(fmt(s[k+t]) for t in ['_fixed9','_fixed15','_fixed20'])+r'\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
