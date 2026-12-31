import csv
from decimal import Decimal, ROUND_HALF_UP
def fmt(v,n=3):
    return str(Decimal(str(round(float(v),8))).quantize(Decimal(10)**-n,rounding=ROUND_HALF_UP))
rows=list(csv.DictReader(open('paired.csv')))
def diff(r):
    return '$'+fmt(r['difference_pp'])+r'$ & $['+fmt(r['low'])+', '+fmt(r['high'])+']$'
with open('pairedtable.tex','w') as f:
    print(r'''\begin{tabular}{lrr}\toprule
Contrast & Difference (pp) & 95\% interval\\\midrule''',file=f)
    for i,name in enumerate(['Predicted $-$ one step','Predicted $-$ observed','Terminal supervised $-$ predicted','Predicted $-$ observed, both detached','Predicted $-$ predicted detached']):
        print(name+' & '+diff(rows[i])+r'\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
s={r['condition']:r['mean_pct'] for r in csv.DictReader(open('summary.csv'))}
with open('longtable.tex','w') as f:
    print(r'''\begin{tabular}{llrrrr}\toprule
Readout & Horizon & One step & Unrolled & Difference & 95\% interval\\\midrule''',file=f)
    for i,r in enumerate(rows[5:11]):
        if i==3:print(r'\midrule',file=f)
        print(('Fixed' if i<3 else 'Refitted')+' & '+['9','15','20'][i%3]+' & '+fmt(s[r['second']])+' & '+fmt(s[r['first']])+' & '+diff(r)+r'\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
with open('supervision.tex','w') as f:
    print(r'''\begin{tabular}{lrrrr}\toprule
 & Original & \multicolumn{3}{c}{Independent test}\\
\cmidrule(lr){3-5}Training & 9 & 9 & 15 & 20\\\midrule''',file=f)
    for name,k in [('Terminal label','supervised'),('Dense 9','dense9'),('Dense 10','dense10'),('Unrolled JEPA','roll'),('One-step JEPA, no touch','oneBlind'),('Unrolled JEPA, no touch','rollBlind')]:
        print(name+' & '+' & '.join(fmt(s[k+t]) for t in ['','_fixed9','_fixed15','_fixed20'])+r'\\',file=f)
    print(r'\bottomrule\end{tabular}',file=f)
