from pathlib import Path
import csv
data=list(csv.DictReader(open('effects.csv')))
def pv(x):
    x=float(x)
    return '$<0.001$' if x<.001 else f'{x:.3f}'
with open('paper/estimates.tex','w') as f:
    print(r'''\begin{table}[htbp]\centering\small
\caption{Paired changes. Intervals are unadjusted percentile intervals for mean changes from 100,000 paired seed resamples. Exact two-sided sign tests omit ties and use Holm correction across eight contrasts within each column of adjusted $p$ values. The subset analysis is nested, not independent.}
\label{tab:extension}
\begin{tabular}{lrrrrr}
\toprule
&\multicolumn{3}{c}{All 20 seeds}&\multicolumn{2}{c}{15 added seeds}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Contrast & Mean & 95\% interval & Adj. $p$ & Mean & Adj. $p$\\
\midrule''',file=f)
    for a,b in zip(data[:8],data[8:],strict=True):
        assert a['contrast']==b['contrast']
        name=a['contrast'].replace('Dstsp',r'$D_{\mathrm{stsp}}$').replace('DH',r'$D_H$')
        print(name+f" & {float(a['mean']):.4f} & [{float(a['lo']):.4f}, {float(a['hi']):.4f}] & {pv(a['holm'])} & {float(b['mean']):.4f} & {pv(b['holm'])}"+r'\\',file=f)
    print(r'''\bottomrule\end{tabular}
\end{table}
World~B rollout subtracts isotropic error from actual prediction error. In World~C feedback compares predicted with observed inputs at a fixed gradient cut. Gradient compares full backpropagation with the cut under predicted inputs. The sign tests concern direction, while the intervals describe magnitude.''',file=f)
