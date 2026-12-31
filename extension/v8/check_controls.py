from pathlib import Path
import csv,json
for row in csv.DictReader(open('reference.csv')):
    for name in ['direct','observed','observedcut','stop']:
        r=json.loads(Path('results',name+'-'+row['seed']+'.json').read_text())
        assert r['n']==4000 and r['errors']==int(row[name])
print('All 80 control counts matched.')
