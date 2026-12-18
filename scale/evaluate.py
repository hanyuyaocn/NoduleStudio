"""Evaluate only after locking the model and threshold against validation."""
from core import *
import argparse
p=argparse.ArgumentParser()
p.add_argument('--manifest',default='local.csv')
p.add_argument('--out',default='run')
p.add_argument('--baseline')
p.add_argument('--smoke',action='store_true')
a=p.parse_args()
d=Path('smoke' if a.smoke else a.out)
best=json.loads((d/'best.json').read_text())
assert best['manifest']==sha(a.manifest) and best['sha256']==sha(d/'best.pt')
keys=split(a.manifest,'val' if a.smoke else 'test')
if a.smoke: keys=keys[:1]
def evaluate(tag,weights,cut):
    data=assess(load_model(weights),keys)
    result,rows=metrics(data,cut)
    write(d/(tag+'-regions.json'),data)
    write(d/(tag+'-summary.json'),dict(**result,sha256=sha(weights)))
    with (d/(tag+'-scans.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(tag,result,flush=True)
if a.baseline: evaluate('original',a.baseline,.975)
evaluate('expanded',d/'best.pt',best['cut'])
