"""Freeze operating points on validation patients, then evaluate all slices of test scans."""
from auto_net import *
from candidates import regions
import hashlib,csv,json,sys
if '--refine' in sys.argv:
    WEIGHTS=ROOT/'refined'/'best.pt'
torch.set_num_threads(4)
folder=WEIGHTS.parent
meta=json.loads((folder/'training.json').read_text())
assert meta["sha256"]==hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
assert meta["split_sha256"]==hashlib.sha256(Path('split.csv').read_bytes()).hexdigest()
model=load('cuda' if torch.cuda.is_available() else 'cpu',WEIGHTS)
rows=list(csv.DictReader(open("split.csv")))
assert len(set(r["patient_id"] for r in rows))==len(rows)==32


def collect(row,single):
    pid=row["patient_id"]
    path=Path('.runtime/auto')/pid
    ct=np.load(path/'ct.npy',mmap_mode='r')
    # No labels are provided to the network or to the proposal generator.
    p=probability(model,ct,single)
    truth=np.zeros_like(ct,subok=False)
    truth[tuple(np.load(path/'ref.npy'))]=1
    records=[]
    for i in range(len(p) if single else 1):
        sl=slice(i,i+1) if single else slice(None)
        gt=truth[sl]
        cand=regions(p[sl])
        for c in cand:
            c["overlap"]=int(gt[tuple(c.pop('pts').T)].sum())
        records.append(dict(patient=pid,slice=i+1 if single else "volume",fg=int(gt.sum()),candidates=cand[:5]))
    return records


def metrics(records,threshold):
    rows=[]
    for r in records:
        hits=[c for c in r['candidates'] if c['score']>=threshold]
        fg=r['fg']
        overlap=sum(c['overlap'] for c in hits)
        total=sum(c['size'] for c in hits)
        # Only count a localization if a single predicted component has IoU >= 0.10 with reference.
        matches=[c['overlap']/(c['size']+fg-c['overlap'])>=.1 for c in hits]
        rows.append(dict(patient=r['patient'],slice=r['slice'],positive=int(fg>0),found=int(any(matches)),
                         top1=int(bool(matches) and matches[0]),candidates=len(hits),unmatched=len(hits)-int(any(matches)),
                         dice=2*overlap/(fg+total) if fg else None))
    pos=sum(x['positive'] for x in rows)
    neg=len(rows)-pos
    result=dict(total=len(rows),positive=pos,found=sum(x['found'] for x in rows),top1=sum(x['top1'] for x in rows),
                unmatched=sum(x['unmatched'] for x in rows),negative=neg,flagged_negative=sum(int(not x['positive'] and x['candidates']>0) for x in rows),
                positive_dice=float(np.mean([x['dice'] for x in rows if x['positive']])))
    return result,rows


audit='--audit' in sys.argv
if audit:
    assert '--refine' in sys.argv and meta['sha256']=='c221015e7be3993bbd7bd934da8682ad82d9c416c9b7bfd118f028e407e9144a'
    used={r['patient_id'] for r in rows}
    folder=ROOT/'audit'
    rows=list(csv.DictReader(open(folder/'manifest.csv')))
    ids={r['patient_id'] for r in rows}
    assert len(ids)==len(rows)==10 and not ids.intersection(used)
    for row in rows:
        row['group']='audit'
summary={}
for single in (False,True):
    name='picture' if single else 'volume'
    for group in (['audit'] if audit else ['val','test']):
        records=[]
        for row in rows:
            if row["group"]==group:
                records.extend(collect(row,single))
                print(name,group,row['patient_id'],flush=True)
        if audit:
            threshold=.99 if single else .975
            summary[name]={'threshold':threshold}
        elif group=='val':
            choices=[]
            for t in [.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.975,.99,.995,.999]:
                m,_=metrics(records,t)
                # F2 rewards recall but also penalizes false positives.
                f2=5*m['found']/(4*m['positive']+m['found']+m['unmatched'])
                choices.append((f2,m['positive_dice'],t))
            threshold=max(choices)[2]
            summary[name]={'threshold':threshold}
        result,counts=metrics(records,threshold)
        print(name,group,threshold,result,flush=True)
        summary[name][group]=result
        (folder/f"{name}_{group}.json").write_text(json.dumps(records))
        with (folder/f"{name}_{group}.csv").open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=counts[0])
            w.writeheader()
            w.writerows(counts)
        (folder/'results.json').write_text(json.dumps(summary,indent=2))

