"""Lock on validation before comparing previously examined cohorts. No network."""
import phase3 as p3
from review4 import *
import calibrate64 as cal

def score_components(c,mask,net):
    ids,_=ndi.label(mask,conn)
    tiles=[];indices=[];centers=[]
    for j,sl in enumerate(ndi.find_objects(ids),1):
        loc=np.argwhere(ids[sl]==j)
        if len(loc)<24 or sl[0].stop-sl[0].start<2:continue
        pt=loc.mean(0)+[s.start for s in sl]
        tiles.append(patch(c,pt));indices.append(j);centers.append(pt.tolist())
    scores=apply(net,tensors(tiles),True)[1].tolist() if tiles else []
    return ids,indices,scores,centers
def records(group,net):
    keys=split('ca64/fresh.csv' if group=='fresh' else 'local.csv',group)
    base={};union={}
    for k in keys:
        path=Path('cache')/k/'image.nii.gz'
        if not path.exists():path=Path('../cohort')/k.split('_')[0]/'image.nii.gz'
        _,c=p3.read(path)
        masks,_,_=p3.scan(c)
        ids,idx,scores,centers=score_components(c,masks['combined'],net)
        del ids
        ref=Case(k).truth()
        base[k]=proposals(masks['original'],ref)
        r=proposals(masks['combined'],ref)
        assert len(scores)==len(r['regions'])
        for item,s,pt in zip(r['regions'],scores,centers):
            item.update(score=s,center=pt)
        union[k]=r
        print(group,k,len(scores),flush=True)
        del masks,c,ref
    write(out/(group+'-components.json'),dict(base=base,union=union))
    return base,union

def centered(group,net,threshold=None):
    x,y,names=known(group)
    p,_=apply(net,x,True)
    # Verify equal labels on exactly the same 64^3 grid before comparing.
    a,b,keys=cal.sets(group)
    assert list(names)==list(keys)
    assert np.array_equal(b,y[:,0].cpu().numpy())
    q=torch.tensor(np.stack(cal.proba(a)),device=device)[:,None]
    models={'axis64':q,'review4':p,'average':.5*(p+q)}
    if threshold is None:
        threshold={k:max([.3,.4,.5,.6,.7,.8,.9],key=lambda t:float(dice(v,y,t).mean())) for k,v in models.items()}
    ds={k:dice(v,y,threshold[k]).tolist() for k,v in models.items()}
    sizes=y.sum((1,2,3,4)).int().tolist()
    rows=[dict(region=name,voxels=sizes[i],**{k:v[i] for k,v in ds.items()}) for i,name in enumerate(names)]
    print(group,threshold,{k:np.mean(v) for k,v in ds.items()},flush=True)
    if group!='val':
        prev=list(csv.DictReader(open('ca64/'+group+'-regions.csv')))
        assert all(abs(float(old['flip_average'])-r['axis64'])<.002 for old,r in zip(prev,rows))
    return rows,threshold
def summary(base,union,t):
    return {name:metrics(d,cut)[0] for name,d,cut in [('original',base,.5),('combined',union,0),('reviewed',union,t)]}
def setup():
    p3.setup()
    cal.ax=p3.ax
    net=create()
    net.load_state_dict(torch.load(out/'review.pt',map_location=device,weights_only=True))
    return net.eval()
def evaluate():
    net=setup()
    rows,ths=centered('val',net)
    b,u=records('val',net)
    budget=metrics(b,.5)[0]['unmatched']
    options=[metrics(u,float(t))[0] for t in np.arange(0,1.001,.025)]
    best=max((m for m in options if m['unmatched']<=budget),key=lambda m:(m['hit'],m['dice'],-m['unmatched']))
    t=best['cut']
    write(out/'locked.json',dict(weights=sha(out/'review.pt'),split=sha('local.csv'),cut=t,thresholds=ths,validation=summary(b,u,t),options=options,roi=rows))
    print('locked',t,budget,flush=True)
    full={};roi=[];base={};union={}
    for group in ('test','fresh'):
        r,_=centered(group,net,ths)
        roi+=r
        b,u=records(group,net)
        base.update(b);union.update(u)
        full[group]=summary(b,u,t)
        saved=json.loads(Path('centre_run/'+group+'.json').read_text())
        for mode in ('original','combined'):
            for metric in ('hit','unmatched','dice'):
                assert np.isclose(full[group][mode][metric],saved['summary'][mode]['metrics'][metric])
    full['pooled']=summary(base,union,t)
    scans=[]
    for name,data,cut in [('original',base,.5),('combined',union,0),('reviewed',union,t)]:
        scans.extend(dict(method=name,**r) for r in metrics(data,cut)[1])
    for name,data in [('scans',scans),('regions',roi)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write(out/'full.json',full)
    print(full['pooled'],flush=True)
if __name__=='__main__':evaluate()
