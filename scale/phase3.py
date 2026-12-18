"""Local detector and locked evaluation. Training references never enter scan()."""
from axis_eval import read,local,patch,sitk,Axis64
from centres3d import *
import argparse,sys
from types import SimpleNamespace
def setup():
    global net,threshold,base,ax
    config=json.loads((folder/'locked.json').read_text())
    assert sha(folder/'best.pt')==config['sha256'] and sha('local.csv')==config['split']
    net=create()
    net.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True))
    net.eval()
    threshold=config['cut']
    base=load_model('run/best.pt').eval()
    ax=Axis64().to(device,memory_format=torch.channels_last_3d)
    ax.load_state_dict(torch.load('ca64/best.pt',map_location=device,weights_only=True))
    ax.eval()
def original(c):
    prob=predict(base,c)
    ids,n=ndi.label(prob>=.4,conn)
    keep=np.zeros(n+1,bool)
    pts=[]
    for j,sl in enumerate(ndi.find_objects(ids),1):
        if sl[0].stop-sl[0].start<2:continue
        m=ids[sl]==j
        if m.sum()<24:continue
        v=prob[sl][m]
        if np.partition(v,-min(50,len(v)))[-50:].mean()<.975:continue
        keep[j]=True
        pts.append((np.argwhere(m).mean(0)+[s.start for s in sl]).tolist())
    return keep[ids],pts
@torch.inference_mode()
def scan(c):
    initial,points=original(c)
    direct=np.zeros_like(initial)
    union=initial.copy()
    notes=[]
    sp=c.spacing[::-1]
    for score,p in find(net,c):
        if score<threshold:continue
        center=np.array(p)
        distance=min((np.linalg.norm((center-b)*sp) for b in points),default=1e9)
        x=torch.tensor(patch(c,center),device=device)[None,None].float()
        q=ax(x).sigmoid()[0,0].cpu().numpy()
        lo=np.maximum(0,np.floor(center-32/sp).astype(int))
        hi=np.minimum(c.a.shape,np.ceil(center+32/sp).astype(int))
        sl=tuple(slice(i,k) for i,k in zip(lo,hi))
        m=ndi.affine_transform(q,np.diag(sp),offset=32+(lo-center)*sp,output_shape=tuple(hi-lo),order=1)>=.5
        labels,_=ndi.label(m,conn)
        valid=False
        if m.any():
            loc=np.argwhere(m)
            dist=np.linalg.norm((loc+lo-center)*sp,axis=1)
            b=labels==labels[tuple(loc[dist.argmin()])]
            valid=bool(dist.min()<=5 and b.sum()>=24 and b.any((1,2)).sum()>=2)
            if valid:
                direct[sl]|=b
                if distance>=6:union[sl]|=b
        notes.append(dict(score=score,center_zyx=p,valid_mask=valid,supplement=bool(valid and distance>=6)))
    return dict(original=initial,direct=direct,combined=union),points,notes
def audit(group):
    keys=split('local.csv' if group=='test' else 'ca64/fresh.csv',group)
    records={k:{} for k in ('original','direct','combined')}
    details={}
    for key in keys:
        img,c=read(Path('cache')/key/'image.nii.gz')
        masks,points,candidates=scan(c)
        ref=Case(key)
        truth=ref.truth()
        info=dict(initial_centres=points,candidates=candidates)
        for name,p in masks.items():
            rec=proposals(p,truth)
            records[name][key]=rec
            matched=set()
            if len(rec['sizes']) and rec['regions']:
                ov=np.array([r['overlap'] for r in rec['regions']])
                iou=ov/(np.array(rec['sizes'])[None]+np.array([r['size'] for r in rec['regions']])[:,None]-ov)
                i,j=linear_sum_assignment(-((iou>=.1).astype(float)+iou*.001))
                matched={int(v+1) for u,v in zip(i,j) if iou[u,v]>=.1}
            info[name]=sorted(matched)
        info['recovered']=sorted(set(info['combined'])-set(info['original']))
        info['lost']=sorted(set(info['original'])-set(info['combined']))
        details[key]=info
        print(group,key,info['recovered'],info['lost'],flush=True)
        del masks,truth,c,ref
    summary={}
    for label,rec in records.items():
        m,rows=metrics(rec,.5)
        m.pop('cut')
        summary[label]=dict(metrics=m,rows=rows)
        print(label,m,flush=True)
    write(folder/(group+'.json'),dict(summary=summary,details=details))
    with (folder/(group+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','method','reference','hit','unmatched','dice'])
        for label,rs in summary.items():
            for r in rs['rows']:w.writerow([r['case'],label,r['ref'],r['hit'],r['unmatched'],r['dice']])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ct');p.add_argument('--out');p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    setup()
    if args.audit:
        for group in ('fresh','test'):audit(group)
    elif args.ct and args.out:
        if not args.ct.lower().endswith(('.nii','.nii.gz')):raise ValueError('NIfTI CT required')
        img,c=read(args.ct)
        masks,pts,notes=scan(c)
        masks['extra_review']=masks['combined'] & ~masks['original']
        dest=local(args.out)
        if sys.platform=='win32' and dest.drive.upper()!='D:':raise ValueError('Choose D drive')
        dest.mkdir(parents=True,exist_ok=False)
        for k,m in masks.items():
            v=sitk.GetImageFromArray(m.astype('uint8'))
            v.CopyInformation(img)
            sitk.WriteImage(v,str(dest/(k+'.nii.gz')))
        write(dest/'centres.json',dict(research_only=True,initial_centres=pts,candidates=notes))
        print(dest)
    else:p.error('Use --ct PATH --out NEW_FOLDER or --audit')
