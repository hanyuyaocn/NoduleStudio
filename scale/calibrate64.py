"""Secondary analysis. Choose threshold and post-processing on validation only."""
from axis_eval import *
@torch.inference_mode()
def proba(x):
    y=[]
    for i in range(0,len(x),2):
        u=torch.tensor(x[i:i+2],device=device).float()[:,None]
        # In-plane reflections about index 32 with circular alignment at index 0.
        terms=[]
        for dims in [(),(3,),(4,),(3,4)]:
            v=u.flip(dims).roll([1]*len(dims),dims) if dims else u
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                p=ax(v).sigmoid()
            terms.append(p.roll([-1]*len(dims),dims).flip(dims) if dims else p)
        y.extend(torch.stack(terms).mean(0)[:,0].cpu().numpy())
    return y
def segment(p,t,post):
    pred=p>=t
    if not post or not pred.any():return pred
    lab,_=ndi.label(pred,conn)
    dist=np.sum((np.argwhere(pred)-32)**2,axis=1)
    idx=tuple(np.argwhere(pred)[dist.argmin()])
    return lab==lab[idx]
def measures(ps,y,names,t,post):
    ds={};a=b=c=0
    for k,p,r in zip(names,ps,y):
        z=segment(p,t,post)
        tp=int((z*r).sum());nz=int(z.sum());nr=int(r.sum())
        ds[str(k)]=2*tp/(nz+nr)
        a+=tp;b+=nz;c+=nr
    return dict(dice=float(np.mean(list(ds.values()))),precision=a/max(1,b),recall=a/c,regions=ds)
def sets(group):
    if group!='fresh':
        a=np.load(work/(group+'.npz'))
        return a['x'],a['y'],a['names']
    x=[];y=[];names=[]
    for key in split(work/'fresh.csv','fresh'):
        d=Path('cache')/key
        img,c=read(d/'image.nii.gz')
        mask=sitk.GetArrayFromImage(sitk.ReadImage(str(d/'mask_annotation_count.nii.gz')))>=3
        lab,n=ndi.label(mask,conn)
        for j,sl in enumerate(ndi.find_objects(lab),1):
            mid=np.asarray(ndi.center_of_mass(lab[sl]==j))+[s.start for s in sl]
            x.append(patch(c,mid));sp=c.spacing[::-1]
            lo=np.maximum(0,np.floor(mid-32/sp-3).astype(int))
            hi=np.minimum(c.a.shape,np.ceil(mid+32/sp+3).astype(int))
            a=lab[tuple(slice(i,h) for i,h in zip(lo,hi))]==j
            y.append(ndi.affine_transform(a.astype('uint8'),np.diag(1/sp),offset=mid-lo-32/sp,output_shape=(64,)*3,order=0))
            names.append(key+'_'+str(j))
    return np.stack(x),np.stack(y),names
if __name__=='__main__':
    ax=Axis64().to(device,memory_format=torch.channels_last_3d)
    ax.load_state_dict(torch.load(work/'best.pt',map_location=device,weights_only=True))
    ax.eval()
    x,y,names=sets('val')
    ps=proba(x)
    options=[]
    for t in (.3,.4,.5,.6,.7,.8,.9):
        for post in (False,True):
            m=measures(ps,y,names,t,post)
            options.append(dict(threshold=t,connected=post,dice=m['dice']))
    selected=max(options,key=lambda r:r['dice'])
    save(work/'calibration.json',dict(options=options,selected=selected))
    print('val',selected,flush=True)
    for group in ('test','fresh'):
        x,y,names=sets(group)
        result=measures(proba(x),y,names,selected['threshold'],selected['connected'])
        save(work/(group+'-tta.json'),result)
        print(group,result['dice'],flush=True)
