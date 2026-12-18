"""Local evaluation and research inference. No requests, downloads or cloud calls."""
import sys,os
def offline(event,args):
    if event in {'socket.connect','socket.getaddrinfo','socket.sendto','socket.sendmsg','urllib.Request'}:
        raise PermissionError('Local processing only')
sys.addaudithook(offline)
from pathlib import Path
import argparse
from types import SimpleNamespace
from core import *
from ca_train import Axis64, evaluate, save
from refine3d import Net, crop
sys.path.append(str(Path('../.packages').resolve()))
import SimpleITK as sitk
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
work=Path('ca64')
def local(p):
    p=Path(p)
    for path in (p.absolute(),p.resolve()):
        if str(path).startswith(('//',chr(92)*2)): raise ValueError('No network shares')
        if os.name=='nt':
            import ctypes
            if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor))==4:raise ValueError('No mapped network drive')
    return p.resolve()
def read(file):
    img=sitk.ReadImage(str(local(file)))
    assert img.GetDimension()==3 and img.GetNumberOfComponentsPerPixel()==1
    a=sitk.GetArrayFromImage(img)
    assert a.ndim==3 and min(a.shape[1:])>=256 and len(a)>=5 and abs(img.GetDirection()[-1])>.9 and np.isfinite(a).all() and a.min()<-400 and a.max()>0
    return img,SimpleNamespace(a=np.clip((a.astype('f')+1150)*255/1500,0,255).round().astype('uint8'),hu=a,n=len(a),spacing=np.array(img.GetSpacing()))
def patch(c,mid):
    sp=c.spacing[::-1]
    lo=np.maximum(0,np.floor(mid-32/sp-8).astype(int))
    hi=np.minimum(c.a.shape,np.ceil(mid+32/sp+8).astype(int))
    box=tuple(slice(i,j) for i,j in zip(lo,hi))
    a=ndi.affine_transform(c.hu[box].clip(-1000,400).astype('f'),np.diag(1/sp),offset=mid-lo-32/sp,output_shape=(64,)*3,order=3,cval=-1000)
    return ((a.clip(-1000,400)+1000)/1400).astype('float16')
def initialize():
    global ax,det,reviewers
    det=load_model('run/best.pt').eval()
    ax=Axis64().to(device,memory_format=torch.channels_last_3d)
    ax.load_state_dict(torch.load(work/'best.pt',map_location=device,weights_only=True));ax.eval()
    reviewers=[]
    for name in ('unet','transformer','hybrid'):
        net=Net(name).to(device,memory_format=torch.channels_last_3d)
        net.load_state_dict(torch.load(Path('study3d')/(name+'.pt'),map_location=device,weights_only=True))
        reviewers.append(net.eval())
@torch.inference_mode()
def automatic(c):
    # Reference-free. First compute all proposals, check them, then segment around the geometric centres.
    p=predict(det,c)
    ids,n=ndi.label(p>=.4,conn)
    notes=[]
    keep=np.zeros(n+1,bool);checked=keep.copy()
    refined=np.zeros(c.a.shape,bool)
    for j,sl in enumerate(ndi.find_objects(ids),1):
        if sl[0].stop-sl[0].start<2: continue
        m=ids[sl]==j
        if m.sum()<24:continue
        v=p[sl][m];score=float(np.partition(v,-min(50,len(v)))[-50:].mean())
        if score<.975:continue
        keep[j]=True
        pts=np.array(np.where(m)).T+[s.start for s in sl]
        peak=pts[v.argmax()]
        u=torch.tensor(crop(c,peak,32)[0],device=device)[None,None].float()/255
        check=float(np.mean([float(r(u)[0,12:21,12:21,12:21].sigmoid().flatten().topk(25).values.mean()) for r in reviewers]))
        checked[j]=check>=.7
        center=pts.mean(0)
        notes.append(dict(center_zyx=center.tolist(),score=score,verification=check))
        x=torch.tensor(patch(c,center),device=device)[None,None].float()
        q=ax(x)[0,0].sigmoid().cpu().numpy()
        sp=c.spacing[::-1]
        lo=np.maximum(0,np.floor(center-32/sp).astype(int))
        hi=np.minimum(c.a.shape,np.ceil(center+32/sp).astype(int))
        dest=tuple(slice(i,k) for i,k in zip(lo,hi))
        b=ndi.affine_transform(q,np.diag(sp),offset=32+(lo-center)*sp,output_shape=tuple(hi-lo),order=1)>=.5
        lab,_=ndi.label(b,conn)
        if b.any():
            locations=np.argwhere(b)
            dist=((locations+lo-center)*sp)**2
            nearest=locations[dist.sum(1).argmin()]
            if dist.sum(1).min()<=25:refined[dest]|=lab==lab[tuple(nearest)]
    return dict(slicenet=keep[ids],verified=checked[ids],axis64=refined),notes
def new_case(file,output):
    output=local(output)
    img,c=read(file)
    masks,notes=automatic(c)
    output.mkdir(parents=True,exist_ok=False)
    for k,m in masks.items():
        o=sitk.GetImageFromArray(m.astype('uint8'))
        o.CopyInformation(img)
        sitk.WriteImage(o,str(output/(k+'.nii.gz')))
    save(output/'review.json',dict(research_only=True,candidates=notes))
@torch.inference_mode()
def audit(group):
    file=work/'fresh.csv' if group=='fresh' else 'local.csv'
    keys=split(file,group)
    records={k:{} for k in ('slicenet','verified','axis64')}
    xs=[];ys=[];names=[];legacy=[]
    for key in keys:
        d=Path('cache')/key
        img,c=read(d/'image.nii.gz')
        predictions,notes=automatic(c)
        labels=sitk.ReadImage(str(d/'mask_annotation_count.nii.gz'))
        assert img.IsSameImageGeometryAs(labels)
        y=sitk.GetArrayFromImage(labels)>=3
        for k,m in predictions.items():
            records[k][key]=proposals(m,y)
        del predictions
        labels,n=ndi.label(y,conn)
        for j,sl in enumerate(ndi.find_objects(labels),1):
            pts=np.array(np.where(labels[sl]==j))+np.array([s.start for s in sl])[:,None]
            mid=pts.mean(1)
            xs.append(patch(c,mid))
            sp=c.spacing[::-1]
            lo=np.maximum(0,np.floor(mid-32/sp-3).astype(int))
            hi=np.minimum(c.a.shape,np.ceil(mid+32/sp+3).astype(int))
            mask=labels[tuple(slice(i,h) for i,h in zip(lo,hi))]==j
            target=ndi.affine_transform(mask.astype('uint8'),np.diag(1/sp),offset=mid-lo-32/sp,output_shape=(64,)*3,order=0)
            assert target.any()
            ys.append(target);names.append(key+'_'+str(j))
            u=crop(c,np.rint(mid).astype(int),32,pts)
            pred=reviewers[1](torch.tensor(u[0],device=device)[None,None].float()/255).sigmoid()[0].cpu().numpy()>=.5
            legacy.append(float(2*(pred*u[1]).sum()/max(1,pred.sum()+u[1].sum())))
        print(group,key,n,len(notes),flush=True)
    report={}
    for k in records:
        m,r=metrics(records[k],.5)
        m.pop('cut')
        report[k]=dict(summary=m,scans=r)
        print(k,m,flush=True)
    ds=(torch.tensor(np.stack(xs),device=device)[:,None].float(),torch.tensor(np.stack(ys),device=device)[:,None].float(),names)
    report['reference_centred']=evaluate(ax,ds,2)
    report['offset_3mm']=[evaluate(ax,ds,2,tuple(i*s for i in vec))['dice'] for vec in np.eye(3,dtype=int).tolist() for s in (-3,3)]
    report['legacy32']=dict(dice=float(np.mean(legacy)),regions=dict(zip(names,legacy)))
    report['weights_sha256']=sha(work/'best.pt')
    print('centred',report['reference_centred']['dice'],'offset',np.mean(report['offset_3mm']),'old',np.mean(legacy))
    save(work/(group+'-audit.json'),report)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--group',choices=['test','fresh'])
    a.add_argument('--ct');a.add_argument('--out')
    args=a.parse_args()
    initialize()
    if args.group:audit(args.group)
    elif args.ct and args.out:new_case(args.ct,args.out)
    else:a.error('Use --ct INPUT.nii.gz --out NEW_FOLDER or --group fresh')
