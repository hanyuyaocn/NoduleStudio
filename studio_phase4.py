"""Local ONNX equivalent of the locked whole-CT Phase 4 pipeline."""
import hashlib,json
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from auto_data import window
from series_io import describe

conn=np.ones((3,)*3,np.uint8)
_cache={}
def sessions(folder):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    cfg=json.loads((folder/'models.json').read_text())
    models={}
    for name in ['centre','axis','review']:
        key=cfg[name]
        if key not in _cache:
            path=folder/(name+'.onnx')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=key:raise ValueError('Phase 4 模型校验失败')
            opt=ort.SessionOptions()
            opt.intra_op_num_threads=4
            opt.inter_op_num_threads=1
            opt.enable_cpu_mem_arena=False
            _cache[key]=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
        models[name]=_cache[key]
    return cfg,models
def infer(net,a):
    y=net.run(None,{'ct':np.ascontiguousarray(a[None,None],dtype='f')})[0]
    if not np.isfinite(y).all():raise ValueError('Phase 4 模型输出无效')
    return y[0]
def locate(net,a,sp,cut,progress):
    n,h,w=a.shape
    blocks=[]
    for z in range(0,n,48):
        x=a[np.clip(np.arange(z-16,z+64),0,n-1)]
        # The detector has a stride of 16 in the image plane.
        x=np.pad(x,((0,0),(0,-h%16),(0,-w%16)),mode='edge')
        y=infer(net,x.astype('f')/255)
        blocks.append(y[:,16:16+min(n-z,48),:(h+3)//4,:(w+3)//4].copy())
        progress(45+int(28*min(n,z+48)/n))
    z=np.concatenate(blocks,axis=1)
    p=expit(z[0])
    loc=np.argwhere((p>=cut)&(p==ndi.maximum_filter(p,size=3)))
    vals=p[tuple(loc.T)]
    found=[]
    for i in np.argsort(-vals)[:128]:
        pt=(loc[i]+np.clip(z[(slice(1,None),*loc[i])],-.5,.5))*[1,4,4]
        pt=np.clip(pt,0,np.array(a.shape)-1)
        if all(np.linalg.norm((pt-q)*sp)>=6 for q in found):found.append(pt)
        if len(found)>=32:break
    return found
def extract(a,pt,sp,axis=False):
    r=32 if axis else 24
    margin=8 if axis else 2/sp
    lo=np.maximum(0,np.floor(pt-r/sp-margin).astype(int))
    hi=np.ceil(pt+r/sp+margin).astype(int)
    b=a[tuple(slice(i,k) for i,k in zip(lo,hi))]
    if axis:b=b.clip(-1000,400).astype('f')
    u=ndi.affine_transform(b,np.diag(1/sp),offset=pt-lo-r/sp,output_shape=(2*r,)*3,
                            order=3 if axis else 1,cval=-1000 if axis else 25)
    return ((u.clip(-1000,400)+1000)/1400).astype('float16') if axis else u
def components(m):
    ids,n=ndi.label(m,conn)
    for j,sl in enumerate(ndi.find_objects(ids),1):
        pts=np.argwhere(ids[sl]==j)
        if len(pts)>=24 and sl[0].stop-sl[0].start>=2:
            yield pts+np.array([s.start for s in sl])
def review(hu,spacing,base,folder,progress):
    cfg,nets=sessions(folder)
    sp=np.array(spacing[::-1])
    a=window(hu)
    union=base>0
    pts=[r.mean(0) for r in components(union)]
    found=locate(nets['centre'],a,sp,cfg['centre_cut'],progress)
    for i,pt in enumerate(found):
        progress(73+int(14*i/len(found)))
        if any(np.linalg.norm((pt-v)*sp)<6 for v in pts):continue
        prob=expit(infer(nets['axis'],extract(hu,pt,sp,True))[0])
        lo=np.maximum(0,np.floor(pt-32/sp).astype(int))
        hi=np.minimum(a.shape,np.ceil(pt+32/sp).astype(int))
        m=ndi.affine_transform(prob,np.diag(sp),offset=32+(lo-pt)*sp,output_shape=tuple(hi-lo),order=1)>=.5
        if not m.any():continue
        ids,_=ndi.label(m,conn)
        pix=np.argwhere(m)
        dist=np.linalg.norm((pix+lo-pt)*sp,axis=1)
        b=ids==ids[tuple(pix[dist.argmin()])]
        if dist.min()<=5 and b.sum()>=24 and b.any((1,2)).sum()>=2:
            union[tuple(slice(i,k) for i,k in zip(lo,hi))]|=b
    out=np.zeros_like(base)
    scores=[]
    regions=list(components(union))
    for i,pix in enumerate(regions):
        u=extract(a,pix.mean(0),sp)
        s=np.mean([float(infer(nets['review'],np.roll(np.flip(u,dims),[1]*len(dims),dims) if dims else u)) for dims in [(),(1,),(2,),(1,2)]])
        if s>=cfg['cut']:
            scores.append(float(s))
            out[tuple(pix.T)]=len(scores)
        progress(87+int(12*(i+1)/len(regions)))
    hits=describe(out)
    for hit,s in zip(hits,scores):hit['score']=s
    return out,hits,cfg
