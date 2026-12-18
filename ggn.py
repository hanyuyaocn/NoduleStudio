"""Point-guided segmentation for review only. No patient data leaves memory."""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from studio_phase4 import sessions,extract,infer

def propose(data,zyx,spacing,folder):
    center=np.asarray(zyx)
    if spacing is None:
        z,y,x=zyx
        y0,x0=max(y-36,0),max(x-36,0)
        a=data[z,y0:y+37,x0:x+37].astype(float)
        yy,xx=np.indices(a.shape)
        d=np.hypot(yy+y0-y,xx+x0-x)
        sm=ndi.gaussian_filter(ndi.median_filter(a,3),1)
        bg=sm[(d>17)&(d<30)]
        low=np.percentile(bg,35)
        diff=np.percentile(sm[d<=2],60)-low
        if diff<9:raise ValueError('中心与周边对比不足，请调整点位或手工勾画。')
        fg=(sm>=low+max(7,diff*.53))&(d<=22)
        ids,_=ndi.label(ndi.binary_opening(fg),np.ones((3,3)))
        k=ids[y-y0,x-x0]
        if not k or (d[ids==k]>20).any() or (ids==k).sum()<8:
            raise ValueError('局部边界不稳定，请改用手工勾画。')
        iy,ix=np.where(ndi.binary_fill_holes(ids==k))
        return np.full_like(iy,z),iy+y0,ix+x0
    sp=np.asarray(spacing[::-1])
    if not np.isfinite(sp).all() or min(sp)<.2 or max(sp)>5:
        raise ValueError('当前层距不适用于三维点选。')
    a=extract(data,center,sp,True)
    net=sessions(folder)[1]['axis']
    probs=[]
    for flip in [(),(1,),(2,),(1,2)]:
        pred=expit(infer(net,np.flip(a,flip))[0])
        probs.append(np.flip(pred,flip))
    lo=np.maximum(0,np.floor(center-24/sp).astype(int))
    hi=np.minimum(data.shape,np.ceil(center+24/sp).astype(int))
    p=ndi.affine_transform(np.mean(probs,axis=0),np.diag(sp),offset=32+(lo-center)*sp,output_shape=tuple(hi-lo),order=1)
    labels,_=ndi.label(p>=.5,np.ones((3,)*3))
    points=np.argwhere(labels>0)
    dist=np.linalg.norm((points+lo-center)*sp,axis=1)
    if not len(points) or dist.min()>2.5:raise ValueError('点击附近没有稳定轮廓，请调整点位或手工勾画。')
    pts=np.argwhere(labels==labels[tuple(points[dist.argmin()])])+lo
    if len(pts)<6 or np.linalg.norm((pts-center)*sp,axis=1).max()>22:
        raise ValueError('候选范围异常，请手工复核。')
    return tuple(pts.T)
