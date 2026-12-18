"""Shared region extraction. Scores are for ranking, not diagnostic probabilities."""
import numpy as np
from scipy import ndimage as ndi


def regions(prob):
    labels,n=ndi.label(prob>=.4,structure=np.ones((3,)*3,bool))
    found=[]
    for k,sl in enumerate(ndi.find_objects(labels),1):
        if len(prob)>1 and sl[0].stop-sl[0].start<2:
            continue
        roi=labels[sl]==k
        size=int(roi.sum())
        if size<(10 if len(prob)==1 else 24):
            continue
        pts=np.stack(np.where(roi),1)+np.array([s.start for s in sl])
        values=prob[tuple(pts.T)]
        top=min(size,25 if len(prob)==1 else 50)
        score=float(np.partition(values,-top)[-top:].mean())
        z,y,x=map(int,pts[np.argmax(values)])
        found.append(dict(score=score,z=z,y=y,x=x,size=size,pts=pts))
    return sorted(found,key=lambda x:-x["score"])


def apply(prob,cutoff):
    hits=[r for r in regions(prob) if r["score"]>=cutoff][:5]
    mask=np.zeros(prob.shape,np.uint8)
    for r in hits:
        mask[tuple(r.pop('pts').T)]=1
    return mask,hits

