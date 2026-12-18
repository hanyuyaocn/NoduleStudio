"""Make local reference-centred isotropic crops from public CT only."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path('..').resolve()))
from volume import sitk,np,ndi
from concurrent.futures import ThreadPoolExecutor
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
out=Path('ca64');out.mkdir(exist_ok=True)
rows=list(csv.DictReader(open('local.csv')))
assert len({r['case_id'].split('_')[0] for r in rows})==len(rows)==80
def one(r):
    key=r['case_id']
    d=Path('cache')/key
    if not (d/'image.nii.gz').exists() and r['source']=='original':
        d=Path('../cohort')/key.split('_')[0]
    labels=sitk.ReadImage(str(d/'mask_annotation_count.nii.gz'))
    mask=sitk.GetArrayViewFromImage(labels)>=3
    if not mask.any():return []
    im=sitk.ReadImage(str(d/'image.nii.gz'))
    assert im.IsSameImageGeometryAs(labels)
    a=sitk.GetArrayViewFromImage(im)
    ids,n=ndi.label(mask,np.ones((3,3,3),np.uint8))
    sp=np.array(im.GetSpacing()[::-1])
    result=[]
    for j,sl in enumerate(ndi.find_objects(ids),1):
        center=np.array(ndi.center_of_mass(ids[sl]==j))+[s.start for s in sl]
        lo=np.maximum(0,np.floor(center-32/sp-8).astype(int))
        box=tuple(slice(i,k) for i,k in zip(lo,np.ceil(center+32/sp+8).astype(int)))
        args=dict(matrix=np.diag(1/sp),offset=center-lo-32/sp,output_shape=(64,)*3)
        x=ndi.affine_transform(a[box].clip(-1000,400).astype('f'),order=3,cval=-1000,**args)
        y=ndi.affine_transform((ids[box]==j).astype('uint8'),order=0,**args)
        assert y.any()
        result.append((key+'_'+str(j),((x.clip(-1000,400)+1000)/1400).astype('float16'),y))
    return result
for g in ['val','train','test']:
    with ThreadPoolExecutor(2) as pool:
        records=[item for cases in pool.map(one,[r for r in rows if r['group']==g]) for item in cases]
    names,x,y=zip(*records)
    np.savez(out/(g+'.npz'),names=names,x=x,y=y)
    print(g,len(names),flush=True)
