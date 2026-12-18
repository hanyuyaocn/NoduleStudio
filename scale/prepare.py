"""Download only named, public LIDC-IDRI cases. Run in the scale directory."""
import argparse, csv, re, shutil, urllib.request, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import SimpleITK as itk
itk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
url='https://huggingface.co/datasets/MedOtter/LIDC-IDRI/resolve/main/'
def fetch(name,dest):
    if dest.exists(): return
    tmp=dest.with_suffix('.partial')
    for _ in range(8):
        start=tmp.stat().st_size if tmp.exists() else 0
        req=urllib.request.Request(url+name,headers={'Range':f'bytes={start}-'} if start else {})
        try:
            with urllib.request.urlopen(req,timeout=90) as src:
                if src.status==206:
                    meta=src.headers['Content-Range']
                    assert meta.startswith('bytes '+str(start)+'-')
                    total=int(meta.split('/')[-1])
                else:
                    start=0
                    total=int(src.headers.get('Content-Length',0))
                with tmp.open('ab' if start else 'wb') as f:
                    shutil.copyfileobj(src,f,256*1024)
                    if total and f.tell()!=total: continue
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            if e.code==416: tmp.unlink(missing_ok=True)
            else: raise
    raise IOError('Incomplete download')
def prepare(row):
    key=row['case_id']
    assert re.fullmatch('LIDC-IDRI-[0-9]{4}_[0-9]+',key)
    d=Path('cache')/key
    if args.skip_started:
        try: d.mkdir(parents=True)
        except FileExistsError: return (d/'ok').exists()
    else: d.mkdir(parents=True,exist_ok=True)
    if (d/'ok').exists(): return True
    for attempt in range(4):
        try:
            if shutil.disk_usage('.').free<4*1024**3: raise OSError('insufficient storage')
            arrays=[]
            for folder,kind in [('masks_annotation_count','mask_annotation_count'),('images','image')]:
                f=Path('../cohort')/key.split('_')[0]/(kind+'.nii.gz')
                if not (args.reuse and f.is_file() and row['source']=='original'):
                    f=d/(kind+'.nii.gz')
                    fetch(folder+'/'+key+'.nii.gz',f)
                try: img=itk.ReadImage(str(f))
                except RuntimeError:
                    if f.parent==d: f.unlink(missing_ok=True)
                    raise
                arrays.append(img)
            mask,ct=arrays
            assert ct.IsSameImageGeometryAs(mask) and ct.GetSize()==(512,512,int(row['slices']))
            a=itk.GetArrayViewFromImage(ct)
            v=itk.GetArrayViewFromImage(mask)
            assert a.min()<-400 and a.max()>0 and v.min()>=0
            np.save(d/'ct.npy',np.clip((a.astype('f')+1150)*255/1500,0,255).round().astype('uint8'))
            np.savez_compressed(d/'labels.npz',pos=np.array(np.where(v>=3),dtype='int32'),unc=np.array(np.where((v>0)&(v<3)),dtype='int32'),spacing=ct.GetSpacing())
            (d/'ok').write_text(str(int((v>=3).sum())))
            print('ready',key,row['group'],int((v>=3).sum()),flush=True)
            return True
        except Exception as e:
            print('retry',key,type(e).__name__,str(e)[:110],flush=True)
            time.sleep(2+attempt*3)
    return False
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='local.csv')
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--skip-started',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    rows=list(csv.DictReader(open(args.manifest)))
    if args.skip_started: rows.reverse()
    with ThreadPoolExecutor(args.workers) as pool:
        results=list(pool.map(prepare,rows))
    print('complete',sum(results),len(rows))
    if not all(results): raise SystemExit(1)
