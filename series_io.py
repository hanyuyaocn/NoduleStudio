"""Patient-local image sequences, instance masks and review records."""
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
import re, csv, json, os
from PIL import Image
from volume import np, sitk, as_image, write_nifti
from automatic_scan import read_picture
from candidates import regions

IMAGE_EXT={'.png','.jpg','.jpeg'}
DROP_HINT='拖入的文件已不可用。请先将压缩包完整解压到本机，再用“打开文件夹”选择含原图的目录。'
COLORS=np.array([[30,232,192],[255,184,77],[160,150,255],[255,119,150],
                 [93,192,255],[212,229,80],[244,148,244],[249,114,73]],np.uint8)


def local_path(p):
    p=Path(p).absolute()
    def check(q):
        if q.drive.startswith('\\\\') or str(q).startswith('//'):
            raise ValueError('请将文件放在本机磁盘，不能使用网络共享路径。')
        if os.name=='nt':
            import ctypes
            if ctypes.windll.kernel32.GetDriveTypeW(str(q.anchor))==4:
                raise ValueError('请使用本地磁盘，不支持映射网络驱动器。')
    check(p)
    check(p.resolve())
    return p


def prepare_paths(paths):
    paths=[local_path(p) for p in paths]
    if not paths:
        raise ValueError('未找到图片。')
    if any(not p.exists() for p in paths):
        raise ValueError(DROP_HINT)
    if any(p.is_file() and p.suffix.lower() in ('.zip','.7z','.rar') for p in paths):
        raise ValueError('请先解压到本机，再打开存放 PNG/JPG 原图的文件夹，不要选参考掩膜目录。')
    if len(paths)==1 and paths[0].is_dir():
        files=[local_path(p) for p in paths[0].iterdir() if not p.is_dir()]
        pictures=[p for p in files if p.suffix.lower() in IMAGE_EXT]
        if pictures:
            if any(p.suffix.lower() in ('.dcm','.nii','.gz') for p in files):
                raise ValueError('目录混有 CT 文件和普通图片，请直接选择需要导入的图片或独立序列。')
            paths=pictures
        elif not files or (all(p.suffix.lower() in ('.txt','.md','.ini','.db') for p in files)
                           and any(p.is_dir() for p in paths[0].iterdir())):
            raise ValueError('当前目录没有影像。请打开下一级包含原图的文件夹，例如 01-CT-PNG。')
    if len(paths)==1:
        return paths
    if len({p.resolve().parent for p in paths})!=1:
        raise ValueError('一次只导入同一文件夹中的一位患者。')
    if all(p.suffix.lower()=='.dcm' for p in paths):
        return [paths[0].parent]
    if not all(p.suffix.lower() in IMAGE_EXT and p.is_file() for p in paths):
        raise ValueError('多选仅支持同一患者的 PNG/JPG 图片，或同一 DICOM 序列。')
    if len(set(p.resolve() for p in paths))!=len(paths):
        raise ValueError('存在重复选择的文件。')
    ids={s.upper() for p in paths for s in re.findall(r'LIDC-IDRI-\d+',p.stem,re.I)}
    if len(ids)>1:
        raise ValueError('检测到多个 LIDC 患者编号，请按患者分别导入。')
    def key(p):
        return tuple(int(k) if k.isdigit() else k for k in re.split(r'(\d+)',p.name.casefold()))
    return sorted(paths,key=key)


def order_warning(paths):
    names=[p.stem for p in paths]
    parts=[re.match(r'^(.*?)(\d+)(\D*)$',s) for s in names]
    if not all(parts) or len({(m[1],m[3]) for m in parts})!=1:
        return '无法从文件名核实连续性，请逐项核对顺序。'
    nums=[int(m[2]) for m in parts]
    if any(b-a!=1 for a,b in zip(nums,nums[1:])):
        return '发现跳号或重复层号。如有缺层，请选择逐张模式。'
    return '文件名编号连续，仍需核对患者、方向与层序。'


def snapshot_drop(paths,limit=128*1024*1024):
    """Archive managers can remove their temporary files as soon as dropEvent returns.

    Keep small picture drops in RAM through decoding. Larger studies still use
    the ordinary disk reader, without an unbounded allocation or disk cache.
    """
    if not paths or paths[0].suffix.lower() not in IMAGE_EXT or paths[0].is_dir():
        return None
    sizes=[p.stat().st_size for p in paths]
    if sum(sizes)>limit:
        return None
    cache={}
    for p,size in zip(paths,sizes):
        with p.open('rb') as f:
            data=f.read(size+1)
        if len(data)!=size:
            raise ValueError(DROP_HINT)
        cache[p]=data
    return cache


def read_stack(paths,cache=None):
    for i,path in enumerate(paths):
        try:
            source=BytesIO(cache[path]) if cache is not None else path
            img=sitk.GetArrayFromImage(read_picture(source))[0]
        except FileNotFoundError as exc:
            raise ValueError(DROP_HINT) from exc
        except (OSError,ValueError) as exc:
            why=str(exc) if isinstance(exc,ValueError) else '图片损坏或无法读取，请检查文件。'
            raise ValueError(f'第 {i+1} 张（{path.name}）  {why}') from exc
        if i==0:
            stack=np.empty((len(paths),*img.shape),dtype=img.dtype)
        elif img.shape!=stack.shape[1:]:
            raise ValueError(f'第 {i+1} 张（{path.name}）尺寸不同。请使用尺寸一致、未经裁剪的完整切片。')
        stack[i]=img
    return sitk.GetImageFromArray(stack)


def instance_map(prob,cutoff,independent=False):
    labels=np.zeros(prob.shape,np.uint16)
    hits=[]
    for offset in range(len(prob) if independent else 1):
        sub=prob[offset:offset+1] if independent else prob
        for hit in regions(sub):
            if hit['score']<cutoff:
                continue
            pts=hit.pop('pts')
            pts[:,0]+=offset
            ident=len(hits)+1
            if ident>65535:
                raise ValueError('候选过多，请核对输入。')
            labels[tuple(pts.T)]=ident
            hit.update(id=ident,z=hit['z']+offset,first=int(pts[:,0].min()+1),last=int(pts[:,0].max()+1))
            hits.append(hit)
    return labels,hits


def describe(labels):
    # Keep the IDs assigned during review, even for adjacent manually drawn objects.
    objects={}
    for z,sl in enumerate(labels):
        y,x=np.nonzero(sl)
        ids=sl[y,x]
        for k in np.unique(ids):
            sel=ids==k
            area=int(sel.sum())
            obj=objects.setdefault(int(k),dict(id=int(k),first=z+1,size=0,peak=0,layers=[]))
            obj['size']+=area
            obj['last']=z+1
            obj['layers'].append(z+1)
            if area>obj['peak']:
                xx,yy=x[sel],y[sel]
                i=np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2)
                obj.update(peak=area,x=int(xx[i]),y=int(yy[i]),z=z)
    return sorted(objects.values(),key=lambda r:r['id'])


def overlay(gray,labels):
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    sel=labels!=0
    rgb[sel]=rgb[sel]*.36+COLORS[(labels[sel]-1)%len(COLORS)]*.64
    return rgb


def export_review(folder,ct,labels,initial,info,picture,include_images=False):
    folder=local_path(folder)
    current=(labels>0).astype('uint8')
    pred=(initial>0).astype('uint8')
    objects=describe(labels)
    dest=folder/datetime.now(timezone.utc).strftime('review_%Y%m%dT%H%M%S_%fZ')
    dest.mkdir()
    meta=dict(status='research_draft',ai=info,physical_spacing=None,foreground_pixels=int(current.sum()),
              includes_images=include_images)
    if not picture:
        if include_images:
            # Copy pixels and geometry only, omitting the source metadata dictionary.
            write_nifti(as_image(sitk.GetArrayViewFromImage(ct),ct),dest/'image.nii.gz')
        for name,data in [('mask',current),('prediction',pred),('instances',labels),('prediction_ids',initial)]:
            write_nifti(as_image(data,ct),dest/(name+'.nii.gz'))
        meta.update(physical_spacing=ct.GetSpacing(),size_xyz=ct.GetSize())
        for obj in objects:
            obj['volume_mm3']=float(obj['size']*np.prod(ct.GetSpacing()))
    else:
        gray=sitk.GetArrayViewFromImage(ct)
        for i,sl in enumerate(labels):
            arrays={'mask':current[i]*255,'prediction':pred[i]*255,'instances':sl,'prediction_ids':initial[i]}
            if include_images:
                arrays.update(input=gray[i],overlay=overlay(gray[i],sl))
            for kind,arr in arrays.items():
                if len(labels)>1 and i==0:
                    (dest/kind).mkdir()
                file=dest/kind/f'{i+1:04}.png' if len(labels)>1 else dest/(kind+'.png')
                Image.fromarray(arr).save(file,compress_level=1)
        with (dest/'slice_order.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['slice_1based','current_ids'])
            for i,sl in enumerate(labels):
                w.writerow([i+1,' '.join(str(j) for j in np.unique(sl) if j)])
    meta.update(instances=objects,count=len(objects),coordinates='x,y,z zero-based; first,last,layers one-based')
    (dest/'annotation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    parts=dest/'by_id'
    parts.mkdir()
    with (dest/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','first_slice','last_slice','peak_slice','x','y','pixels_or_voxels','volume_mm3','source'])
        for obj in objects:
            k=obj['id']
            name=f'N{k:03}'
            w.writerow([name,obj['first'],obj['last'],obj['z']+1,obj['x'],obj['y'],obj['size'],obj.get('volume_mm3',''),
                        'model_origin' if k<=len(info['candidates']) else 'manual'])
            if picture:
                (parts/name).mkdir()
                for z in obj['layers']:
                    Image.fromarray((labels[z-1]==k).astype('uint8')*255).save(parts/name/f'{z:04}.png')
            else:
                write_nifti(as_image((labels==k).astype('uint8'),ct),parts/(name+'.nii.gz'))
    return dest

