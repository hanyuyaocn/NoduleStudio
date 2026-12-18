"""Local, unprompted inference for full axial CT volumes or windowed axial images."""
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image,ImageOps
import hashlib,json,os,subprocess,sys,tempfile
from auto_data import window
from volume import sitk,np
from candidates import apply

ROOT=Path(__file__).resolve().parent


def read_picture(path):
    with Image.open(path) as im:
        if im.format not in ('PNG','JPEG') or im.mode not in ('L','RGB','RGBA'):
            raise ValueError("请选择 8 位 PNG 或 JPG 胸部 CT 横断面")
        if min(im.size)<256 or max(im.size)>1024:
            raise ValueError("需要完整横断面，边长 256–1024 像素，推荐 512×512")
        rgb=np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        if np.mean(np.ptp(rgb,axis=2)>15)>.0005:
            raise ValueError("请使用未经彩色标注的灰度 CT 图像")
        gray=np.asarray(Image.fromarray(rgb).convert('L'))
        return sitk.GetImageFromArray(gray[None,:,:])


def scan(ct,picture=False):
    raw=sitk.GetArrayViewFromImage(ct)
    if min(raw.shape[1:])<256 or max(raw.shape[1:])>1024:
        raise ValueError("请输入完整胸部 CT 横断面，不能使用结节局部裁剪图。")
    if not picture:
        if len(raw)<5 or abs(ct.GetDirection()[-1])<.9 or raw.min()>-400 or raw.max()<-100:
            raise ValueError("需要具有 HU 值的多层横断面 CT，请检查文件与方向。")
    elif raw.shape[0]!=1 or raw.dtype!=np.uint8:
        raise ValueError("请选择单张 8 位灰度图")
    mode='picture' if picture else 'volume'
    folder=ROOT/'refined'
    sha=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
    if sha!=json.loads((folder/'training.json').read_text())['sha256']:
        raise ValueError('自动模型权重校验失败')
    cutoff=json.loads((folder/'results.json').read_text())[mode]['threshold']
    python=Path(os.environ.get('NODULE_PYTHON',sys.executable))
    if not python.exists():
        python=Path(sys.executable)
    runtime=ROOT/'.runtime'
    runtime.mkdir(exist_ok=True)
    env=os.environ.copy()
    env['PATH']=os.pathsep.join([str(python.parent),str(python.parent/'Library'/'bin'),env['PATH']])
    env.update(TMP=str(runtime),TEMP=str(runtime),TMPDIR=str(runtime),TORCH_HOME=str(runtime/'torch'),
               CUDA_CACHE_PATH=str(runtime/'cuda'),PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        data=Path(tmp)/'input.npy'
        result=Path(tmp)/'prob.npy'
        arr=np.lib.format.open_memmap(data,mode='w+',dtype='uint8',shape=raw.shape)
        for i in range(len(raw)):
            arr[i]=raw[i] if picture else window(raw[i])
        del arr
        proc=subprocess.run([str(python),'-B',str(ROOT/'auto_net.py'),str(data),str(result)],
               env=env,capture_output=True,timeout=600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode(errors='replace')[-800:])
        prob=np.load(result,allow_pickle=False)
    if prob.shape!=raw.shape or not np.isfinite(prob).all():
        raise ValueError('模型输出无效')
    mask,hits=apply(prob,cutoff)
    return mask,dict(model='SliceNet',mode=mode,weights_sha256=sha,cutoff=cutoff,
                     status='candidates_for_review_only',candidates=hits)


def save_picture(folder,ct,mask,author,lesion,initial,info):
    dest=Path(folder)/datetime.now(timezone.utc).strftime("slice_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir()
    gray=sitk.GetArrayViewFromImage(ct)[0]
    Image.fromarray(gray).save(dest/'input.png')
    Image.fromarray(mask[0]*255).save(dest/'mask.png')
    if initial is not None:
        Image.fromarray(initial[0]*255).save(dest/'prediction.png')
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    fg=mask[0]>0
    rgb[fg]=rgb[fg]*.4+np.array([8,232,188])*.6
    Image.fromarray(rgb).save(dest/'overlay.png')
    meta=dict(annotator=author,label=lesion,foreground_pixels=int(mask.sum()),ai=info,
              status='research_draft',physical_spacing=None)
    (dest/'annotation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
    return dest

