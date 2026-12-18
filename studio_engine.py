"""Offline CPU inference for the portable Windows distribution."""
import sys,json,hashlib
from pathlib import Path
from volume import sitk,np,read_ct
from automatic_scan import read_picture,save_picture
from auto_data import window
from series_io import instance_map, read_stack

HOME=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent/'NoduleStudio'
DATA=HOME/'Data'
SAMPLES=HOME/'TestImages'/'Inputs'
_sessions={}


def open_input(path):
    path=Path(path)
    picture=not path.is_dir() and path.suffix.lower() in ('.jpg','.jpeg','.png')
    if picture:
        return read_picture(path),True
    if not path.is_dir() and path.suffix.lower()=='.dcm':
        path=path.parent
    if not path.is_dir() and not path.name.lower().endswith(('.nii','.nii.gz')):
        raise ValueError('请选择 PNG、JPG、NIfTI 或单个 DICOM 序列文件夹。')
    ct=read_ct(path)
    a=sitk.GetArrayViewFromImage(ct)
    if not 256<=min(a.shape[1:]) or max(a.shape[1:])>1024 or len(a)<5 or abs(ct.GetDirection()[-1])<.9:
        raise ValueError('请使用完整的胸部横断面序列，每层边长 256–1024 像素，至少 5 层。')
    if not np.isfinite(a).all() or a.min()>-400 or a.max()<-100:
        raise ValueError('请提供具有 HU 值的 CT。请勿输入二值标注或归一化体积。')
    return ct,False


def run(ct,picture,progress=lambda a:None,*,individual=False,instances=False,study=False,review=False,phase4=False):
    if phase4 and (picture or not study or individual):
        raise ValueError('Phase 4 仅接受具有 HU 值的完整 CT。图片请选用 SliceNet。')
    expanded=study and not individual and ct.GetSize()[2]>1
    folder=DATA/'Study60' if expanded else DATA
    model=folder/'SliceNet.onnx'
    meta=json.loads((folder/('research.json' if expanded else 'model.json')).read_text())
    if hashlib.sha256(model.read_bytes()).hexdigest()!=meta['onnx_sha256']:
        raise ValueError('模型文件校验失败，请重新解压完整软件包。')
    key=meta['onnx_sha256']
    if key not in _sessions:
        import onnxruntime as ort
        ort.disable_telemetry_events()
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        opt.inter_op_num_threads=1
        opt.enable_cpu_mem_arena=False
        _sessions[key]=ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])
    _session=_sessions[key]
    a=sitk.GetArrayViewFromImage(ct)
    n,h,w=a.shape
    if individual and not picture:
        raise ValueError('仅图片支持逐张模式。')
    offsets=np.zeros(5,dtype=int) if individual else np.arange(-2,3)
    prob=np.empty(a.shape,np.float32)
    for i in range(n):
        batch=a[np.clip(i+offsets,0,n-1)]
        if not picture:
            batch=window(batch)
        x=np.pad(batch,((0,0),(0,-h%8),(0,-w%8)),mode='edge')
        prob[i]=_session.run(None,{'ct':x[None].astype('f')/255})[0][0,0,:h,:w]
        progress(int((i+1)*(45 if phase4 else 95)/n))
    if not np.isfinite(prob).all():
        raise ValueError('输出无效')
    mode='picture' if picture and (individual or n==1) else 'volume'
    cutoff=.975 if expanded and (review or phase4) else meta[mode]
    mask,hits=instance_map(prob,cutoff,independent=individual)
    info=dict(model='SliceNet-60' if expanded else 'SliceNet',mode=mode,weights_sha256=meta['sha256'],onnx_sha256=meta['onnx_sha256'],
              cutoff=cutoff,candidates=hits,status='research_candidates_only',
              input_mode=('independent' if individual else 'ordered') if picture and n>1 else mode)
    if phase4:
        from studio_phase4 import review as review_ct
        mask,hits,models=review_ct(a,ct.GetSpacing(),mask,DATA/'Phase4',progress)
        info.update(model='Phase 4',cutoff=models['cut'],candidates=hits,phase4=models,base_cutoff=cutoff)
    progress(100)
    return (mask if instances else (mask>0).astype(np.uint8)),info

