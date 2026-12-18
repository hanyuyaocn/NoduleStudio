"""Local volume I/O, annotation export and reproducible ROI experiments."""
import json
import sys
import os, shutil, tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".packages"))
import SimpleITK as sitk
import numpy as np
from scipy import ndimage as ndi


def scalar(image):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("请选择三维单通道图像")
    return image


def _needs_alias(path):
    return sys.platform=='win32' and (not str(path).isascii() or len(str(path))>=240)

def _alias(source, target):
    try:
        os.link(source,target)
    except OSError:
        shutil.copyfile(source,target)

def read_ct(path):
    """Keep non-ASCII paths out of Windows narrow-path ITK backends."""
    p=Path(path)
    folder=p.is_dir()
    files=[f for f in p.iterdir() if f.is_file() and not f.is_symlink()] if folder else [p]
    if not (_needs_alias(p) or any(_needs_alias(f) for f in files)):
        return _read_ct(p)
    with tempfile.TemporaryDirectory(dir='.',prefix='ct-') as tmp:
        local=Path(tmp).relative_to(Path.cwd()) if Path(tmp).is_absolute() else Path(tmp)
        if folder:
            for i,f in enumerate(files):
                _alias(f,local/f'{i:06d}.dcm')
            return _read_ct(local)
        f=local/('scan.nii.gz' if p.name.lower().endswith('.nii.gz') else 'scan.nii')
        _alias(p,f)
        return _read_ct(f)

def write_nifti(image,path):
    if not _needs_alias(path):
        return sitk.WriteImage(image,str(path))
    with tempfile.TemporaryDirectory(dir='.',prefix='out-') as tmp:
        local=Path(tmp).relative_to(Path.cwd()) if Path(tmp).is_absolute() else Path(tmp)
        f=local/'output.nii.gz'
        sitk.WriteImage(image,str(f))
        with f.open('rb') as src,Path(path).open('xb') as dst:
            shutil.copyfileobj(src,dst)

def _read_ct(path):
    if not Path(path).is_dir():
        return scalar(sitk.ReadImage(str(path)))
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(path))
    if len(ids) != 1:
        raise ValueError("请选一个只含单个 CT 序列的文件夹，检测到 %d 个序列" % len(ids))
    files = reader.GetGDCMSeriesFileNames(str(path), ids[0])
    positions = []
    for name in files:
        # Read the geometry via the existing local GDCM backend. This avoids
        # loading any sample or download machinery just to inspect CT tags.
        header = sitk.ImageFileReader()
        header.SetImageIO("GDCMImageIO")
        header.SetFileName(name)
        header.ReadImageInformation()
        def tag(key):
            if not header.HasMetaDataKey(key):
                raise ValueError("缺少 CT 几何信息 " + key)
            return header.GetMetaData(key).strip(" \0")
        def numbers(key,n):
            values = [float(v) for v in tag(key).split("\\")]
            if len(values)!=n or not np.isfinite(values).all():
                raise ValueError("CT 几何信息无效 " + key)
            return values
        if tag("0008|0060") != "CT" or (header.HasMetaDataKey("0028|0008") and int(tag("0028|0008"))!=1):
            raise ValueError("仅支持常规 CT 序列")
        geometry = np.array([*numbers("0020|0037",6), *numbers("0028|0030",2), int(tag("0028|0010")), int(tag("0028|0011"))], float)
        if positions and not np.allclose(geometry, previous, atol=1e-5):
            raise ValueError("切片方向或像素间距不一致")
        previous = geometry
        positions.append(np.array(numbers("0020|0032",3)))
    if len(files) < 2:
        raise ValueError("需要多张单帧 CT 切片")
    steps = np.diff(positions, axis=0)
    normal = np.cross(previous[:3], previous[3:6])
    delta = np.median(steps @ normal)
    if abs(delta) < 0.001 or not np.allclose(steps, normal * delta, atol=0.02):
        raise ValueError("序列可能缺层、重复或存在机架倾斜，请先校正")
    reader.SetFileNames(files)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    return scalar(reader.Execute())


def binary(path, ct):
    mask = scalar(sitk.ReadImage(str(path)))
    if mask.GetSize() != ct.GetSize() or any(
        not np.allclose(a, b, atol=1e-4, rtol=0) for a, b in (
            (mask.GetOrigin(), ct.GetOrigin()), (mask.GetSpacing(), ct.GetSpacing()),
            (mask.GetDirection(), ct.GetDirection()))):
        raise ValueError("掩膜与 CT 的大小或空间坐标不匹配")
    a = sitk.GetArrayFromImage(mask)
    if not np.all((a == 0) | (a == 1)):
        raise ValueError("掩膜须为二值 0/1")
    return a.astype(np.uint8)


def as_image(a, ref):
    out = sitk.GetImageFromArray(a)
    out.CopyInformation(ref)
    return out


def save_case(folder, ct, mask, author, lesion, source, initial=None, ai_info=None):
    now = datetime.now(timezone.utc)
    dest = Path(folder) / now.strftime("case_%Y%m%dT%H%M%S_%fZ")
    dest.mkdir()
    sitk.WriteImage(ct, str(dest / "image.nii.gz"))
    sitk.WriteImage(as_image(mask, ct), str(dest / "mask.nii.gz"))
    if initial is not None:
        sitk.WriteImage(as_image(initial, ct), str(dest / "prediction.nii.gz"))
    meta = dict(version=2, utc=now.isoformat(), annotator=author, lesion_id=lesion, ai=ai_info,
                source=source, spacing_xyz=ct.GetSpacing(), origin_xyz=ct.GetOrigin(),
                direction=ct.GetDirection(), size_xyz=ct.GetSize(), voxels=int(mask.sum()),
                volume_mm3=float(mask.sum()*np.prod(ct.GetSpacing())), status="research_draft")
    (dest / "annotation.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    return dest


def grow(a, zyx, spacing, threshold=-320, radius=15):
    # Seeded 6-connected component in a sphere measured in mm.
    step = np.array(spacing[::-1])
    center = np.array(zyx)
    reach = np.ceil(radius/step).astype(int)
    lo = np.maximum(0, center-reach)
    hi = np.minimum(a.shape, center+reach+1)
    box = tuple(slice(i,j) for i,j in zip(lo, hi))
    distance2 = sum(((g-k)*s)**2 for g,k,s in zip(np.ogrid[box], center, step))
    regions, _ = ndi.label((a[box] >= threshold) & (distance2 <= radius**2))
    label = regions[tuple(center-lo)]
    if not label:
        raise ValueError("种子点低于阈值，请调整 HU 或重选位置")
    result = np.zeros(a.shape, np.uint8)
    result[box] = regions == label
    return result


def scores(a, b, spacing):
    a, b = a.astype(bool), b.astype(bool)
    common = int((a & b).sum())
    total = int(a.sum()+b.sum())
    result = dict(dice=2*common/total if total else None,
                  iou=common/(total-common) if total else None,
                  hd_mm=None, assd_mm=None)
    if a.any() and b.any():
        from scipy.spatial import cKDTree
        x, y = [np.argwhere(m ^ ndi.binary_erosion(m))*spacing[::-1] for m in (a,b)]
        d = np.concatenate([cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]])
        result.update(hd_mm=float(d.max()), assd_mm=float(d.mean()))
    return result


def demo():
    z,y,x = np.ogrid[:41,:256,:256]
    body = ((x-128)/120)**2 + ((y-128)/102)**2 < 1
    lung = ((abs(x-128)-52)/43)**2 + ((y-125)/78)**2 < 1
    a = np.where(lung,-825,np.where(body,40,-1000)) + np.random.default_rng(31).normal(0,24,(41,256,256))
    a[((x-128)**2+(y-197)**2 < 14**2) & (z>=0)] = 450
    truth = ((x-182)**2+(y-110)**2+((z-20)*2)**2 <= 10**2)
    a[truth] = 45
    ct = sitk.GetImageFromArray(ndi.gaussian_filter(a,(.45,.9,.9)).astype(np.int16))
    ct.SetSpacing((.75,.75,1.5))
    return ct, truth.astype(np.uint8)

