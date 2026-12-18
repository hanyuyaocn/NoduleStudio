"""Local evaluation of original, unedited predictions against supplied binary masks."""
import csv
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from PIL import Image
from volume import sitk,read_ct
from series_io import local_path
def binary(a):
    if not (np.all((a==0)|(a==1)) or np.all((a==0)|(a==255))):
        raise ValueError('参考必须是 0/1 或 0/255 二值掩膜，不能使用原图、彩色轮廓或标注人数图。')
    return a>0
def reference(ct,paths,picture,path):
    path=local_path(path)
    size=ct.GetSize()[::-1]
    if not picture:
        if not str(path).lower().endswith(('.nii','.nii.gz')) or path.samefile(paths[0]):
            raise ValueError('请选择与原图配准的独立 NIfTI 掩膜。')
        v=read_ct(path)
        if v.GetDimension()!=3 or v.GetNumberOfComponentsPerPixel()!=1 or not v.IsSameImageGeometryAs(ct,1e-5,1e-6):
            raise ValueError('参考掩膜的尺寸、层距、原点或方向与 CT 不一致，不能直接评估。')
        return binary(sitk.GetArrayViewFromImage(v))
    if len(paths)!=size[0]:raise ValueError('图片层数有误。')
    files=[path]
    if len(paths)>1:
        files=[local_path(path/(p.stem+'.png')) for p in paths]
        if len(set(files))!=len(files) or any(not f.is_file() for f in files):
            raise ValueError('为每张图准备同名的 PNG 掩膜，含无结节的全黑层，放在另一个文件夹。')
    r=np.empty(size,bool)
    for j,(src,f) in enumerate(zip(paths,files)):
        # Dragging from an archive may leave only a filename once decoding finishes.
        if f==src or (src.exists() and f.samefile(src)):
            raise ValueError('请选择独立标注，不要选原图。')
        with Image.open(f) as im:
            if im.format!='PNG' or im.size!=size[:0:-1] or im.mode not in ('1','L','RGB','I;16'):
                raise ValueError('需同尺寸、同方向的黑白 PNG 掩膜。')
            a=np.asarray(im)
            if a.ndim==3:
                if not (a==a[:,:,:1]).all():raise ValueError('请使用黑白掩膜，勿使用彩色叠加图。')
                a=a[:,:,0]
            r[j]=binary(a)
    return r
def counts(p,r):
    conn=np.ones((3,)*p.ndim,np.uint8)
    a,n=ndi.label(p,conn,output=np.uint16)
    b,k=ndi.label(r,conn,output=np.uint16)
    if max(n,k)>2048:raise ValueError('碎片区域过多，请检查参考文件。')
    pv=np.bincount(a[p],minlength=n+1)[1:]
    rv=np.bincount(b[r],minlength=k+1)[1:]
    both=p&r
    overlap=np.zeros((n,k),np.int64)
    np.add.at(overlap,(a[both]-1,b[both]-1),1)
    iou=overlap/(pv[:,None]+rv[None,:]-overlap)
    ij=linear_sum_assignment(-((iou>=.10).astype(float)+.0001*iou))
    return (n,k,int((iou[ij]>=.10).sum()),int(pv.sum()),int(rv.sum()),int(overlap.sum()))
def score(labels,ref,mode):
    if labels.shape!=ref.shape:raise ValueError('参考形状不一致')
    p=labels>0
    if mode in ('picture','independent'):
        totals=np.sum([counts(u,v) for u,v in zip(p,ref)],axis=0)
    else:totals=counts(p,ref)
    n,k,h,x,y,b=map(int,totals)
    return dict(input_mode=mode,iou_cutoff=.10,predicted=n,reference=k,hits=h,unmatched=n-h,missed=k-h,
      detection_precision=h/n if n else None,detection_recall=h/k if k else None,
      dice=2*b/(x+y) if y else None,foreground_precision=b/x if x else None,foreground_recall=b/y if y else None,
      pixel_accuracy=1-(x+y-2*b)/p.size,intersection=b,predicted_area=x,reference_area=y)
def evaluate(ct,paths,picture,mask,mode,path):
    return score(mask,reference(ct,paths,picture,path),mode)
def pct(x):return '不适用' if x is None else f'{x:.2%}'
def summary(s):
    return f"原始预测   Dice  {pct(s['dice'])}\n查准率 {pct(s['detection_precision'])}   检出率 {pct(s['detection_recall'])}\n匹配 {s['hits']}/{s['reference']}   未匹配 {s['unmatched']}   漏检 {s['missed']}"
def details(s):
    scope='按每张图的二维区域分别匹配再汇总' if s['input_mode'] in ('picture','independent') else '按有序切片上的三维连通区域匹配'
    return summary(s)+f"\n\n前景精确率 {pct(s['foreground_precision'])}   前景召回率 {pct(s['foreground_recall'])}\n含背景的像素或体素准确率 {pct(s['pixel_accuracy'])}（易虚高）\n\n{scope}，IoU ≥ 0.10，一对一匹配。\n无参考前景时不计算 Dice 和检出率。\n请确认参考标注与影像属于同一病例且已对齐。\n评估针对自动预测，不包含后续手动修改。"
def write_metrics(folder,info):
    if 'evaluation' not in info:return
    row=dict(model=info['model'],score_cutoff=info['cutoff'],**info['evaluation'])
    with (folder/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
