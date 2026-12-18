"""Build only the offline desktop app and inference weights, without datasets."""
from pathlib import Path
from version import VERSION, REPO, NOTES
import os,sys,subprocess,hashlib,zipfile,json,shutil
root=Path(__file__).resolve().parent
os.chdir(root)
work=root/'.runtime'/VERSION
work.mkdir(parents=True,exist_ok=True)
os.environ.update(TEMP=str(work),TMP=str(work),PYINSTALLER_CONFIG_DIR=str(work/'pycache4'))
dist=work/'dist/NoduleStudioLite'
out=root/'Releases'/f'NoduleStudioLite-{VERSION}.exe'
if out.exists():raise FileExistsError(out)
if '--build' in sys.argv:
    cmd=[sys.executable,'-B','-m','PyInstaller','--noconfirm','--distpath',str(dist.parent),'--workpath',str(work/'build'),'--specpath',str(work/'spec'),'--name','NoduleStudioLite','--windowed','--icon',str(root/'NoduleStudio/Data/studio.ico')]
    for name in ['torch','onnx','matplotlib','pytest','scipy.tests','IPython','tkinter','pydicom']:
        cmd.extend(['--exclude-module',name])
    subprocess.run(cmd+['--collect-binaries','onnxruntime','studio_lite.py'],check=True)
cs=Path('StudioPortable.cs').read_text(encoding='utf8').replace('NoduleStudio4','NoduleStudioLite').replace('Nodule Studio 4','Nodule Studio Lite')
cs=cs.replace('NoduleStudioLite-Local',f'NoduleStudioLite-Local-{VERSION}')
# A portable copy uses the folder selected on the destination machine.
cs=cs.replace('new DriveInfo(Path.GetPathRoot(path)).DriveType!=DriveType.Fixed || path.StartsWith("C:",StringComparison.OrdinalIgnoreCase)',
              'new DriveInfo(Path.GetPathRoot(path)).DriveType==DriveType.Network')
cs=cs.replace('请把程序放在 D 盘等本地非系统盘的可写文件夹，再双击运行。','请把程序放在本地可写文件夹，再双击运行。')
cs=cs.replace('D 盘的新文件夹','本地的新文件夹')
(work/'lite.cs').write_text(cs,encoding='utf-8-sig')
subprocess.run([os.environ['WINDIR']+r'\Microsoft.NET\Framework64\v4.0.30319\csc.exe','/nologo','/target:winexe','/platform:x64','/win32icon:NoduleStudio/Data/studio.ico','/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll','/out:'+str(work/'LiteLoader.exe'),str(work/'lite.cs')],check=True)
update_source=Path('UpdateCheck.cs').read_text(encoding='utf8').replace('@VERSION@',VERSION).replace('@REPO@',REPO)
(work/'UpdateCheck.cs').write_text(update_source,encoding='utf-8-sig')
subprocess.run([os.environ['WINDIR']+r'\Microsoft.NET\Framework64\v4.0.30319\csc.exe','/nologo','/target:winexe','/platform:x64','/win32icon:NoduleStudio/Data/studio.ico','/r:System.Security.dll','/r:System.Web.Extensions.dll','/out:'+str(work/'UpdateCheck.exe'),str(work/'UpdateCheck.cs')],check=True)
files={'UpdateCheck.exe':work/'UpdateCheck.exe'}
for p in dist.rglob('*'):
    if p.is_file():
        assert not p.is_symlink() and p.resolve().is_relative_to(dist)
        name=p.relative_to(dist).as_posix()
        assert name.startswith('_internal/') or name=='NoduleStudioLite.exe'
        files[name]=p
base=Path('NoduleStudio/Data')
for item in ('studio.ico','SliceNet.onnx','Study60/SliceNet.onnx','Phase4/axis.onnx','Phase4/centre.onnx','Phase4/review.onnx','Phase4/models.json','CREDITS.txt'):
    files['Data/'+item]=base/item
for name in ('model.json','Study60/research.json'):
    original=json.loads((base/name).read_text())
    fields={k:original[k] for k in ['volume','picture','sha256','onnx_sha256'] if k in original}
    files['Data/'+name]=json.dumps(fields,indent=2).encode()
for f in (base/'licenses').iterdir():
    if f.is_file() and not f.name.startswith('pydicom'):files['Data/licenses/'+f.name]=f
out.parent.mkdir(exist_ok=True)
shutil.copyfile(work/'LiteLoader.exe',out)
manifest=[]
with zipfile.ZipFile(out,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for name,f in sorted(files.items()):
        assert not name.lower().endswith(('.png','.jpg','.jpeg','.pdf','.dcm','.dicom','.nii','.gz','.npy','.npz','.csv','.pt','.pth'))
        assert not any(a in name.lower() for a in ('example','training.zip','test_files','testimages','multinodule','gallery','pydicom'))
        if isinstance(f,bytes):
            z.writestr(name,f)
            h=hashlib.sha256(f).hexdigest()
        else:
            z.write(f,name)
            with f.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest.append(h+'  '+name+'\n')
    z.writestr('Files.sha256',''.join(manifest))
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    weights=[k for k in z.namelist() if k.endswith('.onnx')]
    assert len(weights)==5
    for k in weights: assert files[k].read_bytes()==z.read(k)
    print('Bytes',out.stat().st_size,'extracted',sum(f.file_size for f in z.infolist()),'models',weights)
    print('Data files',[f for f in z.namelist() if f.startswith('Data/') and 'licenses/' not in f])

checksum=hashlib.sha256(out.read_bytes()).hexdigest()
out.with_suffix('.exe.sha256').write_text(checksum+'  '+out.name+'\n',encoding='utf8')
(out.parent/'latest.json').write_text(json.dumps({'tag_name':'v'+VERSION,'body':NOTES},ensure_ascii=False)+'\n',encoding='utf8')
