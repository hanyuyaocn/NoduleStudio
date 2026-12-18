"""Export Phase 4 CPU inference graphs from the trained PyTorch checkpoints."""
import sys,os,hashlib,json
from pathlib import Path
import torch,numpy as np
from ca_train import Axis64
from centres3d import Centre3D
from review4 import Reviewer
sys.path.insert(0,str(Path('../.runtime/export4py312').resolve()))
import onnx
torch.backends.mha.set_fastpath_enabled(False)
d=Path('../NoduleStudio/Data/Phase4')
d.mkdir(parents=True,exist_ok=True)
class Score(torch.nn.Module):
    def __init__(self,m):
        super().__init__()
        self.m=m
    def forward(self,x):
        return self.m(x)[1].sigmoid()
config={}
torch.manual_seed(25)
for name,model,path,shape in [('centre',Centre3D(),'centre_run/best.pt',(48,96,96)),('axis',Axis64(),'ca64/best.pt',(64,)*3),('review',Reviewer(),'review4/review.pt',(48,)*3)]:
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if name=='review':model=Score(model)
    model.eval()
    dest=d/(name+'.onnx')
    x=torch.rand(1,1,*shape)*(255 if name=='review' else 1)
    with torch.no_grad():
        y=model(x)
        torch.onnx.export(model,x,str(dest),input_names=['ct'],output_names=['output'],opset_version=17,dynamo=False,
            dynamic_axes={'ct':{2:'d',3:'h',4:'w'},'output':{2:'d',3:'oh',4:'ow'}} if name=='centre' else None)
    onnx.checker.check_model(str(dest))
    np.savez(d.parent.parent.parent/'.runtime'/('check4-'+name+'.npz'),x=x.numpy(),y=y.numpy())
    config[name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    print(name,dest.stat().st_size,flush=True)
config.update(cut=json.loads(Path('review4/locked.json').read_text())['cut'],centre_cut=json.loads(Path('centre_run/locked.json').read_text())['cut'])
(d/'models.json').write_text(json.dumps(config,indent=2))
