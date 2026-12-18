"""Unprompted axial U-Net. No location, labels or patient information at inference."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'automatic'/'best.pt'


def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.SiLU())


class SliceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(5,12)
        self.b=block(12,24)
        self.c=block(24,48)
        self.d=block(48,64)
        self.e=block(112,48)
        self.f=block(72,24)
        self.g=block(36,12)
        self.out=nn.Conv2d(12,1,1)

    def forward(self,x):
        a=self.a(x)
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        d=self.d(F.max_pool2d(c,2))
        for skip,layer in [(c,self.e),(b,self.f),(a,self.g)]:
            d=layer(torch.cat([F.interpolate(d,scale_factor=2),skip],1))
        return self.out(d)[:,0]


def load(device,path=WEIGHTS):
    model=SliceNet()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def probability(model,volume,individual=False,indices=None):
    device=next(model.parameters()).device
    if indices is None:
        indices=np.arange(len(volume))
    h,w=volume.shape[1:]
    result=[]
    for start in range(0,len(indices),4):
        ids=np.asarray(indices[start:start+4])[:,None]+(np.zeros(5,int) if individual else np.arange(-2,3))
        batch=volume[np.clip(ids,0,len(volume)-1)]
        x=torch.as_tensor(batch,device=device).float()/255
        x=F.pad(x,(0,-w%8,0,-h%8),mode='replicate')
        y=model(x).sigmoid()[:,:h,:w]
        result.append(y.cpu().numpy())
    return np.concatenate(result)


if __name__=="__main__":
    import sys
    torch.set_num_threads(4)
    volume=np.load(sys.argv[1],allow_pickle=False,mmap_mode="r")
    device="cuda" if torch.cuda.is_available() and len(volume)>1 else "cpu"
    try:
        prob=probability(load(device,ROOT/'refined'/'best.pt'),volume)
    except torch.cuda.OutOfMemoryError:
        prob=probability(load('cpu',ROOT/'refined'/'best.pt'),volume)
    np.save(sys.argv[2],prob)

