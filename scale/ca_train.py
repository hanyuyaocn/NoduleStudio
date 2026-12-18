"""Axis64: local known-centre segmentation. Run from scale, after make64.py."""
import torch, time, json, argparse
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import numpy as np
D=Path('ca64')
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)
def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv3d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
def stage(a,b,stride):
    return nn.Sequential(conv(a,b,stride),conv(b,b))
class AxisFusion(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.q=nn.Linear(c*4,c//4)
        self.k=nn.Linear(c*4,c)
        self.gen=nn.Sequential(nn.Linear(c,c),nn.ReLU(),nn.Linear(c,c*3))
        self.local=nn.Conv3d(c,c,3,padding=1,groups=c,bias=False)
        self.norm=nn.GroupNorm(4,c)
    def forward(self,x,u):
        b,c=x.shape[:2]
        a=x+u
        branches=[a]+[a.amax(i,keepdim=True) for i in (2,3,4)]
        vec=torch.cat([v.mean((2,3,4)) for v in branches],1)
        q=self.q(vec)[:,None,:]
        k=self.k(vec).view(b,4,-1)
        w=((q*k).sum(2)/(c//4)**.5).softmax(1)
        att=sum(t*w[:,i,None,None,None,None] for i,t in enumerate(branches))
        # Per-case dynamic mixture of identity and depthwise 3x3x3 kernels.
        ab,bias=self.gen(att.mean((2,3,4))).split([2*c,c],1)
        gates=ab.view(b,2,c,1,1,1).softmax(1)
        v=gates[:,0]*att+gates[:,1]*self.local(att)+bias[:,:,None,None,None]
        return x+self.norm(v)
class Axis64(nn.Module):
    def __init__(self):
        super().__init__()
        widths=[8,24,48,96,192]
        self.enc=nn.ModuleList([stage(a,b,1 if i==0 else 2) for i,(a,b) in enumerate(zip([3]+widths,widths))])
        self.in_proj=nn.Linear(192,512)
        self.att=nn.TransformerEncoderLayer(512,8,1024,dropout=.0,activation='gelu',batch_first=True,norm_first=True)
        self.out_proj=nn.Linear(512,192)
        z=torch.arange(4.)
        coords=torch.stack(torch.meshgrid(z,z,z,indexing='ij'),-1).reshape(64,3,1)
        phase=coords*(10000**(-torch.arange(85)/85))
        self.register_buffer('pe',F.pad(torch.cat((phase.sin(),phase.cos()),-1).reshape(64,-1),(0,2)))
        self.up=nn.ModuleList()
        self.fuse=nn.ModuleList()
        self.decode=nn.ModuleList()
        for a,b in zip(widths[::-1],widths[-2::-1]):
            self.up.append(nn.ConvTranspose3d(a,b,2,2))
            self.fuse.append(AxisFusion(b))
            self.decode.append(stage(2*b,b,1))
        self.head=nn.Conv3d(8,1,1)
        z=torch.arange(64.)-32
        self.register_buffer('distance',sum(v**2 for v in torch.meshgrid(z,z,z,indexing='ij'))[None,None])
    def forward(self,x,offset=None):
        # Reconstructed high-frequency detail of a one-level Haar decomposition.
        detail=x-F.interpolate(F.avg_pool3d(x,2),scale_factor=2)
        prior=torch.exp(-self.distance/72).expand_as(x)
        if offset is not None:prior=prior.roll(offset,(2,3,4))
        x=torch.cat([x,detail*3,prior],1)
        if not torch.onnx.is_in_onnx_export():x=x.contiguous(memory_format=torch.channels_last_3d)
        s=[]
        for layer in self.enc:
            x=layer(x);s.append(x)
        tok=self.in_proj(x.flatten(2).transpose(1,2))
        tok=self.att(tok+self.pe.to(tok.dtype))
        x=x+.2*self.out_proj(tok).transpose(1,2).reshape_as(x)
        for up,f,d,skip in zip(self.up,self.fuse,self.decode,s[-2::-1]):
            u=up(x)
            x=d(torch.cat([u,f(skip,u)],1))
        return self.head(x).float()-4.
def loss(z,y):
    # Boundary weighting and a capped per-crop foreground boost.
    dims=(2,3,4)
    w=1+5*(y-F.avg_pool3d(y,5,1,2)).abs()
    fg=(.015/(y.mean(dims,keepdim=True)+1e-6)).clamp(1,16)
    bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*w*(1+y*(fg-1))).mean(dims)
    p=z.sigmoid()
    i=(p*y*w).sum(dims)
    iou=1-(i+1)/(((p+y)*w).sum(dims)-i+1)
    return (.4*bce+.6*iou).mean()
def data(group):
    with np.load(D/(group+'.npz')) as a:
        return (torch.tensor(a['x'],device=device)[:,None].float(),torch.tensor(a['y'],device=device)[:,None].float(),list(a['names']))
@torch.inference_mode()
def evaluate(net,dataset,micro,shift=None):
    net.eval()
    x,y,names=dataset
    probs=[];losses=[]
    for i in range(0,len(names),micro):
        chunk=x[i:i+micro]
        if shift:
            # Move CT and label together relative to the fixed patch centre; pad with air.
            pads=tuple(j for s in reversed(shift) for j in (s,-s))
            chunk=F.pad(chunk,pads)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            z=net(chunk)
        if shift:z=F.pad(z,tuple(j for s in reversed(shift) for j in (-s,s)),value=-30.)
        losses.append(float(loss(z,y[i:i+micro]))*len(chunk))
        probs.append(z.sigmoid())
    p=torch.cat(probs)>=.5
    dims=(1,2,3,4)
    tp=(p*y).sum(dims)
    ds=(2*tp/(p.sum(dims)+y.sum(dims))).tolist()
    return dict(loss=sum(losses)/len(names),dice=float(np.mean(ds)),voxel_precision=float(tp.sum()/p.sum().clamp_min(1)),voxel_recall=float(tp.sum()/y.sum()),regions=dict(zip(map(str,names),ds)))
def save(file,r):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,indent=2,allow_nan=False))
    tmp.replace(file)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--micro',type=int,default=2,choices=[1,2,4,8])
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.manual_seed(92)
    net=Axis64().to(device,memory_format=torch.channels_last_3d)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    x,y,names=data('train')
    val=data('val')
    print(device,len(names),sum(t.numel() for t in net.parameters()),flush=True)
    best=1e6;stop=0;history=[]
    if a.resume:
        state=torch.load(D/'last.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        best=state['best'];stop=state['stop'];history=state['history']
    elif (D/'best.pt').exists():raise RuntimeError('Use --resume or a new folder')
    for epoch in range(len(history)+1,a.epochs+1):
        if stop>=10: break
        start=time.monotonic()
        rng=np.random.default_rng(92+epoch)
        order=rng.permutation(len(x))
        net.train()
        for j in range(0,len(x),8):
            ids=order[j:j+8]
            opt.zero_grad(set_to_none=True)
            for i in range(0,len(ids),a.micro):
                idx=ids[i:i+a.micro]
                flips=[d for d in (3,4) if rng.random()<.5]
                u=x[idx].flip(flips);v=y[idx].flip(flips)
                jitter=tuple(map(int,rng.integers(-2,3,3))) if rng.random()<.5 else None
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                    z=net(u,jitter)
                cost=loss(z,v)
                (cost*len(idx)/len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            if epoch==1 and j==0:print('first step',float(cost),torch.cuda.max_memory_allocated()/2**20,flush=True)
        m=evaluate(net,val,a.micro)
        m.pop('regions')
        m.update(epoch=epoch,seconds=time.monotonic()-start,MiB=torch.cuda.max_memory_allocated()/2**20)
        history.append(m)
        print(m,flush=True)
        save(D/'history.json',history)
        if m['loss']<best:
            best=m['loss'];stop=0
            torch.save(net.state_dict(),D/'best.pt')
        else:stop+=1
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),history=history,stop=stop,best=best),D/'last.tmp')
        (D/'last.tmp').replace(D/'last.pt')
    net.load_state_dict(torch.load(D/'best.pt',weights_only=True))
    test=data('test')
    scores={'centre':evaluate(net,test,a.micro)}
    for i in range(3):
        for delta in [-3,3]:
            offset=[0]*3;offset[i]=delta
            scores[str(offset)]=evaluate(net,test,a.micro,tuple(offset))
    save(D/'results.json',scores)
    print('final',[(k,v['dice']) for k,v in scores.items()],flush=True)
if __name__=='__main__':main()
