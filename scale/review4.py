"""Multitask local review: train on patient-disjoint detector proposals and reference patches."""
from core import *
from ca_train import save
import time
out=Path('review4')
def patch(c,point):
    sp=c.spacing[::-1]
    left=np.maximum(0,np.floor(point-26/sp).astype(int))
    sl=tuple(slice(i,j) for i,j in zip(left,np.ceil(point+26/sp).astype(int)))
    return ndi.affine_transform(c.a[sl],np.diag(1/sp),offset=point-left-24/sp,output_shape=(48,)*3,order=1,cval=25)
def pairs():
    keys=split('local.csv','train')
    neg=[];seen=set();meta=[]
    for i in range(3):
        fold=json.loads((out/f'fold{i}.json').read_text())
        assert set(fold['train']).isdisjoint(fold['held']) and fold['split']==sha('local.csv')
        assert set(keys)==set(fold['train'])|set(fold['held'])
        for key,hits in fold['held'].items():
            assert key not in seen
            seen.add(key)
            c=Case(key)
            near=np.concatenate((c.pos,c.unc),1).T
            count=0
            for score,pt in hits:
                if np.any(np.linalg.norm((near-pt)*c.spacing[::-1],axis=1)<7):continue
                neg.append(patch(c,np.asarray(pt)))
                meta.append(dict(key=key,fold=i,score=score,point=pt))
                count+=1
                if count==10:break
    assert seen==set(keys)
    save(out/'negatives.json',meta)
    with np.load('ca64/train.npz') as a:
        y=a['y'][:,8:56,8:56,8:56]
        pos=[]
        for name in a['names']:
            key,j=str(name).rsplit('_',1)
            assert key in keys
            c=Case(key)
            pos.append(patch(c,c.targets[int(j)-1].mean(1)))
        assert y.min()==0 and y.sum((1,2,3)).min()>0
    print('pos,neg',len(pos),len(neg),flush=True)
    return [torch.tensor(np.asarray(a),device=device)[:,None].float() for a in (pos,y,neg)]
def block(a,b,s=1):
    return nn.Sequential(nn.Conv3d(a,b,3,s,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv3d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class Reviewer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(3,12);self.b=block(12,24,2);self.c=block(24,48,2);self.d=block(48,80,2)
        self.u=block(128,48);self.v=block(72,24);self.w=block(36,12)
        self.mask=nn.Conv3d(12,1,1)
        self.review=nn.Sequential(nn.Linear(152,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1))
        coords=torch.arange(32.)-16
        r=sum(v*v for v in torch.meshgrid(coords,coords,coords,indexing='ij'))
        self.register_buffer('prior',torch.exp(-r/40)[None,None])
    def forward(self,x):
        x=x/127.5-1
        core=x[:,:,8:40,8:40,8:40]
        wide=F.interpolate(x,size=32,mode='trilinear',align_corners=False)
        v=torch.cat([core,wide,self.prior.expand_as(core)],1)
        if not torch.onnx.is_in_onnx_export():v=v.contiguous(memory_format=torch.channels_last_3d)
        a=self.a(v)
        b=self.b(a);c=self.c(b);d=self.d(c)
        features=torch.cat([v[:,:,n//4:3*n//4,n//4:3*n//4,n//4:3*n//4].mean((2,3,4)) for v,n in [(b,16),(c,8),(d,4)]],1)
        scores=self.review(features).float().flatten()
        for layer,skip in [(self.u,c),(self.v,b),(self.w,a)]:
            d=layer(torch.cat((F.interpolate(d,scale_factor=2),skip),1))
        return self.mask(d).float()-3,scores
def create():
    return Reviewer().to(device,memory_format=torch.channels_last_3d)
def tensors(xs):
    return torch.tensor(np.stack(xs),device=device)[:,None].float()
def known(group):
    x=[];names=[]
    for key in split('ca64/fresh.csv' if group=='fresh' else 'local.csv',group):
        c=Case(key)
        for j,t in enumerate(c.targets):
            pt=t.mean(1); x.append(patch(c,pt))
            names.append(key+'_'+str(j+1))
    from calibrate64 import sets
    a,y,keys=sets(group)
    assert list(keys)==names
    return tensors(x),tensors(y),names
@torch.inference_mode()
def apply(net,x,tta=False):
    net.eval()
    def run(u):
        masks=[];scores=[]
        for dims in ([(),(3,),(4,),(3,4)] if tta else [()]):
            v=u.flip(dims).roll([1]*len(dims),dims) if dims else u
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                m,s=net(v)
            masks.append((m.roll([-1]*len(dims),dims).flip(dims) if dims else m).sigmoid())
            scores.append(s.sigmoid())
        return torch.stack(masks).mean(0),torch.stack(scores).mean(0)
    m,s=zip(*(run(v) for v in x.split(12)))
    return F.pad(torch.cat(m),(16,)*6),torch.cat(s)
def dice(p,y,t=.5):
    z=p>=t;dims=(1,2,3,4)
    return 2*(z*y).sum(dims)/(z.sum(dims)+y.sum(dims)).clamp_min(1)
def train():
    if (out/'review.pt').exists():raise FileExistsError('Preserve previous run')
    torch.manual_seed(491)
    rng=np.random.default_rng(491)
    x,y,neg=pairs()
    vx,vy,_=known('val')
    net=create()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001)
    steps=2200
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    stats=[];best=-1;start=time.monotonic()
    label=torch.tensor([1.]*8+[0.]*6,device=device)
    for i in range(1,steps+1):
        net.train(); opt.zero_grad(set_to_none=True)
        idx=rng.integers(len(x),size=8)
        a=torch.cat([x[idx],neg[rng.integers(len(neg),size=6)]])
        b=y[idx]
        flip=tuple(k for k in (2,3,4) if rng.random()<.5)
        shifts=tuple(int(k) for k in rng.integers(-2,3,3)) if rng.random()<.6 else (0,0,0)
        shift=tuple(s+int(k in flip) for k,s in zip((2,3,4),shifts))
        a=a.flip(flip).roll(shift,(2,3,4));b=b.flip(flip).roll(shift,(2,3,4))
        if rng.random()<.5:a=a.transpose(3,4);b=b.transpose(3,4)
        b=b[:,:,8:40,8:40,8:40]
        a=(a*(.9+.2*torch.rand((14,1,1,1,1),device=device))+torch.randn_like(a)*4+torch.randn((14,1,1,1,1),device=device)*6).clamp(0,255)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
            z,s=net(a)
        z=z[:8]
        p=z.sigmoid()
        dims=(2,3,4)
        overlap=(2*(p*b).sum(dims)+1)/((p+b).sum(dims)+1)
        ce=F.binary_cross_entropy_with_logits(z,b,reduction='none')
        loss=1-overlap.mean()+.5*(ce*(1+5*b)).mean()+.13*F.binary_cross_entropy_with_logits(s,label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step();sched.step()
        if i%100==0:
            p,_=apply(net,vx,True)
            val=float(dice(p,vy).mean())
            m=dict(step=i,dice=val,seconds=round(time.monotonic()-start,1))
            stats.append(m);save(out/'review-history.json',stats);print(m,flush=True)
            if val>best:
                best=val
                torch.save(net.state_dict(),out/'review.pt')
                save(out/'review-selection.json',m)
    print('finished',best,flush=True)
if __name__=='__main__':train()
