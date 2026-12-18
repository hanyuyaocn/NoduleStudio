"""Offline matched-candidate 3D study. Run from scale/."""
from core import *
import time
out=Path('study3d')
out.mkdir(exist_ok=True)
def crop(c,center,n,pts=None):
    sp=c.spacing[::-1]
    mid=np.asarray(center)
    left=np.maximum(0,np.floor(mid-n/sp).astype(int))
    sl=tuple(slice(i,int(j)) for i,j in zip(left,np.ceil(mid+n/sp)+2))
    box=c.a[sl]
    m=np.zeros(box.shape,np.uint8)
    if pts is not None:
        indices=pts-left[:,None]
        ok=((indices>=0)&(indices<np.array(box.shape)[:,None])).all(0)
        m[tuple(indices[:,ok])]=1
    def transform(a,order):
        return ndi.affine_transform(a,np.diag(1/sp),offset=mid-left-(n//2)/sp,output_shape=(n,n,n),order=order)
    return np.stack([transform(box,1),transform(m,0)])

def prepare():
    hard=torch.load('run/last.pt',map_location='cpu',weights_only=True)['hard']
    pos=[];neg=[]
    for key in split('local.csv','train'):
        c=Case(key)
        for pts in c.targets:
            mid=np.rint(pts.mean(1)).astype(int)
            a=crop(c,mid,40,pts)
            if a[1].any():pos.append(a)
        for mid in hard[key][:3]:
            if not np.any(np.max(np.abs((c.pos.T-mid)*c.spacing[::-1]),axis=1)<10):
                neg.append(crop(c,mid,40))
    print('training regions and distractors',len(pos),len(neg),flush=True)
    np.savez(out/'tiles.npz',pos=pos,neg=neg)
def block3(a,b):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv3d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.enc=nn.ModuleList([block3(2,8),block3(8,16),block3(16,24),block3(24,32)])
        self.dec=nn.ModuleList([block3(56,24),block3(40,16),block3(24,8)])
        self.head=nn.Conv3d(8,1,1)
        if kind!='unet':
            self.att=nn.TransformerEncoderLayer(32,4,64,0.,activation='gelu',batch_first=True,norm_first=True)
            self.pe=nn.Parameter(torch.zeros(1,64,32))
        if kind=='hybrid':
            self.gates=nn.ModuleList([nn.Conv3d(w,w,1) for w in (24,16,8)])
            self.spatial=nn.ModuleList([nn.Conv3d(w,1,3,padding=1) for w in (24,16,8)])
        z=torch.arange(32)-16
        self.register_buffer('prior',torch.exp(-sum(a**2 for a in torch.meshgrid(z,z,z,indexing='ij'))/100.)[None,None])
    def forward(self,x):
        if self.kind=='hybrid':
            # Haar low-pass reconstruction and aggregate detail residual.
            x=x+.3*(x-F.interpolate(F.avg_pool3d(x,2),scale_factor=2))
        x=torch.cat((x,self.prior.expand_as(x)),1)
        skips=[]
        for i,b in enumerate(self.enc):
            if i: x=F.max_pool3d(x,2)
            x=b(x); skips.append(x)
        if self.kind!='unet':
            tokens=x.flatten(2).transpose(1,2)+self.pe
            x=self.att(tokens).transpose(1,2).reshape_as(x)
        for i,b in enumerate(self.dec):
            x=b(torch.cat([F.interpolate(x,scale_factor=2),skips[2-i]],1))
            if self.kind=='hybrid':
                x=x*(.5+torch.sigmoid(self.gates[i](x.mean((2,3,4),keepdim=True))+self.spatial[i](x)))
        return self.head(x)[:,0]
def data(group):
    rec=json.load(open('run/'+('validation' if group=='val' else 'expanded-regions')+'.json'))
    result={}
    for key in split('local.csv',group):
        c=Case(key)
        result[key]=(c,[r['peak'] for r in rec[key]['regions'] if r['score']>=.975])
    return result
def segment(net,c,peaks,cut=.5):
    # Peaks are supplied by SliceNet only. Never use reference for cropping.
    pred=np.zeros(c.a.shape,bool)
    for mid in peaks:
        a=crop(c,mid,32)[0]
        p=net(torch.tensor(a,device=device)[None,None].float()/255)[0].sigmoid().cpu().numpy()
        ids,n=ndi.label(p>=cut,conn)
        if not n:continue
        loc=np.argwhere(ids>0)
        dist=np.sum((loc-16)**2,1)
        if dist.min()>25:continue
        chosen=ids[tuple(loc[dist.argmin()])]
        sp=c.spacing[::-1]
        lo=np.maximum(0,np.floor(mid-16/sp).astype(int))
        hi=np.minimum(c.a.shape,np.ceil(mid+16/sp).astype(int))
        dest=tuple(slice(i,j) for i,j in zip(lo,hi))
        pred[dest]|=ndi.affine_transform((ids==chosen).astype('f'),np.diag(sp),offset=16+(lo-mid)*sp,output_shape=tuple(hi-lo),order=1)>=.5
    return pred
@torch.inference_mode()
def evaluate(net,cases):
    net.eval()
    rec={}
    for key,(c,peaks) in cases.items():
        pred=segment(net,c,peaks)
        # Match all refined regions after the same extent and size filters.
        rec[key]=proposals(pred,c.truth())
    return metrics(rec,.5)
def train(kind,val):
    torch.manual_seed(87);rnd=np.random.default_rng(87)
    loader=np.load(out/'tiles.npz')
    pos,neg=loader['pos'],loader['neg']
    net=Net(kind).to(device,memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    steps=600
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    best=-1;history=[]
    for t in range(1,steps+1):
        net.train()
        samples=[]
        for i in range(8):
            pool=pos if i<6 else neg
            a=pool[rnd.integers(len(pool))]
            sl=tuple(slice(j,j+32) for j in rnd.integers(1,8,3))
            a=a[(slice(None),)+sl]
            samples.append(np.rot90(a,rnd.integers(4),axes=(2,3))[:,::rnd.choice([-1,1])])
        a=torch.from_numpy(np.stack(samples)).to(device).float()
        x=a[:,:1]/255
        y=a[:,1]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda' and torch.cuda.is_bf16_supported()):
            z=net((x+torch.randn_like(x)*.014).clamp(0,1)).float()
        p=z.sigmoid()
        f=F.binary_cross_entropy_with_logits(z,y,reduction='none')*(p-y).square()
        loss=1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)+8*f.mean()+.25*(f*y).sum()/(y.sum()+1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step();sched.step()
        if t%200==0:
            m,_=evaluate(net,val)
            m['step']=t
            print(kind,m,flush=True);history.append(m)
            score=m['dice']+m['f2']
            if score>best:
                best=score;torch.save(net.state_dict(),out/(kind+'.pt'))
                write(out/(kind+'-best.json'),m)
            write(out/(kind+'-history.json'),history)
if __name__=='__main__':
    if not (out/'tiles.npz').exists():prepare()
    kinds=['unet','transformer','hybrid']
    val=data('val')
    for k in kinds:
        if not (out/(k+'-history.json')).exists() or len(json.load(open(out/(k+'-history.json'))))<3:train(k,val)
    test=data('test')
    for k in kinds:
        net=Net(k).to(device,memory_format=torch.channels_last_3d)
        net.load_state_dict(torch.load(out/(k+'.pt'),map_location=device,weights_only=True))
        m,rows=evaluate(net,test)
        print('test',k,m,flush=True)
        write(out/(k+'-test.json'),dict(summary=m,rows=rows))
