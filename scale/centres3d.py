"""Phase 3: independent volumetric centre proposal model. No online calls."""
from core import *
from time import monotonic
folder=Path('centre_run')
step=np.array([1,4,4])
size=np.array([24,96,96])
def block(a,b,s=1):
    return nn.Sequential(nn.Conv3d(a,b,3,s,1,bias=False),nn.BatchNorm3d(b),nn.SiLU())
class Centre3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(block(1,12,(1,2,2)),block(12,24,(1,2,2)),block(24,24))
        self.b=nn.Sequential(block(24,48,2),block(48,48),block(48,48))
        self.c=nn.Sequential(block(48,72,2),block(72,72))
        self.d=block(120,48)
        self.e=nn.Sequential(block(72,32),block(32,24),nn.Conv3d(24,4,1))
        nn.init.constant_(self.e[-1].bias,-3)
        with torch.no_grad():self.e[-1].bias[1:].zero_()
    def forward(self,x):
        a=self.a(x);b=self.b(a);c=self.c(b)
        d=self.d(torch.cat((b,F.interpolate(c,scale_factor=2)),1))
        return self.e(torch.cat((a,F.interpolate(d,scale_factor=2)),1)).float()
def create():
    return Centre3D().to(device,memory_format=torch.channels_last_3d)
def centres(c):
    return np.array([t.mean(axis=1) for t in c.targets]).reshape(-1,3)
def radius(c):
    return np.array([max(3.,(t.shape[1]*np.prod(c.spacing)*.75/np.pi)**(1/3)) for t in c.targets])
def sample(c,pos):
    if pos:mid=random.choice(c.mid)
    elif c.hard and random.random()<.8:mid=random.choice(c.hard)
    else:mid=np.random.rand(3)*np.array(c.a.shape)
    origin=np.clip((mid-size*np.random.uniform(.24,.76,3)).astype(int),0,c.a.shape-size)
    a=c.a[tuple(slice(i,i+s) for i,s in zip(origin,size))]
    pts=c.mid-origin
    for dim in range(3):
        if random.random()<.5:
            a=np.flip(a,dim);pts[:,dim]=size[dim]-1-pts[:,dim]
    if random.random()<.5:
        a=a.swapaxes(1,2);pts=pts[:,[0,2,1]]
    y=np.zeros((4,24,24,24),np.float32)
    for loc in pts/step:
        idx=np.rint(loc).astype(int)
        if np.all((idx>=0)&(idx<24)):y[(slice(None),*idx)]=[1,*(loc-idx)]
    return a,y
amp=device=='cuda' and torch.cuda.is_bf16_supported()
@torch.inference_mode()
def find(net,c):
    net.eval()
    scores=[]
    # 16 real slices of context on either side, tiled in depth.
    for z in range(0,c.n,48):
        idx=np.clip(np.arange(z-16,z+64),0,c.n-1)
        a=torch.tensor(c.a[idx],device=device,dtype=torch.float32)[None,None]/255
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=amp):
            v=net(a)
        scores.append(v[0,:,16:16+min(c.n-z,48)])
    z=torch.cat(scores,1)
    p=z[0].sigmoid()
    p=p*(p==F.max_pool3d(p[None],3,1,1)[0])
    score,idx=p.flatten().topk(128)
    coords=torch.stack(torch.unravel_index(idx,p.shape),1)
    offsets=z[1:,coords[:,0],coords[:,1],coords[:,2]].T.clamp(-.5,.5)
    pts=(coords+offsets).cpu().numpy()*step
    found=[]
    for s,pt in zip(score.tolist(),pts):
        if s<.01 or len(found)>=32:break
        pt=np.clip(pt,0,np.asarray(c.a.shape)-1)
        if all(np.linalg.norm((pt-u)*c.spacing[::-1])>=6 for _,u in found):
            found.append((s,pt.tolist()))
    return found
def match(c,points):
    pts=np.array(points).reshape(-1,3)
    dist=np.linalg.norm((pts[:,None]-centres(c)[None])*c.spacing[::-1],axis=2)
    ok=dist<=radius(c)[None]
    i,j=linear_sum_assignment(-ok.astype(int))
    return sorted(int(k) for k in j[ok[i,j]])
def eval_centres(cases,all_hits,cut):
    records=[]
    for c in cases:
        pts=[p for s,p in all_hits[c.key] if s>=cut]
        matched=match(c,pts)
        records.append(dict(case=c.key,ref=len(c.targets),matches=matched,extra=len(pts)-len(matched)))
    total=sum(r['ref'] for r in records)
    hits=sum(len(r['matches']) for r in records)
    extra=sum(r['extra'] for r in records)
    return dict(cut=cut,targets=total,hits=hits,extra=extra,f2=5*hits/max(1,4*total+hits+extra),scans=records)
def train(fold=None):
    if fold is not None:
        assert fold in (0,1,2)
        out=Path('review4')
        out.mkdir(exist_ok=True)
        path=out/f'fold{fold}.json'
        if path.exists():raise FileExistsError(path)
    else:
        return _fit()
    return _fit(fold,path)

def _fit(fold=None,path=None):
    folder.mkdir(exist_ok=True)
    if fold is None and (folder/'locked.json').exists():raise RuntimeError('Preserve locked run before training')
    torch.manual_seed(917);random.seed(917);np.random.seed(917)
    keys=split('local.csv','train')
    held=[] if fold is None else keys[fold::3]
    train=[Case(k) for k in keys if k not in held]
    for c in train:c.mid=centres(c)
    pos=[c for c in train if len(c.mid)]
    val=[Case(k) for k in split('local.csv','val')] if fold is None else []
    net=create();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    steps=1800 if fold is None else 900
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    best=-1;history=[];start=monotonic()
    print('cases',len(train),len(pos),'parameters',sum(p.numel() for p in net.parameters()),flush=True)
    for t in range(1,steps+1):
        if t==steps//2+1:
            print('mining training volumes',flush=True)
            for c in train:
                c.hard=[p for _,p in find(net,c) if np.all(np.linalg.norm((c.mid-p)*c.spacing[::-1],axis=1)>radius(c)+3)]
            print('distractors',sum(len(c.hard) for c in train),flush=True)
        net.train()
        samples=[sample(random.choice(pos if i<6 else train),i<6) for i in range(10)]
        a,b=zip(*samples)
        x=torch.tensor(np.stack(a),device=device).float()[:,None]/255
        x=(x*(.92+.16*torch.rand((10,1,1,1,1),device=device))+.012*torch.randn_like(x)).clamp(0,1)
        y=torch.tensor(np.stack(b),device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=amp):
            z=net(x)
        target=y[:,0];logits=z[:,0];p=logits.sigmoid()
        mask=target>0
        near=F.max_pool3d(target[:,None],3,1,1)[:,0]
        neg=(1-target)*(1-.9*near)*p.square()*F.softplus(logits)
        positive=target*(1-p).square()*F.softplus(-logits)
        loss=(positive.sum()+.2*neg.sum()+.8*(target[:,None]*(z[:,1:]-y[:,1:]).abs()).sum())/target.sum().clamp_min(1)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step();sched.step()
        if t%100==0:print(t,float(loss.detach()),round(monotonic()-start,1),flush=True)
        if fold is None and t%450==0:
            result={c.key:find(net,c) for c in val}
            candidates=[eval_centres(val,result,k/100) for k in range(1,101)]
            m=max((r for r in candidates if r['extra']<=20),key=lambda r:(r['f2'],r['hits'],-r['extra']))
            item=dict(step=t,**{k:v for k,v in m.items() if k!='scans'})
            history.append(item);write(folder/'history.json',history);print(item,flush=True)
            if m['f2']>best:
                best=m['f2']
                torch.save(net.state_dict(),folder/'best.pt')
                write(folder/'validation.json',dict(step=t,**m))
    if fold is not None:
        write(path,dict(train=[c.key for c in train],held={k:find(net,Case(k)) for k in held},split=sha('local.csv')))
        return
    write(folder/'locked.json',dict(**json.loads((folder/'validation.json').read_text()),sha256=sha(folder/'best.pt'),split=sha('local.csv')))
if __name__=='__main__':train()
