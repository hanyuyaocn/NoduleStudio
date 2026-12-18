"""Local training, full-volume selection and checkpoint recovery."""
from core import *
import time,argparse
parser=argparse.ArgumentParser()
parser.add_argument('--manifest',default='local.csv')
parser.add_argument('--out',default='run')
parser.add_argument('--init')
parser.add_argument('--steps',type=int,default=3000)
parser.add_argument('--batch',type=int,default=16)
parser.add_argument('--every',type=int,default=750)
parser.add_argument('--mine',type=int,default=1500)
parser.add_argument('--resume',action='store_true')
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
if args.smoke:
    args.steps=80;args.mine=40;args.every=80;args.out='smoke'
assert args.batch>=4
random.seed(74);np.random.seed(74);torch.manual_seed(74)
out=Path(args.out)
out.mkdir(exist_ok=True,parents=True)
if (out/'last.pt').exists() and not (args.resume or args.smoke):
    raise RuntimeError('Use --resume or a new --out directory')
keys=split(args.manifest,'train')
val=split(args.manifest,'val')
if args.smoke: keys=keys[:3];val=val[:1]
cases=[Case(k) for k in keys]
pos=[c for c in cases if c.targets]
assert pos
net=load_model(args.init)
aux=nn.Conv2d(12,1,1).to(device)
nn.init.constant_(aux.bias,-3)
lr=.00055 if args.init else .002
opt=torch.optim.AdamW([*net.parameters(),*aux.parameters()],lr=lr,weight_decay=.0001)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00008)
amp=device=='cuda' and torch.cuda.is_bf16_supported()
meta=dict(manifest=sha(args.manifest),warm_start=sha(args.init) if args.init else None,
          cases=len(keys),positive=len(pos),val=len(val),steps=args.steps,batch=args.batch,
          mine=args.mine,every=args.every,seed=74,bf16=amp,lr=lr,torch=str(torch.__version__),
          device=torch.cuda.get_device_name(0) if device=='cuda' else 'cpu')
print(meta,flush=True)
first=0;best=-1;history=[]
if args.resume:
    state=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
    assert meta==state['meta']
    first=state['step'];best=state['best'];history=state['history']
    net.load_state_dict(state['model']);aux.load_state_dict(state['aux'])
    opt.load_state_dict(state['opt']);sched.load_state_dict(state['sched'])
    random.setstate(state['rng']);torch.set_rng_state(state['torch_rng'])
    if device=='cuda': torch.cuda.set_rng_state(state['cuda'])
    for c in cases: c.hard=state['hard'][c.key]
write(out/'run.json',meta)
write(out/'training-cases.json',{c.key:dict(slices=c.n,components=len(c.targets),voxels=int(c.pos.shape[1])) for c in cases})
def loss(logits,y,w):
    p=logits.sigmoid()
    dice=1-(2*(w*p*y).sum()+1)/((w*(p+y)).sum()+1)
    f=F.binary_cross_entropy_with_logits(logits,y,reduction='none')*(p-y).square()
    return dice+10*(f*w).mean()+.2*(f*y).sum()/(y.sum()+1)

start=time.monotonic();elapsed=0.;updates=0
if device=='cuda':torch.cuda.reset_peak_memory_stats()
for step in range(first+1,args.steps+1):
    if step==args.mine+1 and args.mine>0:
        print('Mining training cases only',flush=True)
        for c in cases:
            rec=proposals(predict(net,c),c.truth())
            c.hard=[r['peak'] for r in rec['regions'] if sum(r['overlap'])==0][:50]
        print('Distractors',sum(len(c.hard) for c in cases),flush=True)
        start=time.monotonic()
    net.train()
    b=args.batch
    npatch=int(b*(.5 if step>args.mine else .625))
    tiles=[random.choice(pos).sample('positive') for _ in range(npatch)]
    for i in range(npatch,b):
        tiles.append(random.choice(cases).sample('hard' if step>args.mine and i<int(.875*b) else 'random'))
    a=torch.from_numpy(np.stack(tiles)).to(device).float()
    x=a[:,:5]/255
    q=(b,1,1,1)
    x=(x*(.90+.2*torch.rand(q,device=device))+.025*torch.randn(q,device=device)+torch.randn_like(x)*.012).clamp_(0,1)
    x=x.contiguous(memory_format=torch.channels_last)
    y=(a[:,5]==1).float()
    w=1-.85*(a[:,5]==2).float()
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=amp):
        feats=net(x,features=True)
        z=net.out(feats)[:,0].float()
        center=aux(feats)[:,0].float()
    value=loss(z,y,w)+.20*loss(center,a[:,6],w)
    value.backward()
    torch.nn.utils.clip_grad_norm_([*net.parameters(),*aux.parameters()],5,error_if_nonfinite=True)
    opt.step();sched.step()
    updates+=1
    if step%100==0 or step%args.every==0 or step==args.steps:
        lossval=value.item()
        elapsed+=time.monotonic()-start
        print('update',step,round(lossval,4),'tiles/s',round(updates*b/elapsed,1),flush=True)
        start=time.monotonic()
    if step%args.every==0 or step==args.steps:
        if device=='cuda': trainpeak=torch.cuda.max_memory_allocated()/2**20
        records=assess(net,val)
        result=select(records)
        result.update(step=step,tiles_per_second=updates*b/elapsed,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0)
        print('validation',result,flush=True)
        history.append(result)
        write(out/'history.json',history)
        score=result['f2']+result['dice']-(2 if result['extra_per_scan']>1 else 0)
        if score>best or not (out/'best.pt').exists():
            best=score
            torch.save(net.state_dict(),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
            write(out/'best.json',dict(**result,sha256=sha(out/'best.pt'),manifest=meta['manifest']))
            write(out/'validation.json',records)
        start=time.monotonic()
    if step%500==0 or step%args.every==0 or step==args.steps:
        torch.save(dict(meta=meta,step=step,model=net.state_dict(),aux=aux.state_dict(),opt=opt.state_dict(),
            sched=sched.state_dict(),history=history,best=best,rng=random.getstate(),torch_rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if device=='cuda' else None,hard={c.key:c.hard for c in cases}),out/'last.tmp')
        (out/'last.tmp').replace(out/'last.pt')
