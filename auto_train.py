"""Train with native-resolution random tiles, including background-only tiles."""
from auto_net import *
import csv,json,random,time,hashlib
torch.set_num_threads(4)
random.seed(74)
np.random.seed(74)
torch.manual_seed(74)
torch.backends.cudnn.benchmark=False
device='cuda' if torch.cuda.is_available() else 'cpu'


class Patient:
    def __init__(self,pid):
        path=Path('.runtime/auto')/pid
        self.ct=np.load(path/'ct.npy',mmap_mode='r')
        self.coords=np.load(path/'ref.npy')
        self.z=np.unique(self.coords[0])
        self.center=np.bincount(self.coords[0]).argmax()
        self.mask=np.zeros_like(self.ct,subok=False)
        self.mask[tuple(self.coords)]=1

    def sample(self,positive,hard=False):
        if hard and self.hard:
            z,y,x=random.choice(self.hard)
            top=min(384,max(0,y-random.randint(23,105)))
            left=min(384,max(0,x-random.randint(23,105)))
        elif positive:
            z=int(random.choice(self.z))
            y,x=self.coords[1:,self.coords[0]==z].mean(1).astype(int)
            top=min(384,max(0,y-random.randint(23,105)))
            left=min(384,max(0,x-random.randint(23,105)))
        else:
            z=random.randrange(len(self.ct))
            top,left=random.randint(5,379),random.randint(5,379)
        index=np.clip(z+np.arange(-2,3),0,len(self.ct)-1)
        if random.random()<.42:
            index[:]=z
        if random.random()<.5:
            index=index[::-1]
        sl=(slice(top,top+128),slice(left,left+128))
        tile=np.concatenate((self.ct[(index,)+sl],self.mask[(slice(z,z+1),)+sl]))
        return np.rot90(tile,random.randrange(4),axes=(1,2))[:,::random.choice([-1,1]),:]


def train(refine=False):
    global WEIGHTS
    rows=list(csv.DictReader(open("split.csv")))
    assert len({r["patient_id"] for r in rows})==len(rows)==32
    trainset=[Patient(r['patient_id']) for r in rows if r['group']=='train']
    val=[Patient(r['patient_id']) for r in rows if r['group']=='val']
    assert len(trainset)==20 and len(val)==5
    if refine:
        from candidates import regions
        net=load(device)
        WEIGHTS=ROOT/'refined'/'best.pt'
        for case in trainset:
            case.hard=[]
            for single in [False,True]:
                prob=probability(net,case.ct,single)
                errors=prob.copy()
                errors[case.mask>0]=0
                for hit in regions(errors)[:60]:
                    case.hard.append((hit['z'],hit['y'],hit['x']))
            print('training distractors',len(case.hard),flush=True)
    else:
        net=SliceNet().to(device)
        nn.init.constant_(net.out.bias,-3)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0007 if refine else .003,weight_decay=.0001)
    steps=900 if refine else 1600
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00012)
    WEIGHTS.parent.mkdir(exist_ok=True)
    stats=dict(params=sum(x.numel() for x in net.parameters()),seed=74,steps=steps,
               split_sha256=hashlib.sha256(Path("split.csv").read_bytes()).hexdigest())
    print(stats,device,flush=True)
    best=-1
    with (WEIGHTS.parent/"history.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["step","loss","val_dice_volume_context","val_dice_single"])
        for step in range(1,steps+1):
            net.train()
            tiles=np.stack([random.choice(trainset).sample(i<(6 if refine else 8),refine and 6<=i<11) for i in range(12)])
            batch=torch.as_tensor(tiles,device=device).float()
            x,y=batch[:,:5]/255,batch[:,5]
            scale=torch.rand((12,1,1,1),device=device)*.22+.89
            x=(x*scale+torch.randn_like(scale)*.03+torch.randn_like(x)*.014).clamp(0,1)
            optimizer.zero_grad(set_to_none=True)
            z=net(x)
            p=z.sigmoid()
            dice=1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
            focal=F.binary_cross_entropy_with_logits(z,y,reduction='none')*(p-y).abs().square()
            loss=dice+10*focal.mean()+.2*(focal*y).sum()/(y.sum()+1)
            loss.backward()
            optimizer.step()
            schedule.step()
            if step%100==0:
                net.eval()
                scores=[]
                for single in (False,True):
                    vals=[]
                    for case in val:
                        ids=np.array([case.center,max(case.center-15,0),min(case.center+15,len(case.ct)-1)])
                        mask=probability(net,case.ct,single,ids)>=.5
                        target=case.mask[ids]
                        vals.append(2*(mask*target).sum()/(mask.sum()+target.sum()))
                    scores.append(float(np.mean(vals)))
                writer.writerow([step,loss.item(),*scores])
                f.flush()
                print(step,round(loss.item(),4),scores,flush=True)
                if np.mean(scores)>best:
                    best=float(np.mean(scores))
                    torch.save(net.state_dict(),WEIGHTS)
                    stats.update(selected_step=step,val_selected_slices=scores,
                                 sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
                    (WEIGHTS.parent/'training.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    import sys
    train('--refine' in sys.argv)

