"""Offline model and lesion-wise evaluation. No network dependencies."""
import csv, random, json, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'
conn=np.ones((3,3,3),np.uint8)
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

    def forward(self,x,features=False):
        a=self.a(x)
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        d=self.d(F.max_pool2d(c,2))
        for skip,layer in [(c,self.e),(b,self.f),(a,self.g)]:
            d=layer(torch.cat([F.interpolate(d,scale_factor=2),skip],1))
        if features: return d
        return self.out(d)[:,0]

def load_model(weights=None):
    net=SliceNet()
    if weights:
        net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    else: nn.init.constant_(net.out.bias,-3)
    return net.to(device,memory_format=torch.channels_last)

def split(file,group):
    rows=list(csv.DictReader(open(file)))
    assert len({r['case_id'].split('_')[0] for r in rows})==len(rows)
    return [r['case_id'] for r in rows if r['group']==group]

class Case:
    def __init__(self,key):
        self.key=key
        d=Path('cache')/key
        assert (d/'ok').exists(),key
        self.a=np.load(d/'ct.npy',mmap_mode='r')
        with np.load(d/'labels.npz') as z:
            self.pos=z['pos']; self.unc=z['unc']; self.spacing=z['spacing']
        self.n=len(self.a)
        self.hard=[]
        self.targets=[]
        self.planes={}
        for coords,k in [(self.unc,2),(self.pos,1)]:
            for i in np.unique(coords[0]):
                _,y,x=coords[:,coords[0]==i]
                if i not in self.planes: self.planes[i]=np.zeros((512,512),np.uint8)
                self.planes[i][y,x]=k
        # Work on the reference bounding box only for training connected components.
        if self.pos.size:
            lo=self.pos.min(1)
            a=np.zeros(self.pos.max(1)-lo+1,np.uint8)
            a[tuple(self.pos-lo[:,None])]=1
            ids,n=ndi.label(a,conn)
            labels=ids[tuple(self.pos-lo[:,None])]
            for i in range(1,n+1):
                self.targets.append(self.pos[:,labels==i])
    def truth(self):
        y=np.zeros(self.a.shape,bool)
        y[tuple(self.pos)]=True
        return y
    def sample(self,mode):
        if mode=='positive':
            pts=random.choice(self.targets)
            z,y,x=pts[:,random.randrange(pts.shape[1])]
        elif mode=='hard' and self.hard:
            z,y,x=random.choice(self.hard)
        else:
            z=random.randrange(self.n)
            y,x=random.randint(32,479),random.randint(32,479)
        t=max(0,min(384,int(y)-random.randint(25,103)))
        l=max(0,min(384,int(x)-random.randint(25,103)))
        z=int(z)
        ids=np.clip(z+np.arange(-2,3),0,self.n-1)
        if random.random()<.22: ids[:]=z
        if random.random()<.5: ids=ids[::-1]
        a=np.zeros((7,128,128),np.uint8)
        a[:5]=self.a[ids,t:t+128,l:l+128]
        if z in self.planes:
            lab=self.planes[z][t:t+128,l:l+128]
            a[5]=lab
            if (lab==1).any():
                # Auxiliary interior target. Small regions retain a centre.
                labels,num=ndi.label(lab==1)
                for i,sl in enumerate(ndi.find_objects(labels),1):
                    m=labels[sl]==i
                    dist=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
                    a[6][sl][dist>=.60*dist.max()]=1
        return np.rot90(a,random.randrange(4),axes=(1,2))[:,::random.choice([-1,1]),:]

@torch.inference_mode()
def predict(net,case,batch=8):
    net.eval()
    result=np.empty(case.a.shape,np.float32)
    for i in range(0,case.n,batch):
        end=min(i+batch,case.n)
        ids=np.clip(np.arange(i,end)[:,None]+np.arange(-2,3),0,case.n-1)
        x=torch.from_numpy(case.a[ids]).to(device,dtype=torch.float32,memory_format=torch.channels_last)/255
        result[i:end]=net(x).sigmoid().cpu().numpy()
    return result

def proposals(p,gt):
    # 26-connected reference regions are proxies, not confirmed lesion IDs.
    truth,n=ndi.label(gt,conn)
    sizes=np.bincount(truth.ravel())[1:]
    pred,_=ndi.label(p>=.4,conn)
    found=[]
    for k,sl in enumerate(ndi.find_objects(pred),1):
        if sl[0].stop-sl[0].start<2: continue
        m=pred[sl]==k
        size=int(m.sum())
        if size<24: continue
        values=p[sl][m]
        score=float(np.partition(values,-min(50,size))[-50:].mean())
        idx=np.array(np.where(m))[:,values.argmax()]+[s.start for s in sl]
        inter=np.bincount(truth[sl][m],minlength=n+1)[1:]
        found.append(dict(score=score,size=size,peak=idx.tolist(),overlap=inter.tolist()))
    return dict(sizes=sizes.tolist(),regions=sorted(found,key=lambda r:-r['score']))

def metrics(records,threshold):
    rows=[]
    for key,r in records.items():
        sizes=np.array(r['sizes'],int)
        h=[x for x in r['regions'] if x['score']>=threshold]
        a=np.array([x['size'] for x in h],int)
        inter=np.array([x['overlap'] for x in h],int).reshape(len(h),len(sizes))
        iou=inter/(a[:,None]+sizes[None,:]-inter)
        match=iou>=.1
        tp=int(match[linear_sum_assignment(-match.astype(int))].sum())
        dice=float(2*inter.sum()/(sizes.sum()+a.sum())) if len(sizes) else None
        rows.append(dict(case=key,ref=len(sizes),hit=tp,unmatched=len(h)-tp,dice=dice))
    n=sum(r['ref'] for r in rows)
    tp=sum(r['hit'] for r in rows)
    fp=sum(r['unmatched'] for r in rows)
    ds=[r['dice'] for r in rows if r['dice'] is not None]
    return dict(cut=float(threshold),scans=len(rows),positive=len(ds),ref=n,hit=tp,
                sensitivity=tp/max(n,1),unmatched=fp,extra_per_scan=fp/len(rows),
                dice=float(np.mean(ds)) if ds else 0.,f2=5*tp/max(1,4*n+tp+fp)),rows

def select(records):
    options=[metrics(records,t)[0] for t in (.45,.55,.65,.75,.8,.85,.9,.925,.95,.965,.975,.985,.99,.995,.999)]
    feasible=[m for m in options if m['extra_per_scan']<=1.]
    return max(feasible or options,key=lambda m:(m['f2']+m['dice'],m['dice'],-m['unmatched']))

def assess(net,keys):
    data={}
    for key in keys:
        case=Case(key)
        data[key]=proposals(predict(net,case),case.truth())
    return data

def write(path,obj):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
