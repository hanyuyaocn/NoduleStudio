from core import *
import argparse
p=argparse.ArgumentParser()
p.add_argument('--out',default='run')
d=Path(p.parse_args().out)
net=load_model(d/'best.pt').cpu().eval()
layers={}
for k in 'abcdefg':
    block=getattr(net,k)
    for j in [0,3]:
        conv=nn.utils.fusion.fuse_conv_bn_eval(block[j],block[j+1])
        layers[k+str(j)+'W']=conv.weight.detach().numpy()
        layers[k+str(j)+'B']=conv.bias.detach().numpy()
layers['outW']=net.out.weight.detach().numpy()
layers['outB']=net.out.bias.detach().numpy()
np.savez(d/'folded.npz',**layers)
x=torch.rand((3,5,128,128),generator=torch.Generator().manual_seed(74))
with torch.no_grad():
    np.savez(d/'comparison.npz',input=x.numpy(),output=net(x).sigmoid().numpy(),sha=sha(d/'best.pt'))
