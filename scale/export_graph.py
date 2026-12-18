"""Export using an ONNX environment, without requiring torch."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import onnx,onnxruntime as ort
from onnx import helper as h,numpy_helper as nh,TensorProto as T
p=argparse.ArgumentParser()
p.add_argument('--out',default='run')
data=Path(p.parse_args().out)
w=dict(np.load(data/'folded.npz'))
w['scale']=np.array([1,1,2,2],np.float32)
nodes=[]
def add(op,*inputs,**kwargs):
    name='y'+str(len(nodes))
    nodes.append(h.make_node(op,list(inputs),[name],**kwargs))
    return name
def block(k,x):
    for j in [0,3]:
        key=k+str(j)
        x=add('Conv',x,key+'W',key+'B',pads=[1,1,1,1])
        x=add('Mul',x,add('Sigmoid',x))
    return x
x='ct'
skip=[]
for k in 'abc':
    x=block(k,x)
    skip.append(x)
    x=add('MaxPool',x,kernel_shape=[2,2],strides=[2,2])
x=block('d',x)
for k,s in zip('efg',reversed(skip)):
    x=add('Resize',x,'','scale',mode='nearest',coordinate_transformation_mode='asymmetric',nearest_mode='floor')
    x=block(k,add('Concat',x,s,axis=1))
x=add('Sigmoid',add('Conv',x,'outW','outB'))
def spec(name,channels):
    return h.make_tensor_value_info(name,T.FLOAT,['N',channels,'H','W'])
graph=h.make_graph(nodes,'SliceNet',[spec('ct',5)],[spec(x,1)],[nh.from_array(v,k) for k,v in w.items()])
model=h.make_model(graph,opset_imports=[h.make_opsetid('',17)],ir_version=9)
onnx.checker.check_model(model)
path=data/'SliceNet.onnx'
onnx.save(model,str(path))

ort.disable_telemetry_events()
ref=np.load(data/'comparison.npz')
session=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
diff=float(np.max(np.abs(session.run(None,{'ct':ref['input']})[0][:,0]-ref['output'])))
assert diff<.0002,diff
meta=json.loads((data/'best.json').read_text())
assert meta['sha256']==hashlib.sha256((data/'best.pt').read_bytes()).hexdigest()==str(ref['sha'])
meta.update(volume=meta['cut'],onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),max_error=diff,mode='ordered volume only')
(data/'research.json').write_text(json.dumps(meta,indent=2))
print('verified',diff)
