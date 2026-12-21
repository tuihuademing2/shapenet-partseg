import csv,hashlib,json,time
from pathlib import Path
import torch,numpy as np
from checkpoint import load_for_inference
from data import ShapeNetPart
from metrics import _shape_scores
from dod.dela import DeLA
from model import LocalGeometryPartNet
from density.run import ROOT
out=Path('runs/dod_e4')
out.mkdir(exist_ok=True,parents=True)
ds=ShapeNetPart(ROOT,'test',1024,True,42,cache=False)
ref=list(csv.DictReader(open('round1/results/objects.csv',encoding='utf-8-sig')))
assert len(ref)==len(ds)==2874
assert all(row['id']==p.parent.name+'/'+p.stem for row,(p,c) in zip(ref,ds.items))
nets={}
for k,v in json.load(open('dod/model.json'))['members'].items():
 p=Path(v['file'])
 assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']
 m=DeLA() if k.startswith('D') else LocalGeometryPartNet(True)
 state=torch.load(p,map_location='cpu',weights_only=True)
 m.load_state_dict(state if k.startswith('D') else state['model'])
 nets[k]=m.eval()
for seed in [7,42,2026]:
 nets[f'E4_{seed}']=load_for_inference(f'runs/density_train/E4_s{seed}/best.pt','cpu')[0]
def pool(*args):
 return torch.logsumexp(torch.stack(args),0)
start=time.time()
with torch.inference_mode(),open(out/'objects.csv','w') as f:
 w=csv.writer(f)
 for i,(x,c,y) in enumerate(torch.utils.data.DataLoader(ds,batch_size=8,num_workers=0)):
  pts=x.transpose(1,2).contiguous()
  z={k:(m(pts,c).transpose(1,2).contiguous() if k.startswith('D') else m(x,c)).log_softmax(1) for k,m in nets.items()}
  z['DOD']=pool(z['D42'],z['O7'],z['D2026'])
  z['replace7']=pool(z['D42'],z['E4_7'],z['D2026'])
  z['E4avg']=pool(*(z[f'E4_{s}'] for s in [7,42,2026]))
  if not i:w.writerow(['cat',*z,*[k+'_correct' for k in z]])
  a=[v.argmax(1).numpy() for v in z.values()]
  w.writerows(zip(c.numpy(),*[_shape_scores(p,y.numpy(),c.numpy())[0] for p in a],*[(p==y.numpy()).sum(1) for p in a]))
  if i%20==0:print(i,time.time()-start,flush=True);f.flush()
