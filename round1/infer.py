"""CPU inference, shared test inputs, resumable shards and per-point predictions."""
import hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from data import ShapeNetPart
from checkpoint import load_for_inference
from metrics import VALID_PARTS
from dod.inference import Predictor

ROOT = Path('data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
OUT = Path('runs/round1')
BASE = {'XYZ':'baseline_xyz', 'Normals':'baseline_normals'}
for prefix, folder in [('C','conditioned_normals'), ('O','local_geometry_normals')]:
    for seed in (42,7,2026):
        BASE[prefix+str(seed)] = folder + ('' if seed==42 else '_seed'+str(seed))
GROUPS = {'OOO':['O42','O7','O2026'], 'DD':['D42','D2026'], 'DOD':['D42','O7','D2026']}


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path, **arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)


@torch.inference_mode()
def predict(nets, x, c, y):
    pts=x.transpose(1,2).contiguous()
    z={}
    for name,net in nets.items():
        if name.startswith('D'):
            z[name]=net(pts,c).transpose(1,2).contiguous()
        else:
            z[name]=net(x[:,:3].contiguous() if name=='XYZ' else x,c)
    for name,group in GROUPS.items():
        z[name]=torch.logsumexp(torch.stack([z[k].log_softmax(1) for k in group]),0)
    preds={k:v.argmax(1).byte().numpy() for k,v in z.items()}
    assert all(torch.isfinite(v).all() for v in z.values())
    assert all(VALID_PARTS[c.numpy()[:,None],p].all() for p in preds.values())
    dist=torch.cdist(pts[:,:,:3],pts[:,:,:3])
    dist.diagonal(dim1=1,dim2=2).fill_(float('inf'))
    idx=dist.topk(8,largest=False,sorted=True).indices
    boundary=(y[torch.arange(len(y))[:,None,None],idx]!=y[:,:,None]).any(2)
    small=torch.stack([torch.bincount(row,minlength=50)[row]*20<=1024 for row in y])
    return dict(x=x.numpy(),c=c.numpy(),y=y.byte().numpy(),boundary=boundary.numpy(),small=small.numpy(),**preds)


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    sha=digest('data/shapenet_normal.zip')
    assert sha==json.loads(Path('experiments/data_source.json').read_text())['sha256']
    ds=ShapeNetPart(ROOT,'test',1024,True,42,cache=False)
    ids=np.array([p.parent.name+'/'+p.stem for p,_ in ds.items])
    assert len(ds)==len(set(ids))==2874
    bundle=Predictor()
    nets=dict(zip(bundle.names,bundle.members))
    paths={k:v['file'] for k,v in json.loads(Path('dod/model.json').read_text())['members'].items()}
    for name,folder in BASE.items():
        if name not in nets:
            paths[name]='experiments/'+folder+'/best.pt'
            nets[name]=load_for_inference(paths[name],'cpu')[0]
    sources=['round1/infer.py','model.py','data.py','dod/dela.py','dod/dela_ops.py','dod/inference.py','checkpoint.py']
    meta=dict(torch=torch.__version__, numpy=np.__version__,batch=8,threads=3,seed=42,archive=sha,
              files={p:digest(p) for p in [*paths.values(),*sources]},groups=GROUPS)
    record=OUT/'manifest.json'
    if record.exists() and json.loads(record.read_text())!=meta:
        raise ValueError('Incompatible run. Use a fresh output directory.')
    record.write_text(json.dumps(meta,indent=2))
    start=time.monotonic(); chunks=[]
    for i in range(0,len(ds),8):
        path=OUT/f'batch_{i:04}.npz'
        if not path.exists():
            x,c,y=torch.utils.data.default_collate([ds[j] for j in range(i,min(i+8,len(ds)))])
            save(path,ids=ids[i:i+8],**predict(nets,x,c,y))
        with np.load(path,allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids[i:i+8])
            chunks.append(dict(f))
        if i%80==0:
            print(i+len(chunks[-1]['ids']), '/',len(ds), 'elapsed',round(time.monotonic()-start),'s',flush=True)
    save(OUT/'cache.npz',**{k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]})
    print('Complete',len(ids),round(time.monotonic()-start),'s')

if __name__=='__main__':
    main()
