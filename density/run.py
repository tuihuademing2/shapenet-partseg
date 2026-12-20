"""Nested support sweep. Frozen CPU inference; run from repository root."""
from pathlib import Path
import time, json, hashlib
import numpy as np
import torch
from data import ShapeNetPart, NAMES
from checkpoint import load_for_inference
from metrics import _shape_scores

ROOT=Path('data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
OUT=Path('runs/density')
SIZES=[1024,2048,512,256,384,768,1536]
PATHS={'XYZ':'baseline_xyz','Normals':'baseline_normals','C42':'conditioned_normals','O42':'local_geometry_normals','O7':'local_geometry_normals_seed7','O2026':'local_geometry_normals_seed2026'}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare(seed):
    ds=ShapeNetPart(ROOT,'test',1024,True,seed,cache=False)
    rows=[]
    for i,(path,c) in enumerate(ds.items):
        raw=np.loadtxt(path,dtype=np.float32,ndmin=2)
        if len(raw)<2048: continue
        from data import normalize,PARTS
        assert np.isfinite(raw).all() and np.isin(raw[:,6],PARTS[NAMES[c]]).all()
        raw[:,:3]=normalize(raw[:,:3]);raw[:,3:6]/=np.maximum(np.linalg.norm(raw[:,3:6],axis=1,keepdims=True),1e-8)
        rng=np.random.default_rng(seed+i)
        anchor=rng.choice(len(raw),1024,replace=False)
        extra=rng.choice(np.setdiff1d(np.arange(len(raw)),anchor),1024,replace=False)
        idx=np.r_[anchor,extra];assert len(np.unique(idx))==2048
        rows.append((i,c,raw[idx,:6].T,raw[idx,6].astype('int64'),idx))
    ids,c,x,y,idx=map(np.stack,zip(*rows))
    assert len(c)==2766 and len(np.unique(c))==16
    np.savez(OUT/f'inputs{seed}.npz',ids=ids,c=c,x=x,y=y,idx=idx)
    print('seed',seed,'counts',np.bincount(c))
    return tuple(torch.from_numpy(t) for t in (x,c,y))


def geometry(x,y):
    p=x.transpose(1,2).contiguous();n=p.shape[1]; b=len(x)
    dist=torch.cdist(p[:,:,:3],p[:,:,:3]);dist.diagonal(dim1=1,dim2=2).fill_(float('inf'))
    idx=dist.topk(max(24,24*n//1024),largest=False,sorted=True).indices
    rows=torch.arange(b)[:,None,None];center=p.unsqueeze(2).expand(-1,-1,idx.size(2),-1)
    rel=p[rows,idx]-center;r=rel[:,:,:,:3].norm(dim=-1,keepdim=True)
    edges=torch.cat([center,rel,r],-1).permute(0,3,1,2).contiguous()
    diff=(y[rows,idx]!=y[:,:,None]).float()
    return edges,r.squeeze(-1),diff


def local(net,x,c,edges,ks):
    # Same edge encoder for both k choices, pool nested prefixes separately.
    feat=net.edge(edges);base=net.local(x);out=[]
    for k in ks:
        h=torch.cat([feat[:,:,:,:j].amax(-1) for j in (k,3*k)],1)
        h=base+net.geometry_fusion(h);g=net.global_net(h);cat=net.category(c)
        a,b=net.film(cat).chunk(2,dim=1); h=h*(1+a[:,:,None])+b[:,:,None]
        logits=net.head(torch.cat([h,torch.cat([g.amax(2),g.mean(2),cat],1)[:,:,None].expand(-1,-1,x.size(2))],1))
        out.append(logits.masked_fill(~net.valid_parts[c].unsqueeze(2),-1e4).argmax(1))
    return out

@torch.inference_mode()
def sweep(n,seed,nets,x,c,y):
    ks=[8] if n==1024 else [8,n//128]
    blocks=[];start=time.monotonic()
    for i in range(0,len(c),6):
        a=x[i:i+6,:,:n].contiguous();b=c[i:i+6];t=y[i:i+6,:n]
        edges,r,diff=geometry(a,t)
        rec={}
        for k in ks:
            for j in (k,3*k):
                rec[f'r{j}']=r[:,:,j-1].numpy(); rec[f'mix{j}']=diff[:,:,:j].mean(2).numpy()
        for key,net in nets.items():
            if key.startswith('O'):
                z=local(net,a,b,edges,ks)
                if i==0:
                    assert torch.equal(z[0],net(a,b).argmax(1)),(n,key)
                rec[key]=z[0].byte().numpy();rec[key+'A']=z[-1].byte().numpy()
            else: rec[key]=net(a[:,:3].contiguous() if key=='XYZ' else a,b).argmax(1).byte().numpy()
        blocks.append(rec)
    path=OUT/f's{seed}_n{n}.npz'
    with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**{k:np.concatenate([row[k] for row in blocks]) for k in blocks[0]})
    path.with_suffix('.tmp').replace(path)
    print(seed,n,round(time.monotonic()-start,1),'seconds')

def main():
    torch.set_num_threads(3);OUT.mkdir(exist_ok=True,parents=True)
    files={k:f'experiments/{v}/best.pt' for k,v in PATHS.items()}
    meta=dict(torch=torch.__version__,numpy=np.__version__,sha={p:sha(p) for p in [__file__,'model.py','data.py',*files.values()]})
    lock=OUT/'manifest.json'
    if lock.exists(): assert json.loads(lock.read_text())==meta
    else: lock.write_text(json.dumps(meta,indent=2))
    nets={k:load_for_inference(v,'cpu')[0] for k,v in files.items()}
    for seed in [42,314]:
        x,c,y=prepare(seed)
        for n in SIZES if seed==42 else [1024,2048,512]:
            if (OUT/f's{seed}_n{n}.npz').exists(): continue
            keys=list(nets) if seed==42 and n in (512,1024,2048) else (['XYZ','Normals','C42','O42'] if seed==42 else ['C42','O42'])
            sweep(n,seed,{k:nets[k] for k in keys},x,c,y)

if __name__=='__main__': main()
