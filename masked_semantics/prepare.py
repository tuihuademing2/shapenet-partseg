"""Prepare fixed geometry once. Cached label arrays are never part of the kNN input."""
from pathlib import Path
import numpy as np
import torch
from data import ShapeNetPart, NAMES, PARTS

HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
ROOT=HERE.parent/'data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
OFF=np.array([min(PARTS[k]) for k in NAMES]);NUM=np.array([len(PARTS[k]) for k in NAMES])

def prepare():
    CACHE.mkdir(exist_ok=True);torch.set_num_threads(3);seen=set()
    for split,limit in [('train',4096),('val',512),('test',2874)]:
        ds=ShapeNetPart(ROOT,split,1024,True,42,cache=False)
        # Disable train augmentation and use deterministic sampling, without changing membership.
        ds.split='eval'
        idx=np.arange(len(ds)) if split=='test' else np.sort(np.random.default_rng(51).choice(len(ds),limit,replace=False))
        ids=[ds.items[i][0].parent.name+'/'+ds.items[i][0].stem for i in idx]
        assert len(set(ids))==limit and not seen.intersection(ids);seen.update(ids)
        blocks=[]
        for i in range(0,limit,16):
            x,c,y=torch.utils.data.default_collate([ds[int(j)] for j in idx[i:i+16]])
            xyz=x[:,:3].transpose(1,2).contiguous();d=torch.cdist(xyz,xyz);d.diagonal(dim1=1,dim2=2).fill_(float('inf'))
            knn=d.topk(24,largest=False).indices
            blocks.append((x.transpose(1,2).numpy(),c.numpy(),y.numpy().astype('uint8'),knn.numpy().astype('int16')))
        x,c,y,knn=[np.concatenate(t) for t in zip(*blocks)];assert len(np.unique(c))==16
        if split=='test':
            with np.load(HERE.parent/'runs/round1/cache.npz') as r:
                for a,b in [(ids,r['ids']),(x,r['x'].transpose(0,2,1)),(c,r['c']),(y,r['y'])]:assert np.array_equal(a,b)
        np.savez(CACHE/(split+'.npz'),x=x,c=c,y=y,knn=knn,ids=ids)
        print(split,len(ids),np.bincount(c),flush=True)
if __name__=='__main__':prepare()
