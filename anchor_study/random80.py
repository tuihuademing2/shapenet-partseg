"""Random 80% label context, every point queried once per random partition."""
import csv
from pathlib import Path
import numpy as np
import torch
from metrics import _shape_scores

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    with np.load('runs/round1/cache.npz') as f:
        x=torch.from_numpy(f['x']).transpose(1,2).contiguous(); y=f['y']; base=f['DOD']; edge=f['boundary']; c=f['c']
    methods=['DOD','pred_nearest','pred_geo8','truth_nearest','truth_geo8']
    results=[]
    for seed in [42,7,2026]:
        rng=np.random.default_rng(seed);pred={k:base.copy() for k in methods};hit=np.zeros_like(y);support=np.zeros_like(edge)
        for i in range(0,len(x),12):
            s=slice(i,i+12);pts=x[s];b=len(pts);r=torch.arange(b)[:,None];rr=r[:,:,None]
            pos=torch.from_numpy(rng.random((b,1024)).argsort(1));fold=pos%5
            dist=torch.cdist(pts[:,:,:3],pts[:,:,:3]);dist.masked_fill_(fold[:,:,None]==fold[:,None,:],float('inf'))
            d,idx=dist.topk(8,largest=False);assert (fold[rr,idx]!=fold[:,:,None]).all()
            cosine=(pts[rr,idx,3:]*pts[:,:,None,3:]).sum(-1).clamp(-1,1)
            w=torch.exp(-4*(1-cosine))/(d+1e-6)
            for key,src in [('pred',base),('truth',y)]:
                lab=torch.from_numpy(src[s]).long()[rr,idx];pred[key+'_nearest'][s]=lab[:,:,0].numpy()
                pred[key+'_geo8'][s]=torch.zeros(b,1024,50).scatter_add_(2,lab,w).argmax(2).numpy()
                if key=='pred': support[s]=(lab.numpy()==y[s,:,None]).any(-1)
            hit[s]=fold.numpy()==0
        for k,v in pred.items():
            ok=v==y;score=_shape_scores(v,y,c)[0];orig=base==y
            results.append(dict(seed=seed,method=k,query_acc=100*ok.mean(),boundary_acc=100*ok[edge].mean(),interior_acc=100*ok[~edge].mean(),stitched_instance=100*score.mean(),fixed=int((ok&~orig).sum()),broken=int((~ok&orig).sum()),wrong_supported=100*support[~orig].mean(),first_mask_anchor_acc=100*orig[hit==0].mean(),first_query_error_recall=100*hit[~orig].mean(),first_query_boundary=100*edge[hit==1].mean()))
    with Path('anchor_study/random80.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    for k in methods:
        print(k,{col:round(float(np.mean([v[col] for v in results if v['method']==k])),3) for col in list(results[0])[2:]})
if __name__=='__main__':main()
