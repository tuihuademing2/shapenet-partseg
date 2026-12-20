"""Fixed, exploratory post-processing only; no tuning. All scores in percent."""
import csv
from pathlib import Path
import numpy as np
import torch
from metrics import _shape_scores
from .probs import OUT


def evaluate():
    torch.set_num_threads(3)
    with np.load('runs/round1/cache.npz') as f:
        x=f['x'].transpose(0,2,1).copy(); y=f['y']; c=f['c']; original=f['DOD'];edge=f['boundary']; small=f['small']
    assert y.shape==(2874,1024)
    results=[]
    for n in (819,922):
        chunks=[];queries=[];near=[];present=[];top2=[]
        for i in range(0,len(y),8):
            sl=slice(i,i+8); pts=torch.from_numpy(x[sl]); prob=torch.from_numpy(np.load(OUT/f'{i:04d}.npy'))
            assert torch.allclose(prob.sum(-1),torch.ones_like(prob[:,:,0]),atol=1e-5)
            conf,base=prob.max(-1)
            assert np.array_equal(base.numpy(),original[sl])
            rank=torch.argsort(conf,dim=-1,descending=True,stable=True)
            a,q=rank[:,:n],rank[:,n:]; row=torch.arange(len(pts))[:,None]
            known=pts[row,a];unknown=pts[row,q];queries.append(q.numpy())
            dist,idx=torch.cdist(unknown[:,:,:3],known[:,:,:3]).topk(8,largest=False)
            batch=row[:,:,None];ids=a[batch,idx]; labels=base[batch,ids]
            qp=prob[row,q]; own=base[row,q]
            cos=(pts[batch,ids][:,:,:,3:]*unknown[:,:,None,3:]).sum(-1).clamp(-1,1)
            w=torch.exp(-4*(1-cos))/(dist+1e-6); w=w/w.sum(-1,keepdim=True)
            soft=(prob[batch,ids]*w.unsqueeze(-1)).sum(2)
            def vote(lab): return torch.zeros_like(qp).scatter_add_(2,lab,w).argmax(-1)
            methods={'DOD':own,'nearest':labels[:,:,0],'geo8':vote(labels),'soft25':(.75*qp+.25*soft).argmax(-1)}
            # Diagnostics only: truth is never used for anchor choice or the four automatic methods above.
            truth=torch.from_numpy(y[sl]).long(); target=truth[row,q]
            methods['oracle_anchor_geo8']=vote(truth[batch,ids])
            near.append((labels==target[:,:,None]).any(-1).numpy())
            present.append((torch.zeros(len(pts),50,dtype=torch.bool).scatter_(1,base[row,a],True)[row,target]).numpy())
            top2.append((qp.topk(2).indices==target[:,:,None]).any(-1).numpy())
            chunks.append({k:v.numpy() for k,v in methods.items()})
        query=np.concatenate(queries); rows=np.arange(len(y))[:,None]; mask=np.zeros_like(y,bool);mask[rows,query]=True
        correct=original==y; wrong=~correct[mask]; qt=y[rows,query]; qw=original[rows,query]!=qt
        def pct(v):return round(100*v.mean(),4)
        meta=dict(anchors=n,anchor_acc=pct(correct[~mask]),error_recall=pct(mask[~correct]),query_boundary=pct(edge[mask]),query_small_recall=pct(mask[small]),query_gt_in_anchors=pct(np.concatenate(present)),query_gt_in_8=pct(np.concatenate(near)),wrong_gt_in_8=pct(np.concatenate(near)[qw]),wrong_gt_in_top2=pct(np.concatenate(top2)[qw]),query_errors=int(wrong.sum()))
        print(meta)
        for k in chunks[0]:
            pred=original.copy();pred[rows,query]=np.concatenate([t[k] for t in chunks]);ok=pred==y
            assert np.array_equal(pred[~mask],original[~mask])
            score=_shape_scores(pred,y,c)[0]
            res=dict(method=k,query_acc=pct(ok[mask]),all_acc=pct(ok),instance=pct(score),macro=pct(np.array([score[c==j].mean() for j in range(16)])),small_acc=pct(ok[small]),fixed=int((ok&~correct).sum()),broken=int((~ok&correct).sum()))
            print(res);results.append(dict(**meta,**res))
    with Path('anchor_study/results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)

if __name__=='__main__': evaluate()
