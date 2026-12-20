"""Five-fold label reconstruction, matched masks for all methods, no observed-label credit."""
import csv
import numpy as np
import torch
from .train import Decoder,load,masked
from .prepare import HERE,CACHE,OFF,NUM
from data import NAMES
from metrics import _shape_scores
from dod.compare import paired_interval


def models():
    result={}
    for tag in ('semantic','geometry'):
        ck=torch.load(HERE/(tag+'.pt'),map_location='cpu',weights_only=True)
        net=Decoder(ck['semantic']);net.load_state_dict(ck['model']);result[tag]=net.eval()
        print(tag,ck['epoch'],sum(t.numel() for t in net.parameters()))
    return result


def write(name,rows):
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(3);nets=models();x,c,y,k=load('test');ct=c.numpy();gt=y.numpy()+OFF[ct,None]
    with np.load(HERE.parent/'runs/round1/cache.npz') as f:
        dod=f['DOD'].astype('int64');boundary=f['boundary'];small=f['small']
    pseudo=torch.from_numpy(dod-OFF[ct,None]);rows=[];detail=[];intervals=[]
    for seed in [42,7,2026]:
        ranks=np.random.default_rng(seed).random(y.shape).argsort(1);fold=ranks%5
        pred={name:np.full_like(gt,-1) for name in ['geometry','nearest_GT','geo8_GT','semantic_GT','geo8_DOD','semantic_DOD']}
        for i in range(0,len(x),16):
            sl=slice(i,i+16);b=len(x[sl]);r=torch.arange(b)[:,None];rr=r[:,:,None];a=x[sl];z=torch.from_numpy(fold[sl]);kn=k[sl];cc=c[sl]
            dist=torch.cdist(a[:,:,:3],a[:,:,:3]);dist.masked_fill_(z[:,:,None]==z[:,None,:],float('inf'))
            d,idx=dist.topk(8,largest=False);assert (z[rr,idx]!=z[:,:,None]).all()
            cosine=(a[rr,idx,3:]*a[:,:,None,3:]).sum(-1).clamp(-1,1)
            w=torch.exp(-4*(1-cosine))/(d+1e-6)
            for source,label in [('GT',y[sl]),('DOD',pseudo[sl])]:
                lab=label[rr,idx];pred['geo8_'+source][sl]=torch.zeros(b,1024,6).scatter_add_(2,lab,w).argmax(2).numpy()
                if source=='GT':pred['nearest_GT'][sl]=lab[:,:,0].numpy()
            for j in range(5):
                q=(z==j).nonzero()[:,1].reshape(b,-1);assert q.size(1) in [204,205]
                v=masked(y[sl],q);u=masked(pseudo[sl],q)
                assert (v.gather(1,q)==6).all() and (u.gather(1,q)==6).all()
                if i==0 and j==0:
                    altered=y[sl].clone().scatter_(1,q,99)
                    assert torch.equal(v,masked(altered,q))
                    assert torch.equal(nets['geometry'](a,cc,kn,u,q),nets['geometry'](a,cc,kn,v,q))
                    assert not torch.equal(nets['semantic'](a,cc,kn,v,q),nets['semantic'](a,cc,kn,torch.where(v==6,6,0),q))
                for key,net,visible in [('geometry','geometry',v),('semantic_GT','semantic',v),('semantic_DOD','semantic',u)]:
                    logits=nets[net](a,cc,kn,visible,q);assert torch.isfinite(logits).all()
                    pred[key][sl][np.arange(b)[:,None],q.numpy()]=logits.argmax(2).numpy()
        for key in pred:
            assert (pred[key]>=0).all() and (pred[key]<NUM[ct,None]).all()
            pred[key]+=OFF[ct,None]
        pred['DOD']=dod
        if seed==42: np.savez_compressed(CACHE/'reconstructed.npz',**pred,fold=fold.astype('uint8'))
        scores={}
        for tag,p in pred.items():
            ok=p==gt;score=_shape_scores(p,gt,ct)[0];scores[tag]=score
            means=[score[ct==j].mean() for j in range(16)]
            rows.append(dict(mask_seed=seed,method=tag,accuracy=100*ok.mean(),boundary=100*ok[boundary].mean(),interior=100*ok[~boundary].mean(),small=100*ok[small].mean(),stitched_instance=100*score.mean(),stitched_class=100*np.mean(means)))
            for j,name in enumerate(NAMES):detail.append(dict(mask_seed=seed,method=tag,category=name,objects=int((ct==j).sum()),accuracy=100*ok[ct==j].mean(),iou=100*means[j]))
        for left,right in [('geo8_GT','semantic_GT'),('nearest_GT','semantic_GT'),('DOD','semantic_DOD')]:
            delta=scores[right]-scores[left];ci=paired_interval(delta,ct)
            intervals.append(dict(seed=seed,A=left,B=right,instance_pp=100*delta.mean(),lo=ci[0,0],hi=ci[0,1],corrected=int(((pred[left]!=gt)&(pred[right]==gt)).sum()),broken=int(((pred[left]==gt)&(pred[right]!=gt)).sum())))
        print('mask',seed,'done',flush=True)
    write('by_mask',rows);write('by_category',detail);write('paired',intervals)
    summary=[]
    for tag in pred:
        r=[t for t in rows if t['method']==tag];summary.append(dict(method=tag,**{k:np.mean([item[k] for item in r]) for k in list(r[0])[2:]}));print(summary[-1])
    write('summary',summary)
if __name__=='__main__':main()
