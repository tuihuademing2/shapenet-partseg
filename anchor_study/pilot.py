"""Pilot on the original validation split only. Fixed object split, paired features."""
import csv,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from metrics import _shape_scores
from dod.inference import Predictor
from round1.infer import ROOT
from data import ShapeNetPart
from .probs import OUT

@torch.inference_mode()
def val_data():
    cache=OUT/'val.npz'
    if cache.exists():
        with np.load(cache) as f:return [torch.from_numpy(f[k]) for k in ('x','c','y','p')]
    ds=ShapeNetPart(ROOT,'val',1024,True,42,cache=False);assert len(ds)==1867
    nets=Predictor().members; chunks=[]; start=time.time()
    for i,(x,c,y) in enumerate(torch.utils.data.DataLoader(ds,batch_size=8)):
        pts=x.transpose(1,2).contiguous()
        z=[net(x,c) if j==1 else net(pts,c).transpose(1,2).contiguous() for j,net in enumerate(nets)]
        p=(torch.logsumexp(torch.stack([v.log_softmax(1) for v in z]),0)-np.log(3)).exp().transpose(1,2)
        chunks.append((pts,c,y,p))
        if i%50==0:print(i,round(time.time()-start),flush=True)
    data=[torch.cat(a) for a in zip(*chunks)]
    np.savez(cache,**dict(zip(('x','c','y','p'),[v.numpy() for v in data])))
    return data


def build(x,c,p,n):
    b=len(x); r=torch.arange(b)[:,None];rb=r[:,:,None]
    v,t=p.topk(2);rank=torch.argsort(v[:,:,0],dim=1,descending=True,stable=True);a,q=rank[:,:n],rank[:,n:]
    u=x[r,q];h=x[r,a];dt,ix=torch.cdist(u[:,:,:3],h[:,:,:3]).topk(16,largest=False);ids=a[rb,ix]
    nb=x[rb,ids];cos=(u[:,:,None,3:]*nb[:,:,:,3:]).sum(-1);mask=t[r,q];vs=v[r,q]
    delta=nb[:,:,:,:3]-u[:,:,None,:3]; normal=(u[:,:,None,3:]*delta).sum(-1)/(dt+1e-6)
    g=[u,vs,torch.log((vs[:,:,:1]+1e-6)/(vs[:,:,1:]+1e-6)),nn.functional.one_hot(c,16).float()[:,None].expand(-1,q.size(1),-1)]
    extra=[]
    for k in (4,16):
        for d in [dt,cos,normal.abs()]: g.append(d[:,:,:k].mean(-1,keepdim=True))
        for j in range(2):
            match=(t[rb,ids,0]==mask[:,:,j,None])[:,:,:k].float(); w=torch.exp(-4*(1-cos[:,:,:k]))/(1e-5+dt[:,:,:k]);w=w/w.sum(-1,keepdim=True)
            extra.extend([match.mean(-1,keepdim=True),(w*match).sum(-1,keepdim=True)])
    return q,mask,torch.cat(g+extra,-1),torch.cat(g,-1).size(-1)


def main():
    torch.set_num_threads(3);OUT.mkdir(parents=True,exist_ok=True);x,c,y,p=val_data()
    rng=np.random.default_rng(42);fit=[];hold=[]
    for k in range(16):
        ids=rng.permutation(np.flatnonzero(c.numpy()==k));cut=round(.7*len(ids));fit.extend(ids[:cut]);hold.extend(ids[cut:])
    rows=[]
    for n in (819,922):
        chunks=[build(x[i:i+8],c[i:i+8],p[i:i+8],n) for i in range(0,len(x),8)]
        q,t,F=[torch.cat([a[j] for a in chunks]) for j in range(3)];dim=chunks[0][3]
        target=y.gather(1,q);base=p.argmax(-1)[hold];gt=y[hold];ct=c[hold].numpy();orig=base==gt
        # Fixed binary re-ranking: cases where both candidates are wrong cannot be fixed by switching.
        valid=(t[fit]==target[fit][:,:,None]).any(-1);label=(t[fit][:,:,1]==target[fit]).float()[valid]
        def score(name,seed,pred):
            ok=pred==gt;s=_shape_scores(pred.numpy(),gt.numpy(),ct)[0]
            row=dict(n=n,train=len(fit),hold=len(hold),method=name,seed=seed,query_acc=100*ok.gather(1,q[hold]).double().mean().item(),acc=100*ok.double().mean().item(),instance=100*s.mean(),macro=100*np.mean([s[ct==k].mean() for k in range(16)]),fixed=int((ok&~orig).sum()),broken=int((~ok&orig).sum()));print(row,flush=True);rows.append(row)
        score('DOD',0,base)
        for seed in (42,7,2026):
            for use in (False,True):
                torch.manual_seed(seed);f=F.clone();train=f[fit][valid];test=f[hold];mu=train.mean(0);sd=train.std(0).clamp_min(.0001);train=(train-mu)/sd;test=(test-mu)/sd
                if not use:train[:,dim:]=0;test[:,:,dim:]=0
                net=nn.Sequential(nn.Linear(f.size(-1),48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
                opt=torch.optim.AdamW(net.parameters(),lr=.003)
                for _ in range(10):
                    for ix in torch.randperm(len(train)).split(2048):
                        loss=nn.functional.binary_cross_entropy_with_logits(net(train[ix]).flatten(),label[ix]);opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad():
                    change=net(test).squeeze(-1)>0;new=t[hold].gather(2,change.long()[:,:,None]).squeeze(2)
                    score('anchor' if use else 'no_anchor',seed,base.scatter(1,q[hold],new))
    with Path('anchor_study/pilot.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
