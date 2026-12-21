"""Lightweight masked label decoder. Only query indices and input data enter forward()."""
import csv,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .prepare import HERE,CACHE,OFF,NUM


def load(split):
    with np.load(CACHE/(split+'.npz')) as a:
        c=a['c']; y=a['y']-OFF[c,None]
        assert (y>=0).all() and (y<NUM[c,None]).all()
        return tuple(torch.from_numpy(np.ascontiguousarray(v)) for v in [a['x'],c,y,a['knn']])


def masked(labels,q):
    return labels.scatter(1,q,6)   # six legal local IDs at most, 6 is MASK


class Decoder(nn.Module):
    def __init__(self,semantic):
        super().__init__();self.semantic=semantic
        self.register_buffer('legal',torch.arange(6)[None]<torch.tensor(NUM)[:,None])
        self.emb=nn.Embedding(7,8)
        self.point=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.edge=nn.Sequential(nn.Linear(11+8,24),nn.ReLU(),nn.Linear(24,16),nn.ReLU())
        self.score=nn.Linear(16,1)
        self.head=nn.Sequential(nn.Linear(32+32+16+16+16+6,80),nn.ReLU(),nn.Linear(80,48),nn.ReLU(),nn.Linear(48,6))
        self.scale=nn.Parameter(torch.tensor(3.0))

    def forward(self,x,c,knn,visible,q,soft=None):
        r=torch.arange(len(x),device=x.device)[:,None];rr=r[:,:,None];idx=knn[r,q,:getattr(self,"neighbors",12)].long()
        u=x[r,q];v=x[rr,idx];diff=v-u[:,:,None];delta=diff[:,:,:,:3];d=delta.norm(dim=-1,keepdim=True)
        dot=(u[:,:,None,3:]*v[:,:,:,3:]).sum(-1,keepdim=True)
        offset=(u[:,:,None,3:]*delta).sum(-1,keepdim=True)/(d+1e-5)
        tok=visible[rr,idx];valid=tok!=6
        if not self.semantic:tok=torch.where(valid,0,6)
        geo=torch.cat((delta*10,diff[:,:,:,3:],10*d,dot,offset,offset.abs(),valid.unsqueeze(-1).float()),-1)
        if soft is None:
            embedding = self.emb(tok)
        else:
            probs = soft[rr, idx]
            embedding = probs @ self.emb.weight
        h=self.edge(torch.cat((geo,embedding),-1))
        attn=(self.score(h).squeeze(-1)-(d.squeeze(-1)+1e-5).log()).masked_fill(~valid,-1e4).softmax(-1)
        if soft is None:
            votes=x.new_zeros((*q.shape,7)).scatter_add_(2,tok,attn)[:,:,:6]
        else:
            votes = (attn.unsqueeze(-1)*probs[..., :6]).sum(2)
        if not self.semantic:votes=votes*0
        p=self.point(x);cat=F.one_hot(c,16)[:,None].expand(-1,q.size(1),-1).float()
        features=torch.cat((p[r,q],p.amax(1,keepdim=True).expand(-1,q.size(1),-1),cat,h.amax(2),h.mean(2),votes),-1)
        return (self.head(features)+self.scale*votes).masked_fill(~self.legal[c,None],-1e4)


def fit(sem,train,val,epochs=10):
    name='semantic' if sem else 'geometry';torch.manual_seed(42);net=Decoder(sem);opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002);best=-1;hist=[];start=time.time()
    vq=torch.rand(len(val[0]),1024,generator=torch.Generator().manual_seed(123)).argsort(1)[:,:205]
    for epoch in range(1,epochs+1):
        net.train();losses=[]
        for ids in torch.randperm(len(train[0])).split(32):
            x,c,y,k=[t[ids] for t in train];q=torch.rand(len(ids),1024).argsort(1)[:,:205]
            logits=net(x,c,k,masked(y,q),q);loss=F.cross_entropy(logits.transpose(1,2),y.gather(1,q));opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        sched.step();net.eval();correct=0
        with torch.no_grad():
            for ids in torch.arange(len(vq)).split(32):
                x,c,y,k=[t[ids] for t in val];q=vq[ids];pred=net(x,c,k,masked(y,q),q).argmax(2);correct+=int((pred==y.gather(1,q)).sum())
        acc=100*correct/vq.numel();hist.append([name,epoch,np.mean(losses),acc,round(time.time()-start,1)]);print(hist[-1],flush=True)
        if acc>best:
            best=acc;torch.save(dict(model=net.state_dict(),epoch=epoch,semantic=sem),HERE/(name+'.pt'))
    return hist

if __name__=='__main__':
    torch.set_num_threads(3);train=load('train');val=load('val')
    with (HERE/'history.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','epoch','train_ce','val_query_acc','elapsed_s'])
        for sem in [True,False]:w.writerows(fit(sem,train,val));f.flush()
