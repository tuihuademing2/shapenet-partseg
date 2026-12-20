"""CPU queue. Run from repository root with python -u -m masked_semantics.batch."""
import csv
import os
import sys
import time
from datetime import datetime
import numpy as np
import torch
from torch.nn import functional as F
from .train import Decoder, load, masked
from .prepare import HERE, NUM, OFF

OUT = HERE.parent / 'runs/masked_batch01'
RATES = (10,20,40,60,80,90,95,99,100)
SIZES = (4,8,12,16,24,32,64)
COUNT = torch.tensor(NUM)
SMOKE = '--smoke' in sys.argv
if SMOKE:
    OUT = OUT / 'smoke'


def log(*args):
    print(datetime.now().isoformat(timespec='seconds'), *args, flush=True)


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def data(split):
    return tuple(t[:16] if SMOKE else t for t in load(split))


def boundary(y,k):
    return (y[torch.arange(len(y))[:,None,None],k[:,:,:8].long()] != y[:,:,None]).any(2)


def corrupt(y,c,rate,g,edge=None):
    # Prioritize boundary points, then spill over to interior for equal total noise.
    order = torch.rand(y.shape,generator=g)
    if edge is not None:
        order -= edge.float()
    idx = order.argsort(1)[:,:round(1024*rate/100)]
    n = COUNT[c,None]
    delta = 1 + (torch.rand(idx.shape,generator=g)*(n-1)).long()
    return y.scatter(1,idx,(y.gather(1,idx)+delta)%n)


def fit(name,train,val):
    dest = OUT / (name+'.pt')
    if dest.exists():
        return
    log('train',name)
    torch.manual_seed(42)
    net = Decoder(name!='geometry')
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    epochs = 1 if SMOKE else 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    fixed = int(name[5:]) if name.startswith('fixed') else None
    best = -1
    start = time.monotonic()
    for epoch in range(epochs):
        for training,ds in [(True,train),(False,val)]:
            net.train(training)
            g = torch.Generator().manual_seed(1000+epoch if training else 123)
            noise = torch.Generator().manual_seed(2000+epoch if training else 456)
            acc = []
            with torch.set_grad_enabled(training):
                for j,ids in enumerate(torch.randperm(len(ds[0]),generator=g).split(32)):
                    x,c,y,k = [t[ids] for t in ds]
                    rate = fixed or RATES[(j+(epoch if training else 0))%len(RATES)]
                    q = torch.rand(y.shape,generator=g).argsort(1)[:,:round(1024*rate/100)]
                    src = y
                    if name=='noisy':
                        level = (0,1,5,10,20,40)[int(torch.randint(6,(),generator=noise))]
                        src = corrupt(y,c,level,noise,boundary(y,k) if j%2 else None)
                    z = net(x,c,k,masked(src,q),q)
                    target = y.gather(1,q)
                    if training:
                        loss = F.cross_entropy(z.transpose(1,2),target)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    else:
                        acc.append((z.argmax(2)==target).float().mean().item())
        sched.step()
        score = float(np.mean(acc))
        log(name,epoch+1,'val_batch_acc',round(score*100,4),'seconds',round(time.monotonic()-start))
        if score>best:
            best = score
            save(dict(model=net.state_dict(),epoch=epoch+1,score=score),dest.with_suffix('.best'))
    dest.with_suffix('.best').replace(dest)


def model(name):
    net = Decoder(name!='geometry')
    net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True)['model'])
    return net.eval()


@torch.inference_mode()
def evaluate(ds,tag,rate,nets,mode='random',noise=0,pseudo=None,ks=(12,),baselines=False):
    path = OUT/(tag+'.csv')
    if path.exists():
        return
    log('evaluate',tag)
    stats = {}
    g = torch.Generator().manual_seed(42)
    ng = torch.Generator().manual_seed(73)
    for ids in torch.arange(len(ds[0])).split(8):
        x,c,y,k = [t[ids] for t in ds]
        b = len(x)
        row = torch.arange(b)[:,None]
        edge = boundary(y,k)
        rank = torch.rand(y.shape,generator=g)
        if mode=='block':
            center = x[row,rank.argmin(1,keepdim=True),:3]
            rank = (x[:,:,:3]-center).square().sum(2)
        if mode=='boundary':
            rank -= edge.float()
        q = rank.argsort(1)[:,:round(1024*rate/100)]
        valid = torch.ones_like(q,dtype=torch.bool)
        if mode=='part':
            # Select one present part uniformly; padding repeats a hidden point.
            parts = [t.unique() for t in y]
            chosen = torch.stack([p[torch.randint(len(p),(),generator=ng)] for p in parts])
            hidden = y==chosen[:,None]
            n = hidden.sum(1)
            q = (~hidden).int().argsort(1)[:,:int(n.max())]
            valid = torch.arange(q.size(1))[None,:]<n[:,None]
            q = torch.where(valid,q,q[:,:1])
        src = y if pseudo is None else pseudo[ids]
        if noise:
            src = corrupt(y,c,noise,ng,edge if mode=='edge_noise' else None)
        v = masked(src,q)
        assert (v[row,q]==6).all()
        gt = y[row,q]
        e = edge[row,q]
        visible = v!=6
        if max(ks)>24:
            d = torch.cdist(x[:,:,:3],x[:,:,:3])
            d.diagonal(dim1=1,dim2=2).fill_(float('inf'))
            k = d.topk(64,largest=False).indices

        def record(method,pred,valid=valid):
            ok = pred==gt
            orig = src[row,q]==gt
            vals = [valid,valid&ok,valid&e,valid&e&ok,visible,visible&(src!=y)]
            if pseudo is not None:
                vals += [valid&ok&~orig,valid&~ok&orig]
            stats.setdefault(method,np.zeros(8,dtype=np.int64))[:len(vals)] += [int(a.sum()) for a in vals]

        if baselines and rate<100:
            u = x[row,q]
            dist = torch.cdist(u[:,:,:3],x[:,:,:3]).masked_fill(~visible[:,None,:],float('inf'))
            d,idx = dist.topk(8,largest=False)
            lab = v[row[:,:,None],idx]
            # A whole part may leave fewer than eight visible points, even zero.
            finite = d.isfinite()
            assert ((lab!=6)==finite).all()
            lab = lab.masked_fill(~finite,0)
            eligible = valid & finite[:,:,0]
            cosine = (u[:,:,None,3:]*x[row[:,:,None],idx,3:]).sum(-1).clamp(-1,1)
            w = torch.exp(-4*(1-cosine))/(d+1e-6)
            record('nearest',lab[:,:,0],eligible)
            record('geo8',torch.zeros(b,q.size(1),6).scatter_add_(2,lab,w).argmax(2),eligible)
        if pseudo is not None:
            record('DOD',src[row,q])
        for name,net in nets.items():
            for size in ks:
                net.neighbors = size
                record(name+'_k'+str(size),net(x,c,k,v,q).argmax(2))
    def pct(a,b):
        return round(100*a/b,5) if b else ''
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('experiment method masked_pct queries acc boundary_acc interior_acc visible_error_pct fixed broken'.split())
        for method,(n,h,ne,he,nv,err,fix,br) in stats.items():
            writer.writerow([tag,method,pct(len(ds[0])*1024-nv,len(ds[0])*1024),n,pct(h,n),pct(he,ne),pct(h-he,n-ne),pct(err,nv),
                             fix if pseudo is not None else '',br if pseudo is not None else ''])
    tmp.replace(path)
    log('finished',tag)


def main():
    torch.set_num_threads(2 if '--shared' in sys.argv else 3)
    OUT.mkdir(exist_ok=True,parents=True)
    log('start',os.getpid(),OUT)
    train,val = data('train'),data('val')
    for name in ['mixed','geometry']:
        fit(name,train,val)
    pair = {name:model(name) for name in ('mixed','geometry')}
    for r in RATES:
        evaluate(val,'ratio_'+str(r),r,pair,baselines=True)
    for mode in ['block','boundary','part']:
        for r in ([20] if mode=='part' else [20,50,80]):
            evaluate(val,mode+('_'+str(r) if mode!='part' else ''),r,pair,mode,baselines=True)
    fit('noisy',train,val)
    compare = dict(mixed=pair['mixed'],noisy=model('noisy'))
    for mode in ['uniform','edge_noise']:
        for level in (0,1,5,10,20,40):
            evaluate(val,mode+'_'+str(level),20,compare,mode,level,baselines=True)
    test = data('test')
    with np.load(HERE.parent/'runs/round1/cache.npz') as archive:
        assert np.array_equal(archive['y'][:len(test[0])],test[2].numpy()+OFF[test[1].numpy(),None])
        pseudo = torch.tensor(archive['DOD'][:len(test[0])].astype('int64')-OFF[test[1].numpy(),None])
    evaluate(test,'test_DOD',20,compare,pseudo=pseudo,baselines=True)
    del test
    for r in (20,40,60,80,90,95):
        evaluate(val,'scale_'+str(r),r,{'mixed':pair['mixed']},ks=SIZES)
    for r in RATES:
        name = 'fixed'+str(r)
        fit(name,train,val)
        evaluate(val,name,r,{name:model(name)})
    log('COMPLETE')


if __name__=='__main__':
    main()
