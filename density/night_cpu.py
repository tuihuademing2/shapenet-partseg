"""CPU-only validation sweep and learned multiscale prediction fusion."""
import argparse, csv, ctypes, json, os, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import ShapeNetPart
from checkpoint import load_for_inference
from metrics import _shape_scores
from .run import ROOT, PATHS, sha

SMALL = False
B = 4
MODES = ['uniform','split','gradient','patch']
BETAS = [0,.25,.5,.75,1,1.25]


def log(*args):
    print(time.strftime('%m-%d %H:%M:%S'), *args, flush=True)


def power():
    if os.name == 'nt' and not SMALL:
        kernel = ctypes.windll.kernel32
        state = ctypes.create_string_buffer(12)
        ac = kernel.GetSystemPowerStatus(state) and state.raw[0] == 1
        if not kernel.SetThreadExecutionState(0x80000000 | int(ac)):
            log('Power request unavailable')
        return bool(ac)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf8')
    tmp.replace(path)


def eligible(ds, limit=None):
    ids = []
    for i in np.random.default_rng(913).permutation(len(ds)):
        if len(ds.items[i][0].read_bytes().splitlines()) >= 2048:
            ids.append(int(i))
            if limit and len(ids) == limit:
                break
    return ids


def inputs(ds, ids, n, mode):
    # Always preserve first 256 queries; only resample the remaining context.
    x,c,y = torch.utils.data.default_collate([ds[i] for i in ids])
    if mode == 'uniform':
        return x[:,:,:n].contiguous(), c, y[:,:n]
    assert n == 1024
    t = x[:,0,256:]
    if mode == 'split':
        w = torch.where(t > t.median(1,keepdim=True).values, 1., .04)
    elif mode == 'gradient':
        w = (4*t).exp()
    else:
        w = .005 + (x[:,:3,256:] - x[:,:3,:1]).norm(dim=1).square().div(-.12).exp()
    idx = torch.stack([torch.multinomial(v,n-256,generator=torch.Generator().manual_seed(91+i))
                       for v,i in zip(w,ids)]) + 256
    idx = torch.cat([torch.arange(256).expand(len(ids),-1),idx],1)
    assert (idx.sort(1).values.diff(dim=1)>0).all()
    return x.gather(2,idx[:,None].expand(-1,6,-1)),c,y.gather(1,idx)


def geometry(x,k):
    p=x.transpose(1,2).contiguous()
    d=torch.cdist(p[:,:,:3],p[:,:,:3])
    d.diagonal(dim1=1,dim2=2).fill_(float('inf'))
    idx=d.topk(k,largest=False,sorted=True).indices
    a=p.unsqueeze(2).expand(-1,-1,k,-1)
    rel=p[torch.arange(len(p))[:,None,None],idx]-a
    r=rel[...,:3].norm(dim=-1)
    rough=rel[:,:,:8,3:].norm(dim=-1).mean(-1)
    return torch.cat([a,rel,r[...,None]],-1).permute(0,3,1,2).contiguous(),r,rough,idx


def predict(net,x,c,edges):
    # Pool nested neighborhoods from a shared edge encoding.
    z=net.edge(edges)
    base=net.local(x)
    cat=net.category(c)
    gamma,bias=net.film(cat).chunk(2,1)
    def run(pair, stride=False):
        pools=[]
        for k in pair:
            if isinstance(k,int):
                pool=z[:,:,:,:k:2 if stride else 1].amax(-1)
            else:
                mask=torch.arange(z.size(-1)) >= k[...,None]
                pool=z.masked_fill(mask[:,None],-torch.inf).amax(-1)
            pools.append(pool)
        h=base+net.geometry_fusion(torch.cat(pools,1))
        g=net.global_net(h)
        h=h*(1+gamma[:,:,None])+bias[:,:,None]
        ctx=torch.cat([g.amax(2),g.mean(2),cat],1)
        out=net.head(torch.cat([h,ctx[:,:,None].expand(-1,-1,x.size(2))],1))
        return out.masked_fill(~net.valid_parts[c].unsqueeze(2),-1e4)
    return run


def calibrate(ds,ids):
    radii=[]
    for start in range(0,len(ids),B):
        x,_,_=inputs(ds,ids[start:start+B],1024,'uniform')
        radii.append(geometry(x,24)[1][:,:,[7,23]])
    return torch.cat(radii).mean((0,1))


def strategies(n,r,rough,ref):
    yield 'fixed',(8,24),False
    if n!=1024:
        for beta in BETAS[1:]:
            yield f'beta{beta}',tuple(round(k*(n/1024)**beta) for k in (8,24)),False
    if n==2048:
        yield 'dilated',(16,48),True
    # Fixed physical radii with a minimum and maximum neighbor count.
    yield 'ball',tuple((r<=v).sum(-1).clamp(2,r.size(-1)) for v in ref),False
    ratio=(ref[0]/r[...,7].clamp_min(1e-5)).clamp(.5,2)
    for name,factor in [('local',ratio),('geometry',ratio*(1-.35*rough.clamp(0,1)))]:
        yield name,tuple((factor*k).round().long() for k in (8,24)),False


@torch.no_grad()
def sweep(net,ds,ids,n,mode,ref):
    x,c,y=inputs(ds,ids,n,mode)
    edges,r,rough,idx=geometry(x,58 if n==2048 else 48)
    run=predict(net,x,c,edges)
    # Define region labels once on the same 1024-point reference cloud.
    xr,_,yr=inputs(ds,ids,1024,'uniform')
    nbr=geometry(xr,8)[3]
    edge=(yr[torch.arange(len(ids))[:,None,None],nbr]!=yr[:,:,None]).any(-1)
    small=nn.functional.one_hot(yr,50).sum(1).gather(1,yr)<=51
    rows=[]
    for name,pair,stride in strategies(n,r,rough,ref):
        pred=run(pair,stride).argmax(1)
        if SMALL and name=='fixed':
            assert torch.equal(net(x,c).argmax(1),pred)
        outer=pair[1]
        radius=r[...,outer-1-int(stride)] if isinstance(outer,int) else r.gather(-1,(outer-1)[...,None]).squeeze(-1)
        for q in ([256] if mode!='uniform' else [v for v in (256,512,1024) if v<=n]):
            ok=pred[:,:q]==y[:,:q]
            score=_shape_scores(pred[:,:q].numpy(),y[:,:q].numpy(),c.numpy())[0]
            values=[score,ok.sum(1),radius[:,:q].mean(1)]
            for mask in (edge[:,:q],~edge[:,:q],small[:,:q]):
                values.extend([(mask&ok).sum(1),mask.sum(1)])
            for i,row in enumerate(np.stack(values,1)):
                rows.append([ids[i],int(c[i]),q,name,*row.tolist()])
    return rows

@torch.no_grad()
def features(net,ds,ids,n,mode):
    np.random.seed(42+ids[0])
    x,c,y=inputs(ds,ids,n,mode)
    edges,r,rough,_=geometry(x,48)
    run=predict(net,x,c,edges)
    probs=torch.stack([run((k,3*k))[:,:,:256].transpose(1,2).softmax(-1) for k in (4,8,16)],2)
    p=probs[:,:,1]
    margin=p.topk(2).values.diff(dim=-1).squeeze(-1).neg()
    entropy=-(p*p.clamp_min(1e-8).log()).sum(-1)
    feat=torch.stack([r[:,:256,7]*10,r[:,:256,23]*5,rough[:,:256],margin,entropy],-1)
    return feat,probs,y[:,:256],c


def train_gate(net,train,ids):
    # Density, geometry, and semantic confidence ablations.
    feats=[]; targets=[]
    cases=[(512,'uniform'),(2048,'uniform')]+[(1024,m) for m in MODES]
    for j in range(0,len(ids),B):
        if j%128==0:
            power()
            log('gate training features',j,len(ids))
        f,p,y,_=features(net,train,ids[j:j+B],*cases[(j//B)%len(cases)])
        feats.append(f.flatten(0,1))
        targets.append(p.gather(-1,y[:,:,None,None].expand(-1,-1,3,1)).reshape(-1,3))
    f,t=torch.cat(feats),torch.cat(targets)
    gates={}
    for width in (2,3,5):
        torch.manual_seed(42)
        g=nn.Sequential(nn.Linear(width,24),nn.ReLU(),nn.Linear(24,3),nn.Softmax(-1))
        opt=torch.optim.AdamW(g.parameters(),lr=.003)
        for epoch in range(2 if SMALL else 12):
            for idx in torch.randperm(len(t)).split(1024):
                loss=-(g(f[idx,:width])*t[idx]).sum(1).clamp_min(1e-9).log().mean()
                assert torch.isfinite(loss)
                opt.zero_grad()
                loss.backward()
                opt.step()
        gates[width]=g.eval()
    return gates


@torch.no_grad()
def gate_eval(net,ds,ids,n,mode,gates):
    f,p,y,c=features(net,ds,ids,n,mode)
    outputs={'fixed':p[:,:,1],'equal':p.mean(2)}
    for width,g in gates.items():
        outputs['gate'+str(width)]=(g(f[:,:,:width])[...,None]*p).sum(2)
    rows=[]
    for name,prob in outputs.items():
        assert torch.isfinite(prob).all()
        pred=prob.argmax(-1)
        scores=_shape_scores(pred.numpy(),y.numpy(),c.numpy())[0]
        rows.extend([[i,int(cat),256,name,float(score),int(count)] for i,cat,score,count in
                     zip(ids,c,scores,(pred==y).sum(1))])
    return rows


def report(folder):
    results=[]
    for file in sorted(folder.glob('*.json')):
        rows=json.loads(file.read_text())
        groups={}
        for i,c,q,name,*v in rows:
            groups.setdefault((q,name),[]).append([i,c,*v])
        for (q,name),group in groups.items():
            a=np.array(group)
            base=np.array(groups[q,'fixed'])
            assert np.array_equal(a[:,:2],base[:,:2])
            diff=100*(a[:,2]-base[:,2])
            ci=np.percentile(np.random.default_rng(42).choice(diff,(1000,len(diff))).mean(1),[2.5,97.5])
            macro=np.mean([a[a[:,1]==c,2].mean() for c in np.unique(a[:,1])])
            line=[file.stem,q,name,len(a),100*a[:,2].mean(),100*macro,diff.mean(),*ci,100*a[:,3].mean()/q]
            if a.shape[1]>4:
                line.append(a[:,4].mean())
                for j in (5,7,9):
                    line.append(100*a[:,j].sum()/max(1,a[:,j+1].sum()))
            results.append(line+['']*(14-len(line)))
    dest=folder.parent/'summary.csv'
    with dest.with_suffix('.tmp').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow('job,queries,method,objects,instance_pct,class_pct,delta_pp,lo95,hi95,acc_pct,radius,boundary_pct,interior_pct,small_pct'.split(','))
        w.writerows(results)
    dest.with_suffix('.tmp').replace(dest)


def main():
    global SMALL
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    SMALL=parser.parse_args().smoke
    torch.set_num_threads(3)
    out=Path('runs')/('density_smoke01' if SMALL else 'density_night01')
    folder=out/'objects'
    folder.mkdir(exist_ok=True,parents=True)
    import msvcrt
    lock=(out/'lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    log('START',os.getpid(),torch.__version__,'AC',power())
    train,val=[ShapeNetPart(ROOT,s,2048,True,42,cache=True) for s in ('train','val')]
    tr=eligible(train,24 if SMALL else 1536)
    va=eligible(val,4 if SMALL else None)
    assert not {train.items[i][0] for i in tr}&{val.items[i][0] for i in va}
    ref=calibrate(train,tr[:128])
    files={k:Path('experiments')/PATHS[k]/'best.pt' for k in ('O42','O7','O2026')}
    meta=dict(train=tr,val=va,ref=ref.tolist(),hashes={str(p):sha(p) for p in [__file__,*files.values()]})
    manifest=out/'manifest.json'
    if manifest.exists():
        assert meta==json.loads(manifest.read_text())
    else:
        save(manifest,meta)
    log('validation',len(va),'classes',len(set(val.items[i][1] for i in va)),'radii',ref.tolist())
    nets={k:load_for_inference(p,'cpu')[0] for k,p in files.items()}
    tasks=[(n,'uniform') for n in (512,2048,1024,256,384,768,1536)]+[(1024,m) for m in MODES[1:]]
    jobs=[(k,n,m) for n,m in tasks for k in nets]
    jobs[3:3]=[('gate',n,m) for n,m in tasks if n in (512,1024,2048)]
    gates=None
    errors=[]
    for num,(key,n,mode) in enumerate(jobs,1):
        tag=f'{key}_{n}_{mode}'
        dest=folder/(tag+'.json')
        if dest.exists():
            continue
        try:
            power()
            log(num,len(jobs),tag)
            if key=='gate' and gates is None:
                path=out/'gates.pt'
                if path.exists():
                    gates=torch.load(path,map_location='cpu',weights_only=True)
                    for width,state in gates.items():
                        g=nn.Sequential(nn.Linear(width,24),nn.ReLU(),nn.Linear(24,3),nn.Softmax(-1))
                        g.load_state_dict(state)
                        gates[width]=g.eval()
                else:
                    gates=train_gate(nets['O42'],train,tr)
                    torch.save({w:g.state_dict() for w,g in gates.items()},out/'gates.tmp')
                    (out/'gates.tmp').replace(path)
            part=out/(tag+'.partial')
            rows=json.loads(part.read_text()) if part.exists() else []
            start=len(set(row[0] for row in rows))
            for j in range(start,len(va),B):
                ids=va[j:j+B]
                if key=='gate':
                    rows.extend(gate_eval(nets['O42'],val,ids,n,mode,gates))
                else:
                    rows.extend(sweep(nets[key],val,ids,n,mode,ref))
                if (j+B)%128==0:
                    power()
                    save(part,rows)
                    log(tag,j+B,len(va))
                    if (out/'STOP').exists():
                        log('paused')
                        return
            save(dest,rows)
            part.unlink(missing_ok=True)
            report(folder)
            log('done',tag)
        except Exception:
            traceback.print_exc()
            errors.append(tag)
            if SMALL:
                raise
    report(folder)
    save(out/'finished.json',dict(errors=errors,completed=len(list(folder.glob('*.json')))))
    log('FINISHED',errors)


if __name__=='__main__':
    main()

