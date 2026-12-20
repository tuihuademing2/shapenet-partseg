"""Paired CPU fine-tuning pilot. No test split evaluation."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from checkpoint import load_checkpoint
from data import ShapeNetPart
from model import LocalGeometryPartNet
from metrics import Metrics
from .run import ROOT, PATHS, sha

SIZES=(512,1024,2048)
MODES=('fixed','scaled')
BATCH=8
SRC=Path('experiments')/PATHS['O42']/'best.pt'

class Pilot(LocalGeometryPartNet):
    def __init__(self,mode):
        super().__init__(normals=True)
        self.mode=mode

    def encode_local(self,x):
        if self.mode=='fixed' or x.size(2)==1024:
            return super().encode_local(x)
        p=x.transpose(1,2).contiguous()
        small=x.size(2)//128
        with torch.no_grad():
            d=torch.cdist(p[:,:,:3],p[:,:,:3])
            d.diagonal(dim1=1,dim2=2).fill_(float('inf'))
            idx=d.topk(3*small,largest=False,sorted=True).indices
        center=p.unsqueeze(2).expand(-1,-1,3*small,-1)
        rel=p[torch.arange(len(p))[:,None,None],idx]-center
        r=rel[...,:3].norm(dim=-1,keepdim=True)
        z=self.edge(torch.cat([center,rel,r],-1).permute(0,3,1,2).contiguous())
        return self.local(x)+self.geometry_fusion(torch.cat([z[:,:,:,:small].amax(-1),z.amax(-1)],1))


def sample(ds,count,rng):
    # Random order; skip undersized clouds so no batch needs replacement.
    result=[]
    for i in rng.permutation(len(ds)):
        path,cat=ds.items[i]
        if len(path.read_bytes().splitlines())<2048: continue
        result.append(int(i))
        if len(result)==count: return result
    raise ValueError('Not enough eligible clouds')


def batch(ds,indices,n):
    ds.points=n
    return torch.utils.data.default_collate([ds[i] for i in indices])

@torch.inference_mode()
def evaluate(net,val):
    net.eval();rows={}
    for n in SIZES:
        metric=Metrics()
        for x,c,y in val:
            pred=net(x[:,:,:n].contiguous(),c).argmax(1)
            metric.update(pred.numpy(),y[:,:n].numpy(),c.numpy())
        rows[n]=metric.result()
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/density_pilot01'))
    a=parser.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3);np.random.seed(42);torch.manual_seed(42);rng=np.random.default_rng(42)
    train=ShapeNetPart(ROOT,'train',1024,True,42,cache=False)
    val=ShapeNetPart(ROOT,'val',2048,True,42,cache=False)
    tr=sample(train,768,rng);va=sample(val,192,rng)
    assert not {train.items[i][0] for i in tr}&{val.items[i][0] for i in va}
    sizes=rng.permutation(np.repeat(SIZES,len(tr)//(BATCH*3))).tolist()
    meta=dict(init=str(SRC),sha256=sha(SRC),seed=42,batch=BATCH,lr=2e-5,weight_decay=1e-4,bn='frozen running stats',train=tr,val=va,sizes=sizes,torch=torch.__version__)
    (out/'config.json').write_text(json.dumps(meta))
    samples=[batch(val,va[j:j+BATCH],2048) for j in range(0,len(va),BATCH)]
    ck=load_checkpoint(SRC);nets={};opts={};results={}
    def measure(stage):
        results[stage]={}
        for mode,net in nets.items():
            scores=evaluate(net,samples);results[stage][mode]=scores
            print(stage,mode,[round(100*m['instance_miou'],4) for m in scores.values()],flush=True)
        (out/'validation.json').write_text(json.dumps(results,indent=2))
    for mode in MODES:
        net=Pilot(mode);net.load_state_dict(ck['model']);nets[mode]=net
        opts[mode]=torch.optim.AdamW(net.parameters(),lr=meta['lr'],weight_decay=meta['weight_decay'])
    measure('before');assert results['before']['fixed'][1024]==results['before']['scaled'][1024]
    start=time.monotonic()
    for step,n in enumerate(sizes,1):
        x,c,y=batch(train,tr[(step-1)*BATCH:step*BATCH],n)
        row=dict(step=step,points=n)
        for mode,net in nets.items():
            net.train();torch.manual_seed(42000+step)
            for m in net.modules():
                if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
            opt=opts[mode];opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(x,c),y);loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True);opt.step()
            row[mode]=dict(loss=loss.item(),grad_norm=norm.item())
            if step%24==0:
                tmp=out/(mode+'.tmp')
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=step,mode=mode,config={**ck['config'],'density_mode':mode},epoch=0),tmp)
                tmp.replace(out/(mode+'.pt'))
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step%12==0:print(step,'/',len(sizes),round(time.monotonic()-start,1),'s',flush=True)
    for mode in MODES:
        saved=torch.load(out/(mode+'.pt'),map_location='cpu',weights_only=True)
        assert saved['step']==96 and not torch.equal(saved['model']['edge.0.weight'],ck['model']['edge.0.weight'])
        nets[mode].load_state_dict(saved['model'])
    measure('after');assert sha(SRC)==meta['sha256']

if __name__=='__main__':main()
