"""Matched residual decoders with dense geometry and optional sparse context."""
import csv
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from model import LocalGeometryPartNet
from metrics import Metrics
from .stage2 import JOBS, OFF

MODES = ['dense', 'prob', 'feature']
SEEDS = [42, 7, 2026]


def encoder(path):
    model = LocalGeometryPartNet(normals=True)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    return model.cuda().eval()


@torch.no_grad()
def build(path, n, dense, sparse):
    x, c, y, order, k = torch.load(path, map_location='cpu', weights_only=True)
    saved = []
    for ids in torch.arange(len(c)).split(32):
        pts, cat, gt, p, knn = [v[ids].cuda() for v in (x,c,y,order,k)]
        p = p[:, :n].long()
        gt = gt.long()
        row = torch.arange(len(ids), device='cuda')[:, None]
        off = torch.as_tensor(OFF, device='cuda')[cat, None]
        parts = off + torch.arange(6, device='cuda')
        legal = dense.valid_parts[cat[:,None], parts.clamp_max(49)] & (parts<50)
        sub = pts[row,p]
        xyz = sub[:, :, :3]
        xyz -= xyz.mean(1, keepdim=True)
        xyz /= xyz.norm(dim=2).amax(1)[:,None,None].clamp_min(1e-8)
        captured = []
        def hook(module, inputs, output):
            captured.append(output.transpose(1,2))
        handles = [net.head[-2].register_forward_hook(hook) for net in (sparse,dense)]
        prior = sparse(sub.transpose(1,2).contiguous(), cat).transpose(1,2)
        base = dense(pts.transpose(1,2).contiguous(), cat).transpose(1,2)
        for handle in handles:
            handle.remove()
        pred = torch.full_like(gt,-1).scatter_(1,p,prior.argmax(2))
        q = torch.where(pred<0)[1].reshape(len(cat),-1)
        d, j = torch.cdist(pts[row,q][:,:,:3], pts[row,p][:,:,:3]).topk(3, largest=False)
        w = (d+1e-5).reciprocal()
        w = (w/w.sum(2,keepdim=True)).unsqueeze(-1)
        def interpolate(h):
            return (w*h[row[:,:,None],j]).sum(2)
        def select(h):
            return h.gather(2,parts.clamp_max(49)[:,None].expand(-1,h.size(1),-1)).masked_fill(~legal[:,None],-1e4)
        features = torch.cat([captured[1][row,q], interpolate(select(prior).softmax(2))*10,
                              interpolate(captured[0])],2)
        edge = (gt[row[:,:,None],knn.long()[:,:,:8]]!=gt[:,:,None]).any(2)
        saved.append((features.half(), select(base[row,q]), gt[row,q]-off, cat, gt, pred,
                      q, off, edge[row,q]))
    return tuple(torch.cat(v) for v in zip(*saved))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(262,128), nn.LayerNorm(128), nn.GELU(),
                                 nn.Dropout(.15), nn.Linear(128,64), nn.GELU(), nn.Linear(64,6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, base):
        return base+self.net(x.float())


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    metric = Metrics()
    correct = boundary = 0
    for ids in torch.arange(len(data[0]),device='cuda').split(64):
        x, base, y, cat, gt, pred, q, off, edge = [v[ids] for v in data]
        post = net(x, base).argmax(2)
        correct += int((post==y).sum())
        boundary += int(((post==y)&edge).sum())
        metric.update(pred.scatter(1,q,post+off).cpu(),gt.cpu(),cat.cpu())
    m = metric.result()
    return [100*correct/data[2].numel(),100*boundary/max(1,int(data[-1].sum())),
            100*m['instance_miou'],100*m['class_miou']]


def main(root, index, epochs):
    assert torch.cuda.device_count()==1
    n = [256,512,768][index%3]
    mode = MODES[(index//3)%3]
    seed = SEEDS[index//9]
    print(index,n,mode,seed)
    out = root/f'{index:02d}_{n}_{mode}_{seed}'
    out.mkdir(exist_ok=False)
    dense = encoder('experiments/local_geometry_normals_seed7/best.pt')
    sparse = encoder(f'runs/masked_sparse/{JOBS[n]}_{n}/best.pt')
    val, train = [build(root/f'{split}.pt',n,dense,sparse) for split in ('val','train')]
    for data in (train,val):
        data[0][:,:,dict(dense=128,prob=134,feature=262)[mode]:] = 0
        assert torch.isfinite(data[0]).all()
    torch.manual_seed(seed)
    net = Residual().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00002)
    best = -1
    with (out/'metrics.csv').open('w',newline='',buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow('epoch query boundary instance class'.split())
        for epoch in range(epochs+1):
            if epoch:
                net.train()
                for ids in torch.randperm(len(train[0]), device='cuda').split(64):
                    x,base,y = [v[ids] for v in train[:3]]
                    loss = F.cross_entropy(net(x,base).transpose(1,2),y)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                scheduler.step()
            scores = evaluate(net,val)
            print(epoch,*scores)
            writer.writerow([epoch,*scores])
            state = dict(model=net.state_dict(), mode=mode, seed=seed, points=n, epoch=epoch)
            if scores[2]>best:
                best = scores[2]
                torch.save(state,out/'best.pt')
            if epoch==epochs:
                torch.save(state,out/'last.pt')


if __name__=='__main__':
    main(Path('runs/mask_night')/sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
