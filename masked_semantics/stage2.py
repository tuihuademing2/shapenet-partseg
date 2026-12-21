"""Fixed-budget sparse-to-dense comparison with frozen first-stage models."""
import csv
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from model import LocalGeometryPartNet
from metrics import Metrics
from .train_sparse import prepare
from .pilot import Decoder, HERE, OFF

JOBS = {256:5873298, 512:5873297, 768:5876707}


@torch.no_grad()
def build(split, limit):
    _, c, _, x, y, order, k = prepare(split, 768, limit, full=True)
    off = torch.as_tensor(OFF, device=x.device)[c, None]
    local = y-off
    inputs = {}
    net = LocalGeometryPartNet(normals=True).cuda().eval()
    for n, job in JOBS.items():
        path = f'runs/masked_sparse/{job}_{n}/best.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['points'] == n
        net.load_state_dict(ck['model'])
        p = order[:, :n]
        blocks = []
        for ids in torch.arange(len(c), device=x.device).split(32):
            a = x[ids[:, None], p[ids]]
            xyz = a[:, :, :3]
            xyz -= xyz.mean(1, keepdim=True)
            xyz /= xyz.norm(dim=2).amax(1)[:, None, None].clamp_min(1e-8)
            prob = net(a.transpose(1, 2).contiguous(), c[ids]).softmax(1)
            labels = off[ids]+torch.arange(6, device=x.device)
            prob = prob.gather(1, labels.clamp_max(49)[:, :, None].expand(-1,-1,n))
            prob *= (labels<50)[:, :, None]
            blocks.append(prob.transpose(1, 2))
        prob = torch.cat(blocks)
        assert (prob.sum(2)-1).abs().max() < 1e-5
        hard = torch.full_like(y, 6).scatter_(1, p, prob.argmax(2))
        q = torch.where(hard==6)[1].reshape(len(c), 1024-n)
        soft = F.one_hot(hard, 7).float()
        soft[torch.arange(len(c),device=x.device)[:,None],p,:6] = prob
        assert torch.equal(soft.argmax(2),hard)
        inputs[n] = (q, hard, soft)
        print(split, n, 'prior acc', float((hard==local).sum()/(n*len(c))))
    return x, c, local, k, off, inputs


def forward(net, data, ids, n, mode):
    x, c, y, k, off, inputs = data
    q, hard, soft = inputs[n]
    visible = hard[ids]
    if mode == 'truth':
        visible = torch.where(visible==6, 6, y[ids])
    logits = net(x[ids], c[ids], k[ids], visible, q[ids], soft[ids] if mode=='soft' else None)
    return logits, y[ids].gather(1, q[ids])


@torch.no_grad()
def evaluate(net, data, n, mode):
    net.eval()
    x, c, y, k, off, inputs = data
    q, hard, _ = inputs[n]
    metric = Metrics()
    correct = 0
    for ids in torch.arange(len(c), device=x.device).split(64):
        logits, target = forward(net, data, ids, n, 'soft' if mode=='soft' else 'hard')
        post = logits.argmax(2)
        correct += int((post==target).sum())
        pred = hard[ids].scatter(1, q[ids], post)
        metric.update((pred+off[ids]).cpu(), (y[ids]+off[ids]).cpu(), c[ids].cpu())
    m = metric.result()
    return [100*correct/q.numel(), 100*m['accuracy'], 100*m['instance_miou'], 100*m['class_miou']]


def main(out, limit=None):
    assert torch.cuda.device_count()==1
    out.mkdir(parents=True, exist_ok=False)
    val = build('val', limit)
    initial = torch.load(HERE/'semantic.pt', map_location='cpu', weights_only=True)['model']
    net = Decoder(True).cuda()
    net.load_state_dict(initial)
    with (out/'results.csv').open('w', newline='', buffering=1) as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('training points epoch query_acc accuracy instance_miou class_miou'.split())
        def record(label, n, epoch, mode):
            row = [label, n, epoch, *evaluate(net, val, n, mode)]
            writer.writerow(row)
            print(*row)
        for n in JOBS:
            record('frozen', n, 0, 'hard')
        train = build('train', limit)
        epochs = 1 if limit else 5
        for fixed in [768, 512, 256, None]:
            for mode in (['hard','soft','truth'] if fixed else ['hard']):
                torch.manual_seed(42)
                net.load_state_dict(initial)
                opt = torch.optim.AdamW(net.parameters(), lr=.001)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
                label = mode if fixed else 'mixed'
                for epoch in range(1, epochs+1):
                    net.train()
                    for ids in torch.randperm(len(train[0]), device='cuda').split(64):
                        n = fixed or int(torch.randint(1,4,()))*256
                        logits, target = forward(net, train, ids, n, mode)
                        loss = F.cross_entropy(logits.transpose(1,2), target)
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                        opt.step()
                    sched.step()
                    for n in ([fixed] if fixed else JOBS):
                        record(label, n, epoch, mode)
                torch.save(dict(model=net.state_dict(), epoch=epochs, mode=label, points=fixed),
                           out/f'{label}_{fixed or "all"}.pt')


if __name__ == '__main__':
    main(Path(sys.argv[1]), 64 if '--smoke' in sys.argv else None)
