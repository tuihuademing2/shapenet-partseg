"""Fine-tune O7 on fixed FPS subsets, then evaluate with the frozen decoder."""
import argparse
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from model import LocalGeometryPartNet
from metrics import Metrics
from .pilot import dataset, batch, OFF, Decoder, HERE
from .spatial import fps


def prepare(split, n, limit, full=False):
    ds = dataset(split)
    size = min(limit or len(ds), len(ds))
    gen = torch.Generator().manual_seed(42)
    blocks = []
    for start in range(0, size, 16):
        x, c, y = batch(ds, range(start, min(start+16, size)), 'cpu')
        x = x.transpose(1, 2).contiguous()
        d = torch.cdist(x[:, :, :3], x[:, :, :3])
        d.diagonal(dim1=1, dim2=2).fill_(torch.inf)
        first = torch.rand(y.shape, generator=gen).argsort(1)[:, 0]
        p = fps(d, first, n)
        r = torch.arange(len(c))[:, None]
        sparse = x[r, p]
        xyz = sparse[:, :, :3]
        xyz -= xyz.mean(1, keepdim=True)
        xyz /= xyz.norm(dim=2).amax(1)[:, None, None].clamp_min(1e-8)
        block = (sparse.transpose(1, 2), c, y[r, p])
        if split == 'val' or full:
            block += (x, y, p, d.topk(12, largest=False).indices)
        blocks.append(block)
        if start % 2048 == 0:
            print(split, start+len(c), size)
    return tuple(torch.cat(v).cuda() for v in zip(*blocks))


@torch.no_grad()
def evaluate(net, data, decoder=None):
    net.eval()
    metric = Metrics()
    for ids in torch.arange(len(data[0]), device='cuda').split(32):
        x, c, y = [t[ids] for t in data[:3]]
        pred = net(x, c).argmax(1)
        if decoder is not None:
            full, y, p, k = [t[ids] for t in data[3:]]
            off = torch.as_tensor(OFF, device='cuda')[c, None]
            visible = torch.full_like(y, 6).scatter_(1, p, pred-off)
            q = torch.where(visible == 6)[1].reshape(len(c), -1)
            post = decoder(full, c, k, visible, q).argmax(2)
            pred = visible.scatter(1, q, post)+off
        metric.update(pred.cpu(), y.cpu(), c.cpu())
    return metric.result()['instance_miou']


def main(args):
    assert torch.cuda.device_count() == 1
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__, args)
    args.out.mkdir(parents=True, exist_ok=False)
    net = LocalGeometryPartNet(normals=True)
    path = 'experiments/local_geometry_normals_seed7/best.pt'
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    net.cuda()
    decoder = Decoder(True)
    decoder.load_state_dict(torch.load(HERE/'semantic.pt', map_location='cpu', weights_only=True)['model'])
    decoder.cuda().eval()
    val = prepare('val', args.points, args.limit)
    best = evaluate(net, val)
    print('initial sparse', best, 'merged', evaluate(net, val, decoder))
    dest = args.out/'best.pt'

    def save(epoch):
        torch.save(dict(model=net.state_dict(), points=args.points, epoch=epoch,
                        sparse_miou=best), args.out/'tmp.pt')
        (args.out/'tmp.pt').replace(dest)

    save(0)
    train = prepare('train', args.points, args.limit)
    opt = torch.optim.AdamW(net.parameters(), lr=.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00002)
    for epoch in range(1, args.epochs+1):
        net.train()
        total = 0.
        for ids in torch.randperm(len(train[0]), device='cuda').split(32):
            x, c, y = [t[ids] for t in train]
            opt.zero_grad()
            loss = cross_entropy(net(x, c), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(c)
        sched.step()
        score = evaluate(net, val)
        print(epoch, 'loss', total/len(train[0]), 'sparse', score)
        if score > best:
            best = score
            save(epoch)
    ck = torch.load(dest, weights_only=True)
    net.load_state_dict(ck['model'])
    print('best_epoch', ck['epoch'], 'sparse', best, 'merged', evaluate(net, val, decoder))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', type=int, choices=[256, 512, 768], required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
