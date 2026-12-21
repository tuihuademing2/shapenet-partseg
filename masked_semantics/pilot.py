"""Deterministic validation pilot. Cache contains predictions, never target labels."""
import argparse
from pathlib import Path

import numpy as np
import torch

from data import ShapeNetPart
from metrics import Metrics
from .prepare import ROOT, OFF, NUM, HERE
from .train import Decoder, masked


def dataset(split):
    ds = ShapeNetPart(ROOT, split, 1024, True, 42, cache=False)
    ds.split = 'eval'
    return ds


def batch(ds, ids, device):
    x, c, y = torch.utils.data.default_collate([ds[int(i)] for i in ids])
    return x.to(device), c.to(device), y.to(device)


def neighbors(x):
    d = torch.cdist(x[:, :, :3], x[:, :, :3])
    d.diagonal(dim1=1, dim2=2).fill_(float('inf'))
    return d.topk(12, largest=False).indices


@torch.inference_mode()
def cache_predictions(path, count, offset=0):
    from dod.inference import Predictor
    ds = dataset('val')
    ids = np.random.default_rng(51).permutation(len(ds))[offset:offset+count]
    predictor = Predictor()
    blocks = []
    for start in range(0, len(ids), 8):
        x, c, _ = batch(ds, ids[start:start+8], 'cpu')
        pts = x.transpose(1, 2).contiguous()
        logits = [net(x, c) if name == 'O7' else net(pts, c).transpose(1, 2)
                  for name, net in zip(predictor.names, predictor.members)]
        p = torch.stack([z.softmax(1) for z in logits]).mean(0).transpose(1, 2)
        if start == 0:
            assert torch.equal(p.argmax(2), predictor(x, c))
        parts = torch.arange(6)[None, :] + torch.tensor(OFF)[c, None]
        local = p.gather(2, parts.clamp_max(49)[:, None].expand(-1, 1024, -1))
        local *= (torch.arange(6) < torch.tensor(NUM)[c, None])[:, None]
        assert torch.allclose(local.sum(2), torch.ones_like(local[:, :, 0]), atol=1e-5)
        blocks.append(local)
        if start % 80 == 0:
            print(start, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez(f, ids=ids, probs=torch.cat(blocks).numpy())


@torch.inference_mode()
def posterior(net, x, c, p, generator):
    base = p.argmax(2)
    x = x.transpose(1, 2).contiguous()
    k = neighbors(x)
    order = torch.rand(base.shape, generator=generator).argsort(1).to(c.device)
    post = torch.empty_like(p)
    row = torch.arange(len(c), device=c.device)[:, None]
    for q in order.tensor_split(5, dim=1):
        post[row, q] = net(x, c, k, masked(base, q), q).softmax(2)
    assert torch.isfinite(post).all()
    return post, k


@torch.inference_mode()
def compare(net, x, c, p, generator):
    post, _ = posterior(net, x, c, p, generator)
    base = p.argmax(2)
    hard = post.argmax(2)
    return dict(dod=base, mask=hard,
                selective=torch.where(p.amax(2) < .6, hard, base),
                blend25=(3*p + post).argmax(2),
                blend50=(p + post).argmax(2))


def evaluate(path, checkpoint, seed):
    ds = dataset('val')
    net = Decoder(True)
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
    net.eval()
    with np.load(path) as archive:
        ids, probs = archive['ids'], torch.from_numpy(archive['probs'])
    generator = torch.Generator().manual_seed(seed)
    scores, changes = {}, {}
    for i in range(0, len(ids), 8):
        x, c, y = batch(ds, ids[i:i+8], 'cpu')
        predictions = compare(net, x, c, probs[i:i+8], generator)
        off = torch.tensor(OFF)[c, None]
        right = predictions['dod'] + off == y
        for name, local in predictions.items():
            pred = local + off
            scores.setdefault(name, Metrics()).update(pred, y, c)
            changes.setdefault(name, np.zeros(2, dtype=int))[:] += [
                int((~right & (pred == y)).sum()), int((right & (pred != y)).sum())]
    for name, metric in scores.items():
        s = metric.result()
        print(seed, name, s['instance_count'], s['class_count'],
              *(round(100*s[key], 5) for key in ('instance_miou', 'class_miou', 'accuracy')),
              *changes[name])


if __name__ == '__main__':
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--count', type=int, default=320)
    parser.add_argument('--checkpoint', type=Path, default=HERE/'semantic.pt')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 7, 2026])
    args = parser.parse_args()
    path = Path(f'runs/masked_pilot/val{args.count}.npz')
    if args.cache:
        cache_predictions(path, args.count)
    else:
        for seed in args.seeds:
            evaluate(path, args.checkpoint, seed)
