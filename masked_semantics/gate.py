"""Object-level cross-fitting and locked validation for a pointwise correction gate."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metrics import _shape_scores
from .pilot import dataset, batch, posterior, Decoder, OFF, HERE

ROOT = Path('runs/masked_pilot')
SEEDS = (42, 7, 2026)


def features(x, p, post, k):
    # Only disagreements need a decision. No labels enter this function.
    a, b = p.argmax(2), post.argmax(2)
    r, q = torch.where(a != b)
    j = k[r, q]
    u, v = a[r, q], b[r, q]
    values = [z[r, q, t] for z in (p, post) for t in (u, v)]
    pts = x.transpose(1, 2)
    nbr = pts[r[:, None], j]
    center = pts[r, q, None]
    dist = (nbr[:, :, :3] - center[:, :, :3]).norm(dim=2)
    dot = (nbr[:, :, 3:] * center[:, :, 3:]).sum(2)
    values.extend([dist.mean(1), dot.mean(1)])
    for label in (u, v):
        support = a[r[:, None], j] == label[:, None]
        values.extend([support.float().mean(1), (support*dot).mean(1),
                       p[r[:, None], j, label[:, None]].mean(1)])
    return torch.stack(values, 1), r, q


@torch.no_grad()
def collect(ds, name, offset):
    with np.load(ROOT/f'{name}.npz') as f:
        ids, probs = f['ids'], torch.from_numpy(f['probs'])
    expected = np.random.default_rng(51).permutation(len(ds))[offset:offset+320]
    assert np.array_equal(ids, expected)
    model = Decoder(True)
    model.load_state_dict(torch.load(HERE/'semantic.pt', weights_only=True, map_location='cpu')['model'])
    model.eval()
    rows = []
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed)
        for i in range(0, len(ids), 8):
            x, c, y = batch(ds, ids[i:i+8], 'cpu')
            p = probs[i:i+8]
            post, k = posterior(model, x, c, p, g)
            z, r, q = features(x, p, post, k)
            off = torch.tensor(OFF)[c, None]
            rows.append((z, r+i, q, c, y, p.argmax(2)+off, post.argmax(2)+off,
                         (3*p+post).argmax(2)+off))
    # Row indices are shared across seeds so all views stay in the same fold.
    return tuple(torch.cat(t) for t in zip(*rows))


def fit(z, target, keep, weights=None):
    torch.manual_seed(51)
    x = z[keep]
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-mu)/sd
    net = nn.Sequential(nn.Linear(x.size(1), 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.015)
    for _ in range(100):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x).flatten(), target[keep], weight=weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def accept(model, z):
    net, mu, sd = model
    return net((z-mu)/sd).flatten() > 0


def score(writer, split, data, decisions):
    z, r, q, c, y, a, b, blend = data
    gate = a.clone()
    idx = torch.where(a != b)
    assert torch.equal(idx[0] % 320, r) and torch.equal(idx[1], q)
    gate[idx] = torch.where(decisions, b[idx], a[idx])
    base = _shape_scores(a.numpy(), y.numpy(), c.numpy())[0]
    print(split, 'classes', c.unique().numel())
    for name, pred in [('dod', a), ('blend25', blend), ('gate', gate)]:
        scores = _shape_scores(pred.numpy(), y.numpy(), c.numpy())[0]
        fixed = ((a != y) & (pred == y)).sum(1)
        broken = ((a == y) & (pred != y)).sum(1)
        for i, seed in enumerate(SEEDS):
            s = slice(i*320, (i+1)*320)
            writer.writerow([split, name, seed, scores[s].mean()*100,
                             int(fixed[s].sum()), int(broken[s].sum())])
        delta = (scores-base).reshape(len(SEEDS), 320).mean(0)*100
        boot = np.random.default_rng(51).choice(delta, (5000, 320)).mean(1)
        print(name, scores.mean()*100, delta.mean(), np.quantile(boot, [.025,.975]),
              int(fixed.sum()), int(broken.sum()), flush=True)


def main():
    torch.set_num_threads(3)
    ds = dataset('val')
    dev = collect(ds, 'val320', 0)
    z, r, q, _, y, a, b, _ = dev
    idx = torch.where(a != b)
    target = ((b[idx] == y[idx]).float() - (a[idx] == y[idx]).float()+1)/2
    decisions = torch.zeros(len(r), dtype=torch.bool)
    for fold in range(5):
        test = r % 5 == fold
        decisions[test] = accept(fit(z, target, ~test), z[test])
    model = fit(z, target, torch.ones_like(decisions))
    torch.save(dict(weights=model[0].state_dict(), mean=model[1], std=model[2]), ROOT/'gate.pt')
    with (ROOT/'gate.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('split method seed instance_pct fixed broken'.split())
        score(writer, 'crossfit', dev, decisions)
        hold = collect(ds, 'hold320', 320)
        score(writer, 'holdout', hold, accept(model, hold[0]))


if __name__ == '__main__':
    main()
