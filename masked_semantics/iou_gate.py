"""Measure exact part contributions and train on marginal per-point IoU gains."""
import csv
import torch
import numpy as np
from metrics import _shape_scores
from .prepare import NUM
from .gate import ROOT, fit, accept, score, collect, dataset, batch


def counts(labels, mask=None):
    weights = torch.ones_like(labels) if mask is None else mask.long()
    return torch.zeros(len(labels), 50, dtype=torch.long).scatter_add_(1, labels, weights)


def ratio(i, u):
    return torch.where(u > 0, i.double()/u.clamp_min(1), 1.)


def parts(a, y):
    i = counts(a, a == y)
    return i, counts(a)+counts(y)-i


def marginal(data):
    _, r, q, c, y, a, b, _ = data
    i, u = parts(a, y)
    h, j = torch.where(a != b)
    assert torch.equal(h % 320, r) and torch.equal(j, q)
    delta = 0.
    for source, sign in [(a, -1), (b, 1)]:
        label = source[h, j]
        correct = label == y[h, j]
        inter, union = i[h, label], u[h, label]
        delta += ratio(inter+sign*correct, union+sign*(~correct))-ratio(inter, union)
    delta /= torch.tensor(NUM)[c[h]]
    # Independently rescore 128 single edits with the project metric.
    ix = torch.linspace(0, len(h)-1, 128).long()
    t = h[ix]
    args = y[t].numpy(), c[t].numpy()
    edited = a[t].clone()
    edited[torch.arange(len(t)), j[ix]] = b[t, j[ix]]
    check = _shape_scores(edited.numpy(), *args)[0]-_shape_scores(a[t].numpy(), *args)[0]
    np.testing.assert_allclose(delta[ix].numpy(), check, atol=1e-12)
    return delta.float()


def regions(ds, y, a):
    with np.load(ROOT/'hold320.npz') as f:
        ids = f['ids']
    edges = []
    predicted = []
    for block in np.array_split(ids, 40):
        x, _, labels = batch(ds, block, 'cpu')
        xyz = x[:, :3].transpose(1, 2)
        d = torch.cdist(xyz, xyz)
        d.diagonal(dim1=1, dim2=2).fill_(float('inf'))
        k = d.topk(8, largest=False).indices
        start = len(edges)*8
        base = a[start:start+8]
        predicted.append((base[torch.arange(len(block))[:, None, None], k] != base[:, :, None]).any(2))
        assert torch.equal(labels, y[start:start+8])
        edges.append((labels[torch.arange(len(block))[:, None, None], k] != labels[:, :, None]).any(2))
    return torch.cat(edges).repeat(3, 1), torch.cat(predicted).repeat(3, 1)


def diagnose(name, data, decision, edge):
    _, _, _, c, y, a, b, _ = data
    pred = a.clone()
    h, j = torch.where(a != b)
    pred[h[decision], j[decision]] = b[h[decision], j[decision]]
    size = counts(y)
    delta = (ratio(*parts(pred, y))-ratio(*parts(a, y)))/torch.tensor(NUM)[c, None]
    actual = _shape_scores(pred.numpy(), y.numpy(), c.numpy())[0]-_shape_scores(a.numpy(), y.numpy(), c.numpy())[0]
    np.testing.assert_allclose(delta.sum(1).numpy(), actual, atol=1e-12)
    for tag, group in [('absent', size == 0), ('small', (size>0)&(size<=51)), ('large', size>51)]:
        region = group.gather(1, y)
        print(name, tag, float(delta[group].sum()*100/len(c)), 'pp')
        for label, subset in [('boundary', edge), ('inside', ~edge)]:
            m = region & subset
            print(label, int((m & (a!=y) & (pred==y)).sum()), int((m & (a==y) & (pred!=y)).sum()))


def main():
    torch.set_num_threads(3)
    ds = dataset('val')
    def load(name, offset):
        path = ROOT/(name+'_features.pt')
        if not path.exists():
            torch.save(collect(ds, name, offset), path)
        return torch.load(path, weights_only=True, map_location='cpu')
    dev, hold = load('val320', 0), load('hold320', 320)
    z, r, _, _, y, a, b, _ = dev
    idx = torch.where(a != b)
    old = ((b[idx] == y[idx]).float() - (a[idx] == y[idx]).float()+1)/2
    gain = marginal(dev)
    edge, predicted = regions(ds, hold[4], hold[5])
    with (ROOT/'iou_gate.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('split method seed instance_pct fixed broken'.split())
        for name in ['point', 'iou']:
            def train(keep):
                if name == 'point':
                    return fit(z, old, keep)
                w = gain[keep].abs()
                return fit(z, (gain>0).float(), keep, w/w.mean())
            decisions = torch.zeros_like(r, dtype=torch.bool)
            for fold in range(5):
                test = r % 5 == fold
                decisions[test] = accept(train(~test), z[test])
            score(writer, name+'_cv', dev, decisions)
            model = train(torch.ones_like(decisions))
            if name == 'iou':
                torch.save(dict(weights=model[0].state_dict(), mean=model[1], std=model[2]), ROOT/'iou_gate.pt')
            decisions = accept(model, hold[0])
            score(writer, name+'_hold', hold, decisions)
            diagnose(name, hold, decisions, edge)
            if name == 'point':
                limited = decisions & predicted[hold[5] != hold[6]]
                score(writer, 'boundary_hold', hold, limited)
                diagnose('boundary', hold, limited, edge)


if __name__ == '__main__':
    main()
