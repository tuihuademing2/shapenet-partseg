"""Oracle sparse priors, evaluated only on unseen labels in the validation split."""
import csv
from pathlib import Path

import torch
from .pilot import batch, dataset, Decoder, HERE, OFF


def fps(d, initial, count=512):
    rows = torch.arange(len(d))
    nearest = torch.full_like(d[:, 0], torch.inf)
    order = []
    choice = initial
    for _ in range(count):
        order.append(choice)
        nearest = torch.minimum(nearest, d[rows, choice])
        nearest[rows, choice] = -1
        choice = nearest.argmax(1)
    return torch.stack(order, 1)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    ds = dataset('val')
    models = {}
    for name in ['geometry', 'semantic']:
        model = Decoder(name == 'semantic')
        model.load_state_dict(torch.load(HERE/(name+'.pt'), map_location='cpu', weights_only=True)['model'])
        models[name] = model.eval()
    out = Path('runs/masked_spatial')
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(42)
    with (out/'objects.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('id category count method model n correct edge edge_ok common common_ok common_edge common_edge_ok'.split())
        for start in range(0, len(ds), 16):
            ids = range(start, min(start+16, len(ds)))
            x, c, y = batch(ds, ids, 'cpu')
            x = x.transpose(1, 2).contiguous()
            y = y - torch.tensor(OFF)[c, None]
            d = torch.cdist(x[:, :, :3], x[:, :, :3])
            d.diagonal(dim1=1, dim2=2).fill_(torch.inf)
            k = d.topk(12, largest=False).indices
            r = torch.arange(len(x))[:, None]
            edge = (y[r[:, :, None], k[:, :, :8]] != y[:, :, None]).any(2)
            random = torch.rand(y.shape, generator=gen).argsort(1)
            orders = dict(random=random, fps=fps(d, random[:, 0]))
            for n in [256, 512]:
                known = {m: torch.zeros_like(y, dtype=torch.bool).scatter_(1, o[:, :n], True)
                         for m, o in orders.items()}
                common = ~(known['fps'] | known['random'])
                for method, mask in known.items():
                    assert (mask.sum(1) == n).all()
                    q = torch.where(~mask)[1].reshape(len(x), -1)
                    visible = y.masked_fill(~mask, 6)
                    assert (visible[r, q] == 6).all()
                    e, shared = edge[r, q], common[r, q]
                    for name, model in models.items():
                        pred = model(x, c, k, visible, q).argmax(2)
                        ok = pred == y[r, q]
                        stats = torch.stack([v.sum(1) for v in
                            (ok, e, e & ok, shared, shared & ok, e & shared, e & shared & ok)], 1)
                        for i, index in enumerate(ids):
                            w.writerow([index, int(c[i]), n, method, name, q.size(1), *stats[i].tolist()])
            if start % 160 == 0:
                f.flush()
                print(start+len(x), len(ds), flush=True)


if __name__ == '__main__':
    main()
