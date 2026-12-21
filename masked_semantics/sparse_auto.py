"""CPU validation of sparse O7 priors with the frozen semantic decoder."""
import csv
from pathlib import Path
import torch
from model import LocalGeometryPartNet
from metrics import _shape_scores
from .spatial import fps
from .pilot import batch, dataset, Decoder, HERE, OFF


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    ds = dataset('val')
    net = LocalGeometryPartNet(normals=True)
    ck = torch.load('experiments/local_geometry_normals_seed7/best.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(ck['model'])
    net.eval()
    decoder = Decoder(True)
    decoder.load_state_dict(torch.load(HERE/'semantic.pt', map_location='cpu', weights_only=True)['model'])
    decoder.eval()
    out = Path('runs/masked_sparse_auto')
    out.mkdir(exist_ok=True, parents=True)
    gen = torch.Generator().manual_seed(42)
    with (out/'objects.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow('id category count method iou direct_iou prior_ok query_ok edge edge_ok small small_ok shared shared_ok direct_ok direct_query_ok'.split())
        for start in range(0, len(ds), 16):
            ids = range(start, min(start+16, len(ds)))
            raw, c, y = batch(ds, ids, 'cpu')
            x = raw.transpose(1, 2).contiguous()
            off = torch.tensor(OFF)[c, None]
            d = torch.cdist(x[:, :, :3], x[:, :, :3])
            d.diagonal(dim1=1, dim2=2).fill_(torch.inf)
            k = d.topk(12, largest=False).indices
            r = torch.arange(len(x))[:, None]
            edge = (y[r[:, :, None], k[:, :, :8]] != y[:, :, None]).any(2)
            small = torch.zeros(len(x), 50).scatter_add_(1, y, torch.ones_like(y).float()).gather(1, y) <= 51
            random = torch.rand(y.shape, generator=gen).argsort(1)
            orders = dict(random=random, fps=fps(d, random[:, 0]))
            direct = net(raw, c).argmax(1)
            baseline = _shape_scores(direct.numpy(), y.numpy(), c.numpy())[0]
            for n in (256, 512):
                masks = {m: torch.zeros_like(y, dtype=torch.bool).scatter_(1, o[:, :n], True)
                         for m, o in orders.items()}
                shared = ~(masks['fps'] | masks['random'])
                for method, order in orders.items():
                    p = order[:, :n]
                    sparse = x[r, p].clone()
                    xyz = sparse[:, :, :3]
                    xyz -= xyz.mean(1, keepdim=True)
                    xyz /= xyz.norm(dim=2).amax(1)[:, None, None].clamp_min(1e-8)
                    prior = net(sparse.transpose(1, 2).contiguous(), c).argmax(1)
                    mask = masks[method]
                    q = torch.where(~mask)[1].reshape(len(x), 1024-n)
                    visible = torch.full_like(y, 6).scatter_(1, p, prior-off)
                    assert torch.equal(visible == 6, ~mask)
                    post = decoder(x, c, k, visible, q).argmax(2)
                    pred = visible.scatter(1, q, post)+off
                    assert torch.equal(pred[r,p], prior)
                    scores = _shape_scores(pred.numpy(), y.numpy(), c.numpy())[0]
                    ok = pred == y
                    e, s = edge & ~mask, small & ~mask
                    stats = torch.stack([v.sum(1) for v in
                        (ok & mask, ok & ~mask, e, e & ok, s, s & ok, shared, shared & ok,
                         direct == y, (direct == y) & ~mask)], 1)
                    for i, index in enumerate(ids):
                        w.writerow([index, int(c[i]), n, method, scores[i], baseline[i], *stats[i].tolist()])
            if start % 160 == 0:
                f.flush()
                print(start+len(x), len(ds), flush=True)


if __name__ == '__main__':
    main()
