"""CPU-only global beta sweep on the previous pilot validation subset."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from checkpoint import load_checkpoint
from data import ShapeNetPart
from metrics import _shape_scores
from model import LocalGeometryPartNet
from .pilot import batch, ROOT, SRC, sha


class BetaNet(LocalGeometryPartNet):
    def encode_local(self, x):
        inner, outer = self.ks
        if self.ks == (8, 24):
            return super().encode_local(x)
        p = x.transpose(1, 2).contiguous()
        d = torch.cdist(p[:, :, :3], p[:, :, :3])
        d.diagonal(dim1=1, dim2=2).fill_(float('inf'))
        idx = d.topk(outer, largest=False, sorted=True).indices
        center = p.unsqueeze(2).expand(-1, -1, outer, -1)
        rel = p[torch.arange(len(p))[:, None, None], idx] - center
        r = rel[..., :3].norm(dim=-1, keepdim=True)
        z = self.edge(torch.cat([center, rel, r], -1).permute(0, 3, 1, 2).contiguous())
        h = torch.cat([z[..., :inner].amax(-1), z.amax(-1)], 1)
        return self.local(x) + self.geometry_fusion(h)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    start = time.monotonic()
    config = json.loads(Path('runs/density_pilot01/config.json').read_text())
    assert sha(SRC) == config['sha256']
    ids = config['val']
    ds = ShapeNetPart(ROOT, 'val', 2048, True, 42, cache=False)
    batches = [batch(ds, ids[j:j+4], 2048) for j in range(0, len(ids), 4)]
    net = BetaNet(normals=True).eval()
    net.load_state_dict(load_checkpoint(SRC)['model'])
    print(torch.__version__, len(ids), 'objects', len(torch.cat([c for _, c, _ in batches]).unique()), 'classes', flush=True)
    rows = []
    for n in (1024, 512, 2048):
        for beta in ([0] if n == 1024 else [0, .25, .5, .75, 1, 1.25]):
            net.ks = tuple(round(k*(n/1024)**beta) for k in (8, 24))
            t = time.monotonic()
            scores = []
            for x, c, y in batches:
                pred = net(x[:, :, :n].contiguous(), c).argmax(1)
                scores.extend(_shape_scores(pred[:, :512].numpy(), y[:, :512].numpy(), c.numpy())[0])
            scores = np.asarray(scores)*100
            if beta == 0:
                base = scores
            delta = scores - base
            ci = np.percentile(np.random.default_rng(42).choice(delta, (5000, len(ids))).mean(1), [2.5, 97.5])
            row = [n, beta, *net.ks, scores.mean(), delta.mean(), *ci, time.monotonic()-t]
            rows.append(row)
            print([round(float(v), 4) for v in row], flush=True)
    with Path('density/results/beta_val_cpu.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('points,beta,inner,outer,instance_pct,delta_pp,lo95,hi95,seconds'.split(','))
        writer.writerows(rows)
    print('total seconds', time.monotonic()-start)


if __name__ == '__main__':
    main()
