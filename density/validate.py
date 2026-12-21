"""Compare trained models on nested validation inputs and identical queries."""
import argparse
import json
from pathlib import Path
import torch
from checkpoint import load_for_inference
from data import ShapeNetPart
from metrics import Metrics
from .night_cpu import eligible
from .run import ROOT
from .training import MULTI


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    net, config, epoch = load_for_inference(args.checkpoint, args.device)
    ds = ShapeNetPart(args.data, 'val', 2048, config['normals'], seed=42, cache=False)
    ids = eligible(ds, args.limit)
    scores = {(n, q): Metrics() for n in MULTI for q in (512, 1024) if q <= n}
    loader = torch.utils.data.DataLoader(ds, sampler=ids, batch_size=args.batch_size)
    for x, c, y in loader:
        for n in MULTI:
            pred = net(x[:, :, :n].contiguous().to(args.device), c.to(args.device)).argmax(1).cpu()
            for (size, q), metric in scores.items():
                if size == n:
                    metric.update(pred[:, :q].numpy(), y[:, :q].numpy(), c.numpy())
    report = dict(checkpoint=str(args.checkpoint), epoch=epoch, objects=len(ids), seed=42,
                  results=[dict(points=n, queries=q, **m.result()) for (n, q), m in scores.items()])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
