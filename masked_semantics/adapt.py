"""Fine-tune the existing semantic decoder on clean or noisy training context."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .pilot import dataset, batch, neighbors
from .prepare import HERE, NUM, OFF
from .train import Decoder, masked


def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    ds = dataset('train')
    device = torch.device(args.device)
    ids = torch.randperm(len(ds), generator=torch.Generator().manual_seed(51))[:args.limit]
    net = Decoder(True)
    net.load_state_dict(torch.load(HERE/'semantic.pt', map_location='cpu', weights_only=True)['model'])
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005)
    off, num = (torch.tensor(a, device=device) for a in (OFF, NUM))
    print(device, torch.__version__, len(ids), args.noise, flush=True)
    for epoch in range(args.epochs):
        order = ids[torch.randperm(len(ids))]
        rng = torch.Generator(device=device).manual_seed(100+epoch)
        total = 0.
        for indices in order.split(16):
            x, c, y = batch(ds, indices, device)
            x = x.transpose(1, 2).contiguous()
            y = y - off[c, None]
            k = neighbors(x)
            q = torch.rand(y.shape, device=device, generator=rng).argsort(1)[:, :205]
            # Uniform flips to another valid part, independent of query membership.
            change = torch.rand(y.shape, device=device, generator=rng) < args.noise
            n = num[c, None]
            shift = 1 + (torch.rand(y.shape, device=device, generator=rng)*(n-1)).long()
            src = torch.where(change, (y+shift) % n, y)
            logits = net(x, c, k, masked(src, q), q)
            loss = F.cross_entropy(logits.transpose(1, 2), y.gather(1, q))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(indices)
        print(epoch+1, total/len(ids), flush=True)
        torch.save(dict(model=net.state_dict(), semantic=True, epoch=epoch+1,
                        noise=args.noise, count=len(ids)), out/'tmp.pt')
        (out/'tmp.pt').replace(out/'last.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--noise', type=float, default=.05)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.noise <= 1 or args.epochs < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Invalid noise, epoch count or sample limit')
    train(args)
