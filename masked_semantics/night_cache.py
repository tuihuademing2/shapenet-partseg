"""One shared, immutable FPS and neighbourhood cache per experiment batch."""
import sys
from pathlib import Path
import torch
from .train_sparse import prepare


def main():
    assert torch.cuda.device_count() == 1
    root = Path('runs/mask_night') / sys.argv[1]
    root.mkdir(exist_ok=False, parents=True)
    limit = int(sys.argv[2]) if len(sys.argv)>2 else None
    for split in ('val','train'):
        _, c, _, x, y, order, k = prepare(split, 768, limit, full=True)
        assert (order.sort(1).values.diff(dim=1)>0).all()
        torch.save((x.cpu(), c.cpu(), y.byte().cpu(), order.short().cpu(), k.short().cpu()),
                   root/f'{split}.pt')
        print(split, len(c))


if __name__ == '__main__':
    main()
