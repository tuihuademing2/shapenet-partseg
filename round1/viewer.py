"""Build the standalone Round 1 viewer: python -m round1.viewer."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODELS = ('XYZ', 'Normals', 'C42', 'C7', 'C2026', 'O42', 'O7', 'O2026', 'D42', 'D2026', 'OOO', 'DD', 'DOD')
# Same legal label blocks as data.PARTS; importing data would also load torch.
CATEGORIES = '飞机 包 帽子 汽车 椅子 耳机 吉他 刀 灯 笔记本电脑 摩托车 马克杯 手枪 火箭 滑板 桌子'.split()
OFFSETS = (0, 4, 6, 8, 12, 16, 19, 22, 24, 28, 30, 36, 38, 41, 44, 47, 50)
TOP = 3


def shape_scores(pred, target, categories):
    """Mean IoU over legal parts, counting an empty union as one."""
    scores = np.zeros(len(categories))
    for cat, (start, end) in enumerate(zip(OFFSETS, OFFSETS[1:])):
        rows = np.flatnonzero(categories == cat)
        p, y = pred[rows], target[rows]
        for part in range(start, end):
            a, b = p == part, y == part
            inter = (a & b).sum(axis=1)
            union = (a | b).sum(axis=1)
            scores[rows] += np.divide(inter, union, out=np.ones(len(rows)), where=union != 0)
        scores[rows] /= end - start
    return scores


def build_html(cache):
    x, y, c, ids, boundary = (cache[k] for k in ('x', 'y', 'c', 'ids', 'boundary'))
    n = len(c)
    if (not n or c.shape != (n,) or ids.shape != (n,) or x.shape != (n, 6, 1024)
            or y.shape != (n, 1024) or boundary.shape != y.shape
            or not np.isin(c, np.arange(len(CATEGORIES))).all()):
        raise ValueError('缓存为空、数组形状错误或类别编号无效')
    preds = {k: cache[k] for k in MODELS}
    if any(p.shape != y.shape for p in preds.values()):
        raise ValueError('模型预测与真值形状不一致')
    scores = {k: shape_scores(p, y, c) for k, p in preds.items()}
    first = np.unique(c, return_index=True)[1].tolist()
    # Store only the union of all possible top cases, not the entire test split.
    selected = set(first)
    for a, b in combinations(MODELS, 2):
        delta = scores[b] - scores[a]
        for diff in (delta, -delta):
            ranked = np.argsort(-diff, kind='stable')[:TOP]
            selected.update(ranked[diff[ranked] > 1e-12].tolist())

    samples = {}
    for i in sorted(selected):
        name = ids[i]
        samples[i] = {
            'id': name.decode() if isinstance(name, bytes) else str(name),
            'cat': int(c[i]), 'xyz': x[i, :3].T.astype(float).round(5).tolist(),
            'gt': y[i].tolist(), 'edge': boundary[i].astype(int).tolist(),
            'pred': {k: p[i].tolist() for k, p in preds.items()},
            'iou': {k: s[i] for k, s in scores.items()},
        }
    data = dict(samples=samples, first=first, models=MODELS, names=CATEGORIES,
                offsets=OFFSETS, total=n, top=TOP)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = (HERE / 'viewer.template.html').read_text(encoding='utf-8')
    return template.replace('__VIEWER_DATA__', payload.replace('<', r'\u003c'))


def main():
    with np.load(HERE.parent / 'runs/round1/cache.npz', allow_pickle=False) as cache:
        page = build_html(cache)
    output = HERE / 'results/viewer.html'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
