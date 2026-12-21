"""Aggregate final-epoch scores by ratio and mode without selecting on validation."""
import csv
from pathlib import Path
from statistics import mean, stdev
import sys

root = Path('runs/mask_night') / sys.argv[1]
groups = {}
for path in sorted(root.glob('*_*/metrics.csv')):
    idx, n, mode, seed = path.parent.name.split('_')
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) == 21 and rows[-1]['epoch'] == '20':
        groups.setdefault((n, mode), {})[seed] = rows[-1]
writer = csv.writer(sys.stdout)
writer.writerow(['points','mode','seeds','query','boundary','instance','class','instance_sd'])
for (n, mode), runs in sorted(groups.items()):
    scores = [[float(row[k]) for row in runs.values()] for k in ('query','boundary','instance','class')]
    writer.writerow([n, mode, len(runs), *map(mean,scores), stdev(scores[2]) if len(runs)>1 else ''])
