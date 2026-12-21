"""Pool validation points and bootstrap matched differences by object."""
import csv
import numpy as np

data = np.genfromtxt('runs/masked_spatial/objects.csv', delimiter=',', names=True,
                     dtype=None, encoding='utf8')
assert len(data) == 1867*8 and len(np.unique(data['category'])) == 16
with open('runs/masked_spatial/summary.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('count method model accuracy boundary common common_boundary'.split())
    for n in (256, 512):
        pair = {}
        for method in ('random', 'fps'):
            for model in ('geometry', 'semantic'):
                t = data[(data['count']==n)&(data['method']==method)&(data['model']==model)]
                assert np.array_equal(t['id'], np.arange(1867))
                if model == 'semantic':
                    pair[method] = t
                vals = [round(100*t[a].sum()/t[b].sum(), 4) for a,b in
                        [('correct','n'),('edge_ok','edge'),('common_ok','common'),
                         ('common_edge_ok','common_edge')]]
                print(n, method, model, *vals)
                w.writerow([n,method,model,*vals])
        for key in ['common','common_edge']:
            rng = np.random.default_rng(42)
            a,b = pair['fps'],pair['random']
            assert np.array_equal(a[key],b[key])
            delta = a[key+'_ok']-b[key+'_ok']
            res = []
            for _ in range(50):
                ix = rng.integers(1867,size=(100,1867))
                res.extend(100*delta[ix].sum(1)/a[key][ix].sum(1))
            print(key,a[key].sum(),100*delta.sum()/a[key].sum(),np.quantile(res,[.025,.975]))
