"""Compare frozen two-stage segmentation with matched oracle and geometric controls."""
import csv
import numpy as np


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf8')


def interval(num, den):
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(50):
        ix = rng.integers(len(num), size=(100, len(num)))
        estimates.extend(100*num[ix].sum(1)/den[ix].sum(1))
    return np.quantile(estimates, [.025, .975])


def main():
    data = read('runs/masked_sparse_auto/objects.csv')
    ref = read('runs/masked_spatial/objects.csv')
    assert len(data) == 1867*4
    with open('runs/masked_sparse_auto/summary.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('count method prior query geometry oracle direct_query edge small shared accuracy instance class direct_acc direct_instance direct_class'.split())
        for n in [256, 512]:
            pair = {}
            for method in ['random', 'fps']:
                t = data[(data['count']==n)&(data['method']==method)]
                assert np.array_equal(t['id'], np.arange(1867))
                pair[method] = t
                controls = []
                for model in ['geometry','semantic']:
                    a = ref[(ref['count']==n)&(ref['method']==method)&(ref['model']==model)]
                    for key in ['id', 'category', 'edge']:
                        assert np.array_equal(t[key], a[key])
                    assert np.array_equal(t['shared'], a['common'])
                    controls.append(a['correct'].mean()/(1024-n))
                def class_score(key):
                    return np.mean([t[key][t['category']==i].mean() for i in range(16)])
                vals = [t['prior_ok'].mean()/n, t['query_ok'].mean()/(1024-n), *controls,
                        t['direct_query_ok'].mean()/(1024-n),
                        *(t[key+'_ok'].sum()/t[key].sum() for key in ['edge','small','shared']),
                        (t['prior_ok']+t['query_ok']).mean()/1024, t['iou'].mean(), class_score('iou'),
                        t['direct_ok'].mean()/1024, t['direct_iou'].mean(), class_score('direct_iou')]
                assert np.isfinite(vals).all()
                w.writerow([n,method,*np.round(np.array(vals)*100,5)])
            a,b = pair['fps'],pair['random']
            assert np.array_equal(a['shared'], b['shared'])
            for label, num, den in [
                    ('shared',a['shared_ok']-b['shared_ok'],a['shared']),
                    ('instance',a['iou']-b['iou'],np.ones(len(a))),
                    ('vs direct',a['iou']-a['direct_iou'],np.ones(len(a)))]:
                print(n,label,100*num.sum()/den.sum(),interval(num, den))


if __name__ == '__main__':
    main()
