"""Verify cached labels against independent repository inference and viewer data."""
import json,re
import numpy as np
import torch
from .infer import ROOT, OUT,BASE,digest
from .analyze import DEST,MODELS
from .viewer import shape_scores
from data import ShapeNetPart
from dod.inference import Predictor
from dod.compare import measurements
from checkpoint import load_predictor
from metrics import _shape_scores

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    assert digest(OUT/'cache.npz')==json.loads((DEST/'audit.json').read_text())['cache_sha256']
    with np.load(OUT/'cache.npz') as f: data=dict(f)
    x,c,y=(data[k] for k in ('x','c','y'))
    ds=ShapeNetPart(ROOT,'test',1024,True,42,cache=False)
    models=Predictor(),load_predictor(['experiments/'+BASE[k]+'/best.pt' for k in ('O42','O7','O2026')],'cpu')[0]
    for i in [0,1432,2872]:
        sl=slice(i,i+8)
        a,b,t=torch.utils.data.default_collate([ds[j] for j in range(i,min(i+8,len(ds)))])
        assert np.array_equal(a.numpy(),x[sl]) and np.array_equal(t.numpy(),y[sl])
        dod=models[0](a,b).numpy();ooo=models[1](a,b).argmax(1).numpy()
        assert np.array_equal(dod,data['DOD'][sl]) and np.array_equal(ooo,data['OOO'][sl])
        cells=measurements(a.numpy(),t.numpy(),b.numpy(),ooo,dod)
        for r in ('boundary','small'):
            assert np.array_equal([obj[r] for obj in cells],data[r][sl].sum(1))
    page=(DEST/'viewer.html').read_text(encoding='utf-8')
    payload=json.loads(re.search(r'<script [^>]*id="payload"[^>]*>(.*?)</script>',page,re.S)[1])
    assert len(payload['first'])==16 and set(payload['models'])==set(MODELS)
    for k in MODELS:
        scores=_shape_scores(data[k],y,c)[0]
        assert np.allclose(scores,shape_scores(data[k],y,c),atol=1e-12,rtol=0)
        for index,obj in payload['samples'].items():
            assert np.array_equal(obj['pred'][k],data[k][int(index)])
            assert abs(obj['iou'][k]-scores[int(index)])<1e-12
    print('Verified 18 shape predictions for OOO and DOD; all shape scores; viewer cases:',len(payload['samples']))

if __name__=='__main__': main()
