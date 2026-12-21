import numpy as np
from pathlib import Path
folder=Path('density/results/trained')
a=np.genfromtxt(folder/'objects.csv',delimiter=',',names=True)
ref=np.genfromtxt('dod/results/objects.csv',delimiter=',',names=True)
assert len(a)==len(ref)==2874 and np.array_equal(a['cat'],ref['category'])
print('DOD mismatched IoUs',sum(abs(a['DOD']-ref['dod_iou'])>1e-9))
scores={}
for key in a.dtype.names[1:10]:
 v=a[key]*100
 scores[key]=np.array([v.mean(),np.mean([v[a['cat']==i].mean() for i in range(16)]),a[key+'_correct'].mean()/10.24])
 print(key,scores[key])
print('E4 single mean',np.mean([scores[k] for k in ['E4_7','E4_42','E4_2026']],axis=0))
for k,b in [('E4_7','O7'),('E4avg','DOD'),('replace7','DOD')]:
 d=(a[k]-a[b])*100
 rng=np.random.default_rng(42)
 means=np.concatenate([rng.choice(d,(100,len(d))).mean(1) for _ in range(100)])
 print(k,b,'delta',scores[k]-scores[b],'CI',np.percentile(means,[2.5,97.5]),'net',sum(a[k+'_correct']-a[b+'_correct']))
