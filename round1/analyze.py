"""All percentage columns in %; differences in percentage points. No refitting."""
import csv,json,itertools
from pathlib import Path
import numpy as np
from data import NAMES
from metrics import _shape_scores,VALID_PARTS
from dod.compare import paired_interval
from .infer import BASE,GROUPS,OUT,digest

DEST=Path('round1/results')
MODELS=[*BASE,'D42','D2026',*GROUPS]

def write(name,rows):
    with (DEST/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pair(a,b,p,q,y):
    u,v=p==y,q==y
    good=int((u&v).sum());bad=int((~u&~v).sum()); left=int((u&~v).sum());right=int((v&~u).sum())
    assert good+bad+left+right==y.size
    return dict(A=a,B=b,both_correct=good,only_A=left,only_B=right,both_wrong=bad,
                disagreement_pct=100*(p!=q).mean(),error_jaccard=bad/max(1,bad+left+right),
                oracle_acc_pct=100*(1-bad/y.size),net_correct_B_minus_A=right-left)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    path=OUT/'cache.npz'
    with np.load(path) as f: d=dict(f)
    y,c,e,s=(d[k] for k in ('y','c','boundary','small'))
    assert y.shape==(2874,1024) and len(np.unique(c))==16 and len(set(d['ids']))==2874
    assert VALID_PARTS[c[:,None],y].all()
    regions={'all':np.ones_like(e),'boundary':e,'interior':~e,'small':s}
    masks={'ALL':np.ones(len(y),bool),**{n:c==i for i,n in enumerate(NAMES)}}
    scores={};summary=[];classes=[];counts={};checks=[]
    old={r['method']:r for r in csv.DictReader(open('dod/results/ablation.csv')) if r['case']=='test_1024_42'}
    for k in MODELS:
        p=d[k];assert p.shape==y.shape and VALID_PARTS[c[:,None],p].all()
        score=scores[k]=_shape_scores(p,y,c)[0]
        ok=p==y
        counts[k]={r:(v&ok).sum(1) for r,v in regions.items()}
        means=[score[c==i].mean() for i in range(16)]
        row=dict(model=k,instance=100*score.mean(),macro=100*np.mean(means),**{r:100*counts[k][r].sum()/v.sum() for r,v in regions.items()})
        summary.append(row)
        for i,n in enumerate(NAMES):
            mask=c==i
            sub=dict(model=k,category=n,n=int(mask.sum()),iou=100*means[i])
            for r,v in regions.items():
                total=int(v[mask].sum()); sub[r+'_n']=total
                sub[r]=100*counts[k][r][mask].sum()/total if total else ''
            classes.append(sub)
        # C in dod/ablation.csv denotes the PointNeXt control, NOT conditioned_normals.
        if k in old and not k.startswith('C'):
            ref=[float(old[k][col]) for col in ('instance_pct','class_pct','accuracy_pct')]
        elif k in BASE:
            saved=json.loads((Path('experiments')/BASE[k]/'test/metrics.json').read_text())
            ref=[100*saved[col] for col in ('instance_miou','class_miou','accuracy')]
        else: continue
        checks.append(dict(model=k,**{col+'_delta_pp':row[col]-v for col,v in zip(('instance','macro','all'),ref)}))
    write('metrics',summary);write('categories',classes);write('verification',checks)
    write('objects',[dict(id=t,category=NAMES[c[i]],boundary=int(e[i].sum()),small=int(s[i].sum()),**{k:100*v[i] for k,v in scores.items()}) for i,t in enumerate(d['ids'])])
    write('pairs',[pair(a,b,d[a],d[b],y) for a,b in itertools.combinations(MODELS,2)])
    detailed=[];intervals=[]
    for a,b in [('XYZ','Normals'),('Normals','C42'),('C42','O42'),('C7','O7'),('C2026','O2026'),('O42','D42'),('O7','D42'),('D42','D2026'),('O7','DD'),('DD','DOD'),('OOO','DOD')]:
        delta=scores[b]-scores[a]
        ci=paired_interval(delta,c)
        intervals.append(dict(A=a,B=b,instance_pp=100*delta.mean(),lo_i=ci[0,0],hi_i=ci[0,1],macro_pp=100*np.mean([delta[c==j].mean() for j in range(16)]),lo_c=ci[1,0],hi_c=ci[1,1],better=(delta>1e-12).sum(),equal=(abs(delta)<=1e-12).sum(),worse=(delta< -1e-12).sum()))
        for n,m in masks.items():
            row=pair(a,b,d[a][m],d[b][m],y[m]);row['category']=n
            for region,v in regions.items():
                row[region+'_net']=int((counts[b][region][m]-counts[a][region][m]).sum())
            assert row['all_net']==row['boundary_net']+row['interior_net']==row['net_correct_B_minus_A']
            detailed.append(row)
    write('paired_ci',intervals);write('transitions',detailed)
    oracle=[]
    for name,group in GROUPS.items():
        ok=np.stack([d[k]==y for k in group]);ens=d[name]==y
        for r,v in regions.items():
            hit=ok.any(0);best=max(m[v].mean() for m in ok);upper=hit[v].mean()
            oracle.append(dict(group=name,region=r,n=v.sum(),best_single_pct=100*best,acc_pct=100*ens[v].mean(),oracle_pct=100*upper,
                 captured_pct=100*(ens[v].mean()-best)/(upper-best) if upper>best else '',all_missed_but_ensemble_right=int((v&~hit&ens).sum()),any_right_but_ensemble_wrong=int((v&hit&~ens).sum())))
    write('oracle',oracle)
    baseline=np.genfromtxt('dod/results/objects.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    assert np.array_equal(baseline['category'],c)
    info=dict(cache_sha256=digest(path),regions={k:int(v.sum()) for k,v in regions.items()},archive_mask_count_mismatch_shapes={k:int((baseline[k]!=regions[k].sum(1)).sum()) for k in ('boundary','small')},max_abs_pp=max(abs(x) for r in checks for k,x in r.items() if k!='model'))
    (DEST/'audit.json').write_text(json.dumps(info,indent=2));print(info)
    assert info['max_abs_pp']<0.05, 'Inspect discrepancies vs archive'

if __name__=='__main__': main()
