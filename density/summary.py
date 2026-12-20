"""Produce paired density tables and plots from frozen runs."""
import csv
from pathlib import Path
import numpy as np
from metrics import VALID_PARTS,_shape_scores
from dod.compare import paired_interval
from .run import OUT,SIZES

DEST=Path('density/results')

def write(name,rows):
    with (DEST/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    DEST.mkdir(exist_ok=True)
    rows=[]; geo=[]; ci=[];scores={};check=[]
    for seed in (42,314):
        with np.load(OUT/f'inputs{seed}.npz') as f:
            c,y,ids,idx=[f[k] for k in ('c','y','ids','idx')]
            assert len(np.unique(ids))==2766 and (np.diff(np.sort(idx),axis=1)>0).all()
            if seed==42:
                with np.load('runs/round1/cache.npz') as old:
                    assert np.array_equal(old['x'][ids],f['x'][:,:,:1024]) and np.array_equal(old['y'][ids],y[:,:1024])
        for n in sorted(SIZES if seed==42 else [512,1024,2048]):
            with np.load(OUT/f's{seed}_n{n}.npz') as f:
                d=dict(f)
            keys=[k for k in d if not k.startswith(('r','mix'))]
            for k in keys:
                assert d[k].shape==(len(c),n) and VALID_PARTS[c[:,None],d[k]].all()
                if n==1024 and k.endswith('A'): assert np.array_equal(d[k],d[k[:-1]])
            if n==1024 and seed==42:
                with np.load('runs/round1/cache.npz') as old:
                    for k in keys:
                        if k.endswith('A'):continue
                        changed=(old[k][ids]!=d[k]).sum();check.append(dict(model=k,changed=changed,points=d[k].size));assert changed<100
            for q in sorted(set([256,n,min(512,n),min(n,1024)])):
                for k in keys:
                    p=d[k][:,:q];s,correct=_shape_scores(p,y[:,:q],c);scores[seed,n,q,k]=s
                    rows.append(dict(seed=seed,n=n,queries=q,model=k,instance=100*s.mean(),macro=100*np.mean([s[c==i].mean() for i in range(16)]),accuracy=100*correct/p.size))
                for mode,k in [('fixed',8),('scaled',n//128)]:
                    r=d[f'r{k}'][:,:q];R=d[f'r{k*3}'][:,:q]
                    geo.append(dict(seed=seed,n=n,queries=q,mode=mode,k1=k,k2=3*k,r1=float(r.mean()),r2=float(R.mean()),med1=float(np.median(r)),med2=float(np.median(R)),cross1_pct=100*float(d[f'mix{k}'][:,:q].mean()),cross2_pct=100*float(d[f'mix{3*k}'][:,:q].mean())))
        for n,q in [(512,512),(2048,1024)]:
            for model in ['C42','O42','O7','O2026']:
                if (seed,n,q,model) not in scores:continue
                fixed=scores[seed,n,q,model];base=scores[seed,1024,q,model]
                deltas={'fixed-base':fixed-base}
                if model!='C42':
                    adj=scores[seed,n,q,model+'A'];deltas.update({'scaled-fixed':adj-fixed,'scaled-base':adj-base})
                for name,delta in deltas.items():
                    bounds=paired_interval(delta,c)
                    ci.append(dict(seed=seed,n=n,queries=q,model=model,contrast=name,instance_pp=100*delta.mean(),low= bounds[0,0],high=bounds[0,1],class_pp=100*np.mean([delta[c==i].mean() for i in range(16)]),low_c=bounds[1,0],high_c=bounds[1,1]))
    write('metrics',rows);write('geometry',geo);write('paired',ci);write('check',check)
    for r in ci:print(*[round(float(v),3) if k.endswith('_pp') or k in ('low','high') else v for k,v in list(r.items())[:9]])
    plot(rows,geo)

def plot(rows,geo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(15,7.4));fig.subplots_adjust(left=.075,right=.97,bottom=.22,top=.75,wspace=.25)
    fig.text(.055,.89,'点数增加，邻域范围与分割精度如何变化？',size=23,weight='bold',color='#17314b')
    fig.text(.055,.81,'同一批 2,766 件物体，固定前 256 个查询点，只改变输入点数与邻域。所有权重均在 1,024 点下训练。',size=14)
    xs=sorted(SIZES)
    for ax in [a,b]:
        ax.axvline(1024,color='#a1acbb',ls='--');ax.set_xticks(xs);ax.tick_params(axis='x',labelrotation=35);ax.grid(axis='y',alpha=.2);ax.set_xlabel('输入点数 N')
    for k,lab,color in [('fixed','固定 24 邻点','#bd5044'),('scaled','邻点数随 N 调整','#007b78')]:
        vs=[r['r2'] for r in geo if r['seed']==42 and r['queries']==256 and r['mode']==k];a.plot(xs,np.array(vs)/vs[xs.index(1024)],'o-',color=color,lw=2.5,label=lab)
    for k,lab,color in [('C42','条件模型（无 kNN）','#536797'),('O42','局部模型 · 固定 8/24','#bd5044'),('O42A','局部模型 · 按比例调整','#007b78')]:
        vs=[r['instance'] for r in rows if r['seed']==42 and r['queries']==256 and r['model']==k];b.plot(xs,np.array(vs)-vs[xs.index(1024)],'o-',color=color,lw=2.5,label=lab)
    a.set_ylabel('平均外邻域半径 / 训练点数下的平均半径');b.set_ylabel('Instance mIoU 相对各自 1,024 点的变化（百分点）')
    for ax in [a,b]:ax.legend(frameon=False,fontsize=11)
    fig.text(.055,.045,'训练与采样种子均为 42。子集评分只用于密度对照，不等于标准全点测试成绩。',color='#50677d')
    fig.savefig(DEST/'density.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
