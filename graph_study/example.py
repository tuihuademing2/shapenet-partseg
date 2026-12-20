"""Project the same airplane neighbourhood onto its two principal axes."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'text.color':'#15334b'})
with np.load('runs/round1/cache.npz') as d:
    i,k=75,27
    x=d['x'][i,:3].T; a=d['C42'][i]; b=d['O42'][i]; y=d['y'][i]
idx=np.r_[k,np.argsort(np.linalg.norm(x-x[k],axis=1))[1:9]]
assert y[k]==2 and a[k]==0 and b[k]==2 and sum(b[idx[1:]]==2)==3
z=x[idx]-x[k];q=z@np.linalg.svd(z-z.mean(0),full_matrices=False)[2][:2].T
q/=np.abs(q).max(); cols=['#426ba2','#763d9f','#e47c28','#008477']
f,axes=plt.subplots(1,3,figsize=(13,5));f.subplots_adjust(top=.76,bottom=.19,left=.04,right=.96,wspace=.12)
f.text(.04,.89,'飞机部件分割｜邻居多数投票会把正确的点改错',weight='bold',fontsize=18)
for ax,t,r in zip(axes,['条件基线 C42','局部几何 O42','真实部件'],[a,b,y]):
    for xy in q[1:]:ax.plot([0,xy[0]],[0,xy[1]],color='#bdccd8',zorder=0)
    ax.scatter(*q.T,c=[cols[v] for v in r[idx]],s=158,edgecolors='white');ax.scatter(0,0,s=320,facecolors='none',edgecolors='#15334b',linewidth=2)
    ax.set_aspect('equal');ax.set(xlim=(-1.17,1.17),ylim=(-1.17,1.17));ax.set_title(f'{t}   /   中心点 {r[k]}',fontsize=13);ax.axis('off')
f.text(.04,.11,'深色圆环标出中心点，蓝色为部件 0，橙色为部件 2。O42 的 8 个邻点中，5 个预测为 0，3 个预测为 2。',fontsize=12)
f.text(.04,.04,'测试物体索引 75，点索引 27（从 0 开始）。三图使用同一局部点集的 PCA 投影，连线表示三维 8 近邻关系。',fontsize=10,color='#53687d')
f.savefig(Path(__file__).with_name('airplane.png'),dpi=160)
