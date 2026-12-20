import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .prepare import CACHE,HERE

plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'text.color':'#1c3550'})
with np.load(CACHE/'test.npz') as t, np.load(CACHE/'reconstructed.npz') as a:
    x,y,c=t['x'],t['y'],t['c'];mask=a['fold']==0;geo=a['geo8_GT'];sem=a['semantic_GT']
fig,axes=plt.subplots(3,4,figsize=(13.5,9));fig.subplots_adjust(top=.84,bottom=.08,left=.045,right=.985,hspace=.17,wspace=.04)
fig.text(.05,.94,'随机遮挡部件标签后，模型能还原哪些点？',fontsize=21,weight='bold');fig.text(.05,.89,'每类测试清单首件  /  掩码种子 42，第 1 折  /  每件 819 个可见标签、205 个待预测点',fontsize=13)
colors=np.array(['#007889','#f49937','#6454c3','#ac3475','#479550','#736050'])
for row,(cat,name) in enumerate([(4,'椅子'),(0,'飞机'),(10,'摩托车')]):
    i=np.flatnonzero(c==cat)[0];m=mask[i];p=x[i,:,:3];u,v,z=p.T;angle=.65;tilt=.65 if cat!=0 else 1.12
    X=u*np.cos(angle)+z*np.sin(angle);Z=z*np.cos(angle)-u*np.sin(angle);Y=v*np.cos(tilt)-Z*np.sin(tilt);depth=v*np.sin(tilt)+Z*np.cos(tilt);order=depth.argsort();rgb=colors[y[i]-y[i].min()]
    for j,title in enumerate(['真值','输入 · 灰色为遮挡','几何加权 8-NN','语义补全网络']):
        ax=axes[row,j];ax.set_aspect('equal');ax.axis('off');col=rgb.copy();size=np.full(1024,7)
        if j==1:col[m]='#bdc5cc'
        if j>=2:
            pred=(geo if j==2 else sem)[i];ok=pred==y[i];col[:]= '#dce3eb';col[m&ok]='#008375';col[m&~ok]='#e03431';size[~m]=4;size[m]=10;order=np.argsort(depth+4*m+4*(m&~ok));ax.text(.5,-.045,f'错 {int((m&~ok).sum())} / 205',ha='center',transform=ax.transAxes,fontsize=10)
        ax.scatter(X[order],Y[order],s=size[order],c=col[order],linewidths=0)
        if not row:ax.set_title(title,fontsize=13,weight='bold')
        if not j:fig.text(.02,.705-.267*row,name,rotation=90,va='center',fontsize=12)
fig.text(.05,.022,'右两列只评价遮挡点：绿色为正确，红色为错误，浅灰为已知上下文。单件示例不代表总体成绩。',fontsize=11)
fig.savefig(HERE/'examples.png',dpi=160)
