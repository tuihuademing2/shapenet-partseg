"""Make slide-ready panels from the audited CSVs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DIR=Path('round1/results')
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':12,'text.color':'#17314b','axes.labelcolor':'#17314b','xtick.color':'#435971','ytick.color':'#435971','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
navy,teal,red,gold='#254c76','#008375','#bf4e43','#b87505'

def load(name):
    with (DIR/(name+'.csv')).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def panel(title,subtitle):
    fig,axes=plt.subplots(1,2,figsize=(15,7.8));fig.subplots_adjust(left=.1,right=.96,bottom=.16,top=.73,wspace=.34)
    fig.text(.055,.895,title,weight='bold',fontsize=23);fig.text(.056,.83,subtitle,fontsize=14,color='#466381')
    for ax in axes:
        ax.tick_params(length=0,pad=8);ax.set_axisbelow(True);ax.grid(axis='x',color='#e3e9ef');ax.axvline(0,color='#8da1af')
    return fig,axes


def export(fig,name,note):
    fig.text(.055,.045,note,color='#50677d',fontsize=11);fig.savefig(DIR/(name+'.png'),dpi=160);plt.close(fig)


def main():
    m={r['model']:r for r in load('metrics')}
    f,axes=panel('局部几何分支改变了哪些点的预测？','同训练种子对照：条件模型 C → 局部几何模型 O   /   2,874 件物体，每件固定 1,024 点')
    for ax,fields,labels in zip(axes,[['instance','macro'],['boundary','interior','small']],[['Instance mIoU','Class mIoU'],['边界点','内部点','小部件点']]):
        for j,(k,label) in enumerate(zip(fields,labels)):
            vals=[float(m['O'+s][k])-float(m['C'+s][k]) for s in ('42','7','2026')];v=np.mean(vals)
            ax.barh(j,v,height=.41,color=[teal,navy,gold][j],label=None)
            ax.scatter(vals,j+np.array([-.12,0,.12]),edgecolors='#17314b',facecolors='white',s=48,zorder=5)
            ax.text(max(0,*vals)+.07,j,f'{v:+.2f}',va='center',weight='bold')
        ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.margins(x=.28,y=.22);ax.set_xlabel('变化（百分点）');ax.set_title('分割质量' if len(fields)==2 else '分区点准确率',pad=15,weight='bold')
    export(f,'regions','条形为三次训练的平均差，白点为各自差值。小部件与边界可重叠。边界定义：8 个最近的其他点中至少一个真值标签不同。')
    f,(a,b)=panel('加入原版模型 O7，哪些预测被改变？','固定 D42 与 D2026，比较双模型 DD 和加入 O7 后的三模型 DOD。两组都对逐点概率等权平均。')
    tr=[r for r in load('transitions') if r['A']=='DD' and r['B']=='DOD'];total=tr[0]
    vals=[int(total[k]) for k in ('only_B','only_A')]
    a.barh([1,0],vals,color=[teal,red],height=.42);a.set_yticks([1,0],['纠正','新增错误']);a.set_xlim(0,max(vals)*1.33)
    for i,v in enumerate(vals): a.text(v+max(vals)*.03,1-i,f'{v:,}',va='center',weight='bold')
    a.set_title('逐点净增正确数：{:+,}'.format(vals[0]-vals[1]),weight='bold',pad=14);a.set_xlabel('点数')
    vals=sorted([(float(m2['iou'])-float(m1['iou']),m1['category']) for m1,m2 in zip(*[[r for r in load('categories') if r['model']==k] for k in ['DD','DOD']])]);vs,names=zip(*vals)
    b.barh(range(16),vs,color=[teal if v>=0 else red for v in vs]);b.set_yticks(range(16),names,fontsize=10);b.set_title('各类平均 IoU 变化',pad=14,weight='bold');b.set_xlabel('DOD − DD（百分点）')
    export(f,'complement','纠正与新增错误均相对 DD。该对照同时改变成员数与融合权重，不等于用 O7 替换第三个 DeLA，也不能证明异构集成普遍更优。')

if __name__=='__main__': main()
