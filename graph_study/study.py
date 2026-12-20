"""CPU analysis. All graph refinements read coordinates, normals and predicted labels only."""
from pathlib import Path
import csv
import numpy as np
import torch
from metrics import _shape_scores,VALID_PARTS
from dod.compare import paired_interval

out=Path(__file__).parent

def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def graphs(x):
    idxs=[];weights=[]
    for t in torch.from_numpy(x).transpose(1,2).contiguous().split(8):
        p=t[:,:,:3];n=t[:,:,3:];dist=torch.cdist(p,p)
        dist.diagonal(dim1=1,dim2=2).fill_(float('inf'))
        r,j=dist.topk(8,largest=False,sorted=True)
        rows=torch.arange(len(t))[:,None,None]
        cos=(n[rows,j]*n[:,:,None,:]).sum(-1).clamp(0,1)
        adj=torch.zeros_like(dist,dtype=torch.bool).scatter_(2,j,True)
        mutual=adj.transpose(1,2).gather(2,j)
        w=mutual*cos.square()*torch.exp(-(r/r[:,:,-1:].clamp_min(1e-6)).square())
        idxs.append(j.numpy().astype('int16'));weights.append(w.numpy())
    return np.concatenate(idxs),np.concatenate(weights)


def refine(p,j,w):
    # At most six legal parts per shape. Use actual labels in neighbors as candidates.
    modes=[[],[],[]]
    for start in range(0,len(p),64):
        sl=slice(start,start+64); a=p[sl];nb=a[np.arange(len(a))[:,None,None],j[sl]]
        onehot=np.eye(6,dtype='float32')[nb-a.min(1)[:,None,None]]
        for h,wt in enumerate([np.ones_like(w[sl]),w[sl]]):
            votes=(onehot*wt[...,None]).sum(2);v=votes.max(2)
            candidate=(votes.argmax(2)+a.min(1)[:,None]).astype('uint8')
            change=2*v>wt.sum(2)
            if h==1: change &= (wt>0).sum(2)>=3
            modes[h].append(np.where(change,candidate,a))
            if h==0: modes[2].append(np.where((v>=7)&(nb!=a[:,:,None]).all(2),candidate,a))
    return dict(zip(('majority','mutual_normal','isolated'),map(np.concatenate,modes)))


def main():
    torch.set_num_threads(3)
    with np.load('runs/round1/cache.npz') as f: d=dict(f)
    y=d['y'];c=d['c'];j,w=graphs(d['x']);ix=np.arange(len(y))[:,None,None]
    def support(p):return (p[ix,j]==p[:,:,None]).sum(2)
    s=support(y);assert np.array_equal(s<8,d['boundary'])
    masks={'all':s>=0,'interior':s==8,'edge_majority':(s>=5)&(s<8),'tie':s==4,'minority':s<4,'small':d['small']}
    def score(p):return _shape_scores(p,y,c)[0]
    def compare(a,b,mask):
        ok=a==y;new=b==y; n=mask.sum();wins=(mask&~ok&new).sum();losses=(mask&ok&~new).sum()
        return dict(points=n,acc_A=100*ok[mask].mean(),acc_B=100*new[mask].mean(),fixed=wins,broken=losses,both_wrong=(mask&~ok&~new).sum(),both_wrong_different=(mask&~ok&~new&(a!=b)).sum(),net=wins-losses)
    rows=[];stats=[];cases=[]
    for a,b in [('XYZ','OOO'),('Normals','OOO'),('C42','O42'),('C7','O7'),('C2026','O2026'),('O42','OOO'),('C42','OOO'),('OOO','DOD')]:
        for region,mask in masks.items():rows.append(dict(A=a,B=b,region=region,**compare(d[a],d[b],mask)))
        sup=support(d[a]);bad=d[a]!=y
        for k in range(9):
            sel=bad&(sup==k);stats.append(dict(A=a,B=b,agree=k,errors=sel.sum(),fixed=(sel&(d[b]==y)).sum()))
        if (a,b) in [('C42','O42'),('O42','OOO')]:
            for typ,mask in [('fix',(d[a]!=y)&(d[b]==y)),('break',(d[a]==y)&(d[b]!=y))]:
                for region in ['interior','edge_majority','minority','small']:
                    valid=mask&masks[region]; i=int(valid.sum(1).argmax());k=int(np.flatnonzero(valid[i])[0]);nb=j[i,k]
                    cases.append(dict(A=a,B=b,event=typ,region=region,shape=d['ids'][i],index=i,point=k,true=y[i,k],before=d[a][i,k],after=d[b][i,k],neighbor_truth=' '.join(map(str,y[i,nb])),neighbor_A=' '.join(map(str,d[a][i,nb])),neighbor_B=' '.join(map(str,d[b][i,nb]))))
    write('regions',rows);write('error_support',stats);write('cases',cases)
    table=[]
    for name in ['XYZ','C42','O42','OOO','DOD']:
        a=d[name];base=score(a)
        for method,b in refine(a,j,w).items():
            assert VALID_PARTS[c[:,None],b].all()
            change=score(b)-base;ci=paired_interval(change,c)
            row=dict(model=name,method=method,instance_pp=100*change.mean(),lo=ci[0,0],hi=ci[0,1],class_pp=100*np.mean([change[c==i].mean() for i in range(16)]),lo_c=ci[1,0],hi_c=ci[1,1],**compare(a,b,masks['all']))
            for r,m in masks.items():row[r+'_net']=compare(a,b,m)['net']
            assert row['net']==sum(row[r+'_net'] for r in ['interior','edge_majority','tie','minority'])
            table.append(row)
    write('refinement',table)

if __name__=='__main__': main()
