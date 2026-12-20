"""Recover DOD posteriors on the round1 inputs, without using target labels."""
from pathlib import Path
import torch,numpy as np,time
from dod.inference import Predictor
OUT=Path('runs/anchor_study')
@torch.inference_mode()
def main():
    torch.set_num_threads(3);out=OUT;out.mkdir(parents=True,exist_ok=True)
    with np.load('runs/round1/cache.npz') as f: x,c=f['x'],f['c']
    nets=Predictor().members; start=time.time()
    for i in range(0,len(x),8):
        p=out/f'{i:04d}.npy'
        if p.exists(): continue
        a,b=torch.from_numpy(x[i:i+8]),torch.from_numpy(c[i:i+8]);pts=a.transpose(1,2).contiguous()
        z=[net(a,b) if j==1 else net(pts,b).transpose(1,2).contiguous() for j,net in enumerate(nets)]
        prob=(torch.logsumexp(torch.stack([v.log_softmax(1) for v in z]),0)-np.log(3)).exp().transpose(1,2)
        with p.with_suffix('.tmp').open('wb') as f: np.save(f,prob.numpy())
        p.with_suffix('.tmp').replace(p)
        if i%400==0:print(i,round(time.time()-start),flush=True)
if __name__=='__main__':main()
