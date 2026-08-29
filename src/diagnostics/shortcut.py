import importlib.util, random, glob
import numpy as np
from pathlib import Path
spec=importlib.util.spec_from_file_location("m","/users/yangzeyu/code/lens/src/jwst_sim_supervised_lens_detector_v3.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
random.seed(1); N=250
SIM="/scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445/npy"
SEARCH="/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates"
REAL="/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses"

def zfrac(p):
    rgb=m.load_rgb_from_npy(Path(p),size=256)
    g=0.299*rgb[...,0]+0.587*rgb[...,1]+0.114*rgb[...,2]
    return float((g<0.01).mean())

def grab(files,n): return [zfrac(p) for p in random.sample(files,min(n,len(files)))]
pos=grab(glob.glob(SIM+"/cosmos_lens_*.npy"),N)
neg=grab(glob.glob(SIM+"/cosmos_nonlens_*.npy"),N)
realL=grab(sorted(glob.glob(REAL+"/*.npy")),N)
realS=grab([p for p in glob.glob(SEARCH+"/*.npy") if not Path(p).name.startswith('._')],N)

def auc(a,b):  # P(a<b) —— 正样本 zero 更小
    import itertools
    w=sum((x<y)+0.5*(x==y) for x in a for y in b)
    return w/(len(a)*len(b))
print(f"仅用『近零像素比』一个特征区分 sim 正/负样本:  AUC = {auc(pos,neg):.4f}")
print()
q=lambda v,p: float(np.percentile(v,p))
print(f"{'群体':<20}{'p5':>8}{'p25':>8}{'p50':>8}{'p75':>8}{'p95':>8}")
for name,v in [("sim 正样本",pos),("sim 负样本",neg),("真实 COWLS 透镜",realL),("真实 43k 候选",realS)]:
    print(f"{name:<20}"+"".join(f"{q(v,p):>8.4f}" for p in [5,25,50,75,95]))
print()
thr=(np.median(pos)+np.median(neg))/2
print(f"取 sim 上的最优分界 zero={thr:.4f} (低于=判为透镜):")
print(f"  sim 正样本被判为透镜: {100*np.mean([x<thr for x in pos]):.1f}%")
print(f"  sim 负样本被判为透镜: {100*np.mean([x<thr for x in neg]):.1f}%   <- sim 上分得很开")
print(f"  真实 COWLS 透镜被判为透镜: {100*np.mean([x<thr for x in realL]):.1f}%")
print(f"  真实 43k 候选被判为透镜: {100*np.mean([x<thr for x in realS]):.1f}%   <- 真实数据全部落在『透镜』一侧")
