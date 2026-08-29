import importlib.util, random, glob
import numpy as np
from pathlib import Path
spec=importlib.util.spec_from_file_location("m","/users/yangzeyu/code/lens/src/jwst_sim_supervised_lens_detector_v3.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
random.seed(2); N=120
SIM="/scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445/npy"
SEARCH="/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates"
REAL="/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses"

def prof(p, mode):
    arr=m.load_npy_hwc(Path(p)); arr=m.resize_hwc(arr,size=256,nearest=False)
    out=[]
    for c in range(min(4,arr.shape[-1])):
        b=arr[...,c].astype(np.float32)
        h,w=b.shape; yy,xx=np.mgrid[0:h,0:w]; r=np.sqrt((yy-h/2)**2+(xx-w/2)**2)
        bg=b[r>0.42*min(h,w)]
        if mode=="sigma":                       # 背景减除 + 按噪声sigma归一
            med=np.median(bg); sig=1.4826*np.median(np.abs(bg-med))+1e-8
            b=(b-med)/sig
            b=np.arcsinh(np.clip(b,-3,None)/3.0)/np.arcsinh(30.0)   # 固定拉伸
            b=np.clip(b,0,1)
        else:                                    # 现有做法: 逐图百分位 asinh
            b=m.robust_asinh_normalize(b)
        out.append(b)
    g=np.mean(out,axis=0)
    bgv=g[r>0.42*min(h,w)]
    return float(np.median(bgv)), float(np.std(bgv)), float((g<0.01).mean())

def summarize(files,n,mode):
    v=[prof(p,mode) for p in random.sample(files,min(n,len(files)))]
    a=np.array(v)
    return np.median(a,axis=0)

pops={
 "sim 正样本": glob.glob(SIM+"/cosmos_lens_*.npy"),
 "sim 负样本": glob.glob(SIM+"/cosmos_nonlens_*.npy"),
 "真实 COWLS": sorted(glob.glob(REAL+"/*.npy")),
 "真实 43k":  [p for p in glob.glob(SEARCH+"/*.npy") if not Path(p).name.startswith('._')],
}
for mode,label in [("current","现有: 逐图百分位 asinh"),("sigma","改为: 背景减除 + 噪声sigma归一 + 固定拉伸")]:
    print(f"=== {label} ===")
    print(f"{'群体':<14}{'bg':>9}{'bg_sig':>9}{'zero':>9}")
    rows={}
    for k,f in pops.items():
        med=summarize(f,N,mode); rows[k]=med
        print(f"{k:<14}"+"".join(f"{x:>9.4f}" for x in med))
    sim=np.mean([rows["sim 正样本"],rows["sim 负样本"]],axis=0)
    real=np.mean([rows["真实 COWLS"],rows["真实 43k"]],axis=0)
    gap=np.abs(sim-real)/(np.abs(sim)+np.abs(real)+1e-9)
    print(f"{'sim/real 相对差距':<14}"+"".join(f"{x:>9.3f}" for x in gap))
    print()
