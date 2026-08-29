#!/usr/bin/env python3
"""
Compare the low-level image statistics the detector actually sees, across populations.

This is the tool that showed the original simulated set and real COSMOS-Web cutouts are
not the same distribution (~10x in background level, 5-7x in background noise, 4-8x in
high-frequency power), and later that --norm-mode bg_sigma closed those gaps on paper
while making real-domain performance worse.

Statistics are computed on the network's own RGB input, i.e. after load_npy_hwc ->
resize_hwc -> make_rgb_from_hwc under the currently selected normalization.

Usage
-----
    # default populations (old sim, real COWLS, 43k candidates, hard negatives)
    python3 diagnostics/domain_gap.py

    # add a newly built injection dataset and compare it against the same baselines
    python3 diagnostics/domain_gap.py \
        --extra "注入 正样本:/path/to/inject/npy/cosmos_lens_*.npy" \
        --extra "注入 负样本:/path/to/inject/npy/cosmos_nonlens_*.npy"

    # check what a different normalization does to the gaps
    python3 diagnostics/domain_gap.py --norm-mode bg_sigma
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import random
from pathlib import Path

import numpy as np

DETECTOR = Path(__file__).resolve().parent.parent / "jwst_sim_supervised_lens_detector_v3.py"

SIM = "/scratch/ituomine/cosmos-web-lens/custom_20251205_221410_date_20251205_221445/npy"
SEARCH = "/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/54k_cw_candidates"
REAL = "/scratch/ituomine/cosmos-web-lens/mock-lens-modeling/real_cowls_lenses"
HARD_NEG = "/scratch/ituomine/cosmos-web-lens/results_yangzeyu/hard_negatives_gemini_non_lens.txt"

KEYS = ["bg", "bg_sig", "core", "mid", "contrast", "hf", "sat", "zero", "arc"]
LABELS = {
    "bg": "背景中位数", "bg_sig": "背景起伏", "core": "核心亮度", "mid": "环带亮度",
    "contrast": "核心-背景", "hf": "高频能量", "sat": "饱和像素比",
    "zero": "近零像素比", "arc": "arcness先验均值",
}


def load_detector():
    spec = importlib.util.spec_from_file_location("detector", DETECTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def features(m, path: Path, size: int):
    rgb = m.load_rgb_from_npy(path, size=size)
    arc = m.make_arcness_prior(rgb)
    g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    outer = g[r > 0.42 * min(h, w)]
    core = g[r < 0.08 * min(h, w)]
    mid = g[(r >= 0.10 * min(h, w)) & (r <= 0.35 * min(h, w))]
    hf = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return [
        float(np.median(outer)), float(np.std(outer)), float(np.median(core)),
        float(np.median(mid)), float(np.median(core) - np.median(outer)),
        float(hf), float((g > 0.99).mean()), float((g < 0.01).mean()), float(arc.mean()),
    ]


def summarize(m, files, n, size, rng):
    picked = rng.sample(files, min(n, len(files))) if len(files) > n else files
    rows = []
    for p in picked:
        try:
            rows.append(features(m, Path(p), size))
        except Exception:
            pass
    if not rows:
        return None, 0
    return np.median(np.array(rows), axis=0), len(rows)


def default_populations():
    hard = set()
    try:
        for line in open(HARD_NEG):
            s = line.strip()
            if s:
                hard.add(Path(s).stem)
    except Exception:
        pass

    search_all = [p for p in glob.glob(SEARCH + "/*.npy") if not Path(p).name.startswith("._")]
    pops = {
        "旧 sim 正样本": glob.glob(SIM + "/cosmos_lens_*.npy"),
        "旧 sim 负样本": glob.glob(SIM + "/cosmos_nonlens_*.npy"),
        "真实 COWLS 透镜": sorted(glob.glob(REAL + "/*.npy")),
        "真实 43k 候选": search_all,
    }
    hn = [p for p in search_all if Path(p).stem in hard]
    if hn:
        pops["真实 hard negative"] = hn
    return pops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--n-sample", type=int, default=150)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-mode", default="percentile_asinh", choices=["percentile_asinh", "bg_sigma"])
    ap.add_argument("--extra", action="append", default=[],
                    help='Extra population as "label:glob". Repeatable.')
    ap.add_argument("--reference", default="真实 COWLS 透镜",
                    help="Population that the relative-gap table is measured against.")
    args = ap.parse_args()

    m = load_detector()
    m.set_norm_mode(args.norm_mode)
    rng = random.Random(args.seed)

    pops = default_populations()
    for spec in args.extra:
        if ":" not in spec:
            raise SystemExit(f'--extra must look like "label:glob", got: {spec}')
        label, pattern = spec.split(":", 1)
        matched = sorted(glob.glob(pattern))
        if not matched:
            print(f"[WARN] no files matched for {label}: {pattern}")
            continue
        pops[label] = matched

    print(f"归一化: {args.norm_mode}   每群体采样: {args.n_sample}   图像尺寸: {args.size}")
    print()
    width = max(len(k) for k in pops) + 2
    print(" " * width + "".join(f"{k:>10}" for k in KEYS))
    print("-" * (width + 10 * len(KEYS)))

    results = {}
    for name, files in pops.items():
        med, n = summarize(m, files, args.n_sample, args.size, rng)
        if med is None:
            print(f"{name:<{width}}(无可用文件)")
            continue
        results[name] = med
        print(f"{name:<{width}}" + "".join(f"{v:>10.4f}" for v in med))

    print()
    print("列含义: " + ", ".join(f"{k}={LABELS[k]}" for k in KEYS))

    if args.reference in results:
        ref = results[args.reference]
        print()
        print(f"与「{args.reference}」的相对差距  |a-b|/(|a|+|b|), 越小越接近:")
        for name, med in results.items():
            if name == args.reference:
                continue
            gap = np.abs(med - ref) / (np.abs(med) + np.abs(ref) + 1e-9)
            print(f"  {name:<{width}}" + "".join(f"{v:>10.3f}" for v in gap))


if __name__ == "__main__":
    main()
