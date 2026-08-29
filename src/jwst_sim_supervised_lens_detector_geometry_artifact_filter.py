#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jwst_sim_supervised_lens_detector_elliptical.py

Supervised JWST/COSMOS-Web strong-lens detector using simulated labels and
simulated lens-position masks, then inference only on elliptical/early-type
candidates selected by SE++_source_id.

Why this version is different from the previous weak CAM detector
----------------------------------------------------------------
1. Positive / negative labels are read directly from simulated file names:
      cosmos_lens_XXXXXX.npy     -> label 1
      cosmos_nonlens_XXXXXX.npy  -> label 0

2. Lens-position supervision is built from the simulated intermediate images:
      jpg_rgb/intermediate_lens_sources/
      jpg_rgb/intermediate_lens_only/
      jpg_rgb/intermediate_sources_only/

   By default, the code uses intermediate_sources_only because it usually provides the cleanest
   position supervision for the lensed background source / arc signal.
   The model input can still be the full simulated image, while the mask target
   is taken from sources_only.

3. The model is multi-task:
      image-level classification: lens / non-lens
      pixel-level segmentation: approximate lens/arcs mask

4. Inference is restricted to the early-type/elliptical ID list:
      /home/yangz2/code/glaxy_classification/jwst-classification/data/
      elliptical_ids_by_redshift/elliptical_source_ids.txt

Typical usage
-------------
Train + infer:

python -u jwst_sim_supervised_lens_detector_elliptical.py \
  --mode all \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical \
  --input-mode rgb_arc \
  --mask-kind intermediate_sources_only \
  --epochs 50 \
  --batch-size 64 \
  --infer-batch-size 128 \
  --cuda 0 \
  --amp \
  --save-top-k 500

Only inference with trained weights:

python -u jwst_sim_supervised_lens_detector_elliptical.py \
  --mode infer \
  --weights /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical/best_sim_lens_multitask.pt \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --elliptical-id-file /home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical_infer \
  --cuda 0 \
  --save-top-k 500
"""

import os
import re
import csv
import math
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    from scipy.ndimage import gaussian_filter, binary_opening, binary_closing, binary_dilation, label as cc_label
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# =========================================================
# 1. Basic utils
# =========================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_valid_data_file(p: Path) -> bool:
    """Ignore AppleDouble files such as ._xxx.npy/.jpg."""
    return (not p.name.startswith("._")) and p.is_file()


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def topk_mean_np(x: np.ndarray, ratio: float = 0.01) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return 0.0
    k = max(1, int(ratio * x.size))
    return float(np.mean(np.partition(x, -k)[-k:]))


def robust_asinh_normalize(
    img: np.ndarray,
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
) -> np.ndarray:
    """Astronomical image normalization: percentile clipping + asinh stretch."""
    img = np.asarray(img, dtype=np.float32)
    valid = img[np.isfinite(img)]
    if valid.size < 10:
        return np.zeros_like(img, dtype=np.float32)

    lo, hi = np.nanpercentile(valid, [pmin, pmax])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(img, dtype=np.float32)

    x = (img - lo) / (hi - lo)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    if stretch > 0:
        x = np.arcsinh(stretch * x) / np.arcsinh(stretch)
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def resize_2d(arr: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    mode = Image.NEAREST if nearest else Image.BILINEAR
    im = Image.fromarray(np.asarray(arr, dtype=np.float32))
    im = im.resize((size, size), mode)
    return np.asarray(im).astype(np.float32)


def resize_hwc(arr: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    if arr.ndim == 2:
        return resize_2d(arr, size=size, nearest=nearest)[..., None]
    outs = [resize_2d(arr[..., c], size=size, nearest=nearest) for c in range(arr.shape[-1])]
    return np.stack(outs, axis=-1).astype(np.float32)


def load_npy_hwc(npy_path: Path) -> np.ndarray:
    """
    Load npy and convert to [H, W, C].
    Supports common shapes:
      [H,W], [H,W,C], [C,H,W], [1,C,H,W], [1,H,W,C].
    """
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr[..., None].astype(np.float32)

    if arr.ndim != 3:
        raise ValueError(f"Unsupported npy shape for {npy_path}: {arr.shape}")

    # Most JWST stacks use 4 bands. Identify channel axis.
    if arr.shape[-1] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = arr
    elif arr.shape[0] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 0, -1)
    elif arr.shape[1] in [1, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 1, -1)
    else:
        # Fallback: assume last axis is channel
        hwc = arr

    return hwc.astype(np.float32)


def make_rgb_from_hwc(arr: np.ndarray) -> np.ndarray:
    """
    Synthesize RGB from npy data.
    If 4-band data are available, assumed order is:
        [F115W, F150W, F277W, F444W]
    """
    arr = np.asarray(arr, dtype=np.float32)

    if arr.ndim == 2:
        gray = robust_asinh_normalize(arr)
        return np.dstack([gray, gray, gray]).astype(np.float32)

    if arr.shape[-1] >= 4:
        f115 = arr[..., 0]
        f150 = arr[..., 1]
        f277 = arr[..., 2]
        f444 = arr[..., 3]
        red = f444
        green = 0.65 * f277 + 0.35 * f150
        blue = 0.70 * f150 + 0.30 * f115
        return np.dstack([
            robust_asinh_normalize(red),
            robust_asinh_normalize(green),
            robust_asinh_normalize(blue),
        ]).astype(np.float32)

    if arr.shape[-1] == 3:
        return np.stack([robust_asinh_normalize(arr[..., i]) for i in range(3)], axis=-1).astype(np.float32)

    gray = robust_asinh_normalize(arr[..., 0])
    return np.dstack([gray, gray, gray]).astype(np.float32)


def save_gray_png(arr: np.ndarray, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    arr = normalize01(arr)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def save_rgb_png(arr: np.ndarray, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.60) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    h = normalize01(heat)[..., None]
    heat_rgb = np.zeros_like(rgb)
    heat_rgb[..., 0] = h[..., 0]
    heat_rgb[..., 1] = 0.65 * h[..., 0]
    a = alpha * h
    return np.clip(rgb * (1.0 - a) + heat_rgb * a, 0.0, 1.0)


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    m = (mask > 0).astype(np.float32)[..., None]
    color = np.zeros_like(rgb)
    color[..., 0] = 1.0
    return np.clip(rgb * (1.0 - alpha * m) + color * (alpha * m), 0.0, 1.0)


# =========================================================
# 2. Name matching and file discovery
# =========================================================

EPOCH_RE = re.compile(r"_epoch\d+$")


def strip_epoch(stem: str) -> str:
    return EPOCH_RE.sub("", stem)


def parse_sim_kind(path: Path) -> Optional[str]:
    stem = strip_epoch(path.stem)
    if stem.startswith("cosmos_lens_"):
        return "lens"
    if stem.startswith("cosmos_nonlens_"):
        return "nonlens"
    return None


def sim_group_key(path: Path) -> str:
    """
    Group original and epoch-augmented files together to avoid train/val leakage.
    """
    return strip_epoch(path.stem)


def find_existing_file(folder: Path, stem: str, exts: Tuple[str, ...]) -> Optional[Path]:
    for ext in exts:
        p = folder / f"{stem}{ext}"
        if p.exists() and is_valid_data_file(p):
            return p
    return None


def find_rgb_for_sim(npy_path: Path, sim_rgb_dir: Path) -> Optional[Path]:
    """
    Match:
      npy/cosmos_lens_000397.npy
      jpg_rgb/cosmos_lens_000397.jpg
    """
    stem = npy_path.stem
    candidates = [
        find_existing_file(sim_rgb_dir, stem, (".jpg", ".jpeg", ".png")),
        find_existing_file(sim_rgb_dir, strip_epoch(stem), (".jpg", ".jpeg", ".png")),
    ]
    for c in candidates:
        if c is not None:
            return c
    return None


def find_mask_component_for_sim(
    npy_path: Path,
    sim_rgb_dir: Path,
    mask_kind: str,
) -> Optional[Path]:
    """
    Find the intermediate component used as segmentation supervision.

    mask_kind choices:
      intermediate_lens_sources
      intermediate_lens_only
      intermediate_sources_only
      auto

    In many lens simulations, intermediate_lens_sources is the best target for
    arcs/lensed-source localization. If your data define lens_only as the arc
    component, use --mask-kind intermediate_lens_only.
    """
    stem_list = [npy_path.stem, strip_epoch(npy_path.stem)]
    kind_order = []
    if mask_kind == "auto":
        kind_order = ["intermediate_lens_sources", "intermediate_lens_only", "intermediate_sources_only"]
    else:
        kind_order = [mask_kind]

    for kind in kind_order:
        folder = sim_rgb_dir / kind
        if not folder.exists():
            continue
        for stem in stem_list:
            p = find_existing_file(folder, stem, (".jpg", ".jpeg", ".png"))
            if p is not None:
                return p
    return None


def list_sim_npy_files(sim_npy_dir: Path, include_epochs: bool = True) -> List[Path]:
    files = []
    for p in sorted(sim_npy_dir.glob("cosmos_*.npy")):
        if not is_valid_data_file(p):
            continue
        kind = parse_sim_kind(p)
        if kind not in ["lens", "nonlens"]:
            continue
        if (not include_epochs) and ("_epoch" in p.stem):
            continue
        files.append(p)
    return files


def split_by_group(
    files: List[Path],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for p in files:
        groups.setdefault(sim_group_key(p), []).append(p)

    keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(len(keys) * val_ratio)) if len(keys) > 1 else 0
    val_keys = set(keys[:n_val])

    train_files, val_files = [], []
    for key, group_files in groups.items():
        if key in val_keys:
            val_files.extend(group_files)
        else:
            train_files.extend(group_files)
    return sorted(train_files), sorted(val_files)



def resolve_hard_negative_path(token: str, search_dir: Path) -> Optional[Path]:
    """
    Resolve one hard-negative entry to an existing npy file.

    The entry can be:
      - an absolute npy path
      - a relative npy path
      - a filename stem such as 589943_4band
      - a source id such as 589943
    """
    token = str(token).strip()
    if not token:
        return None
    token = token.strip('"').strip("'")

    candidates = []
    q = Path(token)
    if q.is_absolute():
        candidates.append(q)
    else:
        candidates.append(Path.cwd() / q)
        candidates.append(search_dir / q)

    if not token.endswith('.npy'):
        candidates.append(search_dir / f"{token}.npy")
        candidates.append(search_dir / f"{token}_4band.npy")
        candidates.append(search_dir / f"{token.replace('_rgb', '')}.npy")
        candidates.append(search_dir / f"{token.replace('_rgb', '')}_4band.npy")

    # If token includes rank/prob prefix but contains a source id, try numeric groups.
    nums = re.findall(r"\d+", token)
    for n in nums:
        candidates.append(search_dir / f"{n}_4band.npy")
        candidates.append(search_dir / f"{n}.npy")

    seen = set()
    for c in candidates:
        c = Path(c)
        if str(c) in seen:
            continue
        seen.add(str(c))
        if c.exists() and is_valid_data_file(c) and c.suffix == '.npy':
            return c
    return None


def read_hard_negative_items(args) -> List[Dict]:
    """
    Read curated or mined false positives as real-domain hard negatives.

    Recommended workflow:
      1) Run inference once.
      2) Manually inspect top_elliptical_candidates_visuals.
      3) Put false-positive npy paths / source ids / names into a txt file.
      4) Retrain with --hard-negative-list that file.

    You may also pass the previous elliptical_lens_scores.csv and take top-K rows
    as provisional hard negatives, but manual curation is safer.
    """
    search_dir = Path(args.search_dir)
    items: List[Dict] = []
    paths: List[Path] = []

    def add_token(tok: str):
        pp = resolve_hard_negative_path(tok, search_dir)
        if pp is not None:
            paths.append(pp)

    # Manual txt list: one item per line. Accepted columns: path/name/source_id.
    if getattr(args, 'hard_negative_list', ''):
        list_path = Path(args.hard_negative_list)
        if list_path.exists():
            with open(list_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    add_token(re.split(r"[,\s]+", line)[0])
        else:
            print(f"[WARN] hard-negative list not found: {list_path}")

    # CSV from previous inference. Uses npy_path if available, otherwise name/source_id.
    if getattr(args, 'hard_negative_csv', ''):
        csv_path = Path(args.hard_negative_csv)
        if csv_path.exists():
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if args.hard_negative_min_prob > 0:
                def prob_ok(row):
                    try:
                        return float(row.get('lens_prob', 0.0)) >= float(args.hard_negative_min_prob)
                    except Exception:
                        return False
                rows = [r for r in rows if prob_ok(r)]
            if args.hard_negative_top_k > 0:
                rows = rows[:args.hard_negative_top_k]
            for row in rows:
                tok = row.get('npy_path') or row.get('path') or row.get('name') or row.get('source_id') or ''
                add_token(tok)
        else:
            print(f"[WARN] hard-negative CSV not found: {csv_path}")

    # Deduplicate and cap.
    unique = []
    seen = set()
    for pp in paths:
        key = str(pp.resolve()) if pp.exists() else str(pp)
        if key not in seen:
            seen.add(key)
            unique.append(pp)
    if args.hard_negative_max > 0:
        unique = unique[:args.hard_negative_max]

    repeat = max(1, int(getattr(args, 'hard_negative_repeat', 1)))
    for pp in unique:
        for _ in range(repeat):
            items.append({
                'path': str(pp),
                'label': 0.0,
                'kind': 'hard_negative',
                'domain': 'real_hard_negative',
            })

    if items:
        print(f"[INFO] loaded hard negatives: unique={len(unique)}, repeated_train_items={len(items)}")
    return items

def make_sim_items(args) -> Tuple[List[Dict], List[Dict]]:
    sim_npy_dir = Path(args.sim_npy_dir) if args.sim_npy_dir else Path(args.sim_root) / "npy"
    sim_rgb_dir = Path(args.sim_rgb_dir) if args.sim_rgb_dir else Path(args.sim_root) / "jpg_rgb"

    files = list_sim_npy_files(sim_npy_dir, include_epochs=args.include_epochs)
    if len(files) == 0:
        raise RuntimeError(f"No simulated npy files found in {sim_npy_dir}")

    lens_files = [p for p in files if parse_sim_kind(p) == "lens"]
    nonlens_files = [p for p in files if parse_sim_kind(p) == "nonlens"]

    if args.max_lens_train > 0:
        lens_files = lens_files[:args.max_lens_train]
    if args.max_nonlens_train > 0:
        nonlens_files = nonlens_files[:args.max_nonlens_train]

    lens_train, lens_val = split_by_group(lens_files, args.val_ratio, args.seed)
    non_train, non_val = split_by_group(nonlens_files, args.val_ratio, args.seed + 17)

    def to_items(paths: List[Path], label: float) -> List[Dict]:
        items = []
        for p in paths:
            items.append({
                "path": str(p),
                "label": float(label),
                "kind": parse_sim_kind(p),
            })
        return items

    train_items = to_items(lens_train, 1.0) + to_items(non_train, 0.0)
    val_items = to_items(lens_val, 1.0) + to_items(non_val, 0.0)

    hard_neg_items = read_hard_negative_items(args)
    if hard_neg_items:
        train_items += hard_neg_items

    rng = random.Random(args.seed)
    rng.shuffle(train_items)
    rng.shuffle(val_items)

    print(f"[INFO] sim_npy_dir: {sim_npy_dir}")
    print(f"[INFO] sim_rgb_dir: {sim_rgb_dir}")
    print(f"[INFO] simulated lens files: {len(lens_files)}")
    print(f"[INFO] simulated nonlens files: {len(nonlens_files)}")
    print(f"[INFO] train lens/nonlens: {len(lens_train)}/{len(non_train)}")
    print(f"[INFO] val lens/nonlens: {len(lens_val)}/{len(non_val)}")
    if hard_neg_items:
        print(f"[INFO] train hard negatives: {len(hard_neg_items)}")
    print(f"[INFO] include_epochs: {args.include_epochs}; split is grouped by base id to avoid leakage.")
    print(f"[INFO] mask_kind: {args.mask_kind}")

    return train_items, val_items


# =========================================================
# 3. Image, mask and arcness
# =========================================================

def load_rgb_image(path: Path, size: int, flipud: bool = False) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    im = im.resize((size, size), Image.BILINEAR)
    arr = np.asarray(im).astype(np.float32) / 255.0
    if flipud:
        arr = np.flipud(arr).copy()
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def load_rgb_from_npy(path: Path, size: int) -> np.ndarray:
    arr = load_npy_hwc(path)
    arr = resize_hwc(arr, size=size, nearest=False)
    return make_rgb_from_hwc(arr)


def load_search_rgb_or_npy(
    npy_path: Path,
    size: int,
    rgb_dir: Optional[Path],
    require_rgb_cache: bool = False,
    rgb_origin_lower: bool = False,
) -> np.ndarray:
    """
    Match 54k candidate npy to cached RGB:
      123_4band.npy -> 123_4band_rgb.png
      123_4band.npy -> 123_4band.png
      123_4band.npy -> 123.png
    """
    if rgb_dir is not None and rgb_dir.exists():
        candidates = [
            rgb_dir / f"{npy_path.stem}_rgb.png",
            rgb_dir / f"{npy_path.stem}.png",
            rgb_dir / f"{strip_epoch(npy_path.stem)}.png",
            rgb_dir / f"{npy_path.stem}.jpg",
            rgb_dir / f"{strip_epoch(npy_path.stem)}.jpg",
        ]
        for p in candidates:
            if p.exists() and is_valid_data_file(p):
                return load_rgb_image(p, size=size, flipud=rgb_origin_lower)

    if require_rgb_cache:
        raise FileNotFoundError(f"Cached RGB not found for {npy_path} in {rgb_dir}")

    return load_rgb_from_npy(npy_path, size=size)


def load_sim_rgb_or_npy(
    npy_path: Path,
    sim_rgb_dir: Path,
    size: int,
    require_rgb_cache: bool = False,
    rgb_origin_lower: bool = False,
    sim_input_source: str = "npy",
) -> np.ndarray:
    """
    Load simulated model input.

    Use --sim-input-source npy by default because the JPG files in this dataset
    can be five-panel diagnostic montages. The npy file gives a square image
    consistent with real 54k inference inputs.
    """
    if sim_input_source == "npy":
        return load_rgb_from_npy(npy_path, size=size)

    rgb_path = find_rgb_for_sim(npy_path, sim_rgb_dir)
    if rgb_path is not None:
        return load_rgb_image(rgb_path, size=size, flipud=rgb_origin_lower)

    if require_rgb_cache and sim_input_source == "jpg":
        raise FileNotFoundError(f"Sim RGB not found for {npy_path.name} under {sim_rgb_dir}")

    return load_rgb_from_npy(npy_path, size=size)


def estimate_center(gray: np.ndarray) -> Tuple[int, int]:
    h, w = gray.shape
    if SCIPY_AVAILABLE:
        smooth = gaussian_filter(gray, sigma=max(2.0, h / 40.0))
        cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
    else:
        cy, cx = h // 2, w // 2
    return int(cy), int(cx)


def make_annulus_mask(h: int, w: int, cy: int, cx: int, inner_ratio: float, outer_ratio: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return ((rr >= inner_ratio * min(h, w)) & (rr <= outer_ratio * min(h, w))).astype(np.float32)


def make_arcness_prior(
    rgb: np.ndarray,
    inner_ratio: float = 0.055,
    outer_ratio: float = 0.48,
) -> np.ndarray:
    """
    Heuristic extra channel. It is NOT used as ground truth.
    It only encodes annulus + high-pass residual + blue excess.
    """
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    h, w, _ = rgb.shape
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cy, cx = estimate_center(gray)
    ann = make_annulus_mask(h, w, cy, cx, inner_ratio, outer_ratio)

    if SCIPY_AVAILABLE:
        smooth_bg = gaussian_filter(gray, sigma=max(4.0, h / 25.0))
        residual = gray - smooth_bg
    else:
        residual = gray - float(np.mean(gray))

    res = normalize01(np.maximum(residual, 0.0))
    blue = normalize01(np.maximum(rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1]), 0.0))
    prior = (0.70 * res + 0.30 * blue) * ann

    if ann.sum() > 10:
        floor = np.percentile(gray[ann > 0], 35.0)
        prior = prior * (gray > floor).astype(np.float32)

    return normalize01(prior).astype(np.float32)



def load_component_gray_panel(component_path: Path, size: int, mask_panel: str = "all_bands_max") -> np.ndarray:
    """
    Load a simulated intermediate component and extract the panel used as mask source.

    Some component JPGs are five-panel montages:
      F115W | F150W | F277W | F444W | RGB

    For position supervision, all_bands_max combines the first four science-band
    panels. This avoids training on the decorative montage layout while preserving
    arc/source locations.
    """
    im = Image.open(component_path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    h, w = arr.shape[:2]

    is_montage = (w / max(h, 1)) > 2.5
    if is_montage:
        panel_w = w // 5
        panels = []
        for k in range(5):
            x0 = k * panel_w
            x1 = (k + 1) * panel_w if k < 4 else w
            panel = arr[:, x0:x1, :]
            panels.append(panel)

        panel_map = {
            "f115w": 0,
            "f150w": 1,
            "f277w": 2,
            "f444w": 3,
            "rgb": 4,
        }
        mp = mask_panel.lower()
        if mp == "all_bands_max":
            grays = [np.max(panels[k], axis=-1) for k in range(4)]
            gray = np.max(np.stack(grays, axis=0), axis=0)
        elif mp in panel_map:
            gray = np.max(panels[panel_map[mp]], axis=-1)
        else:
            gray = np.max(arr, axis=-1)
    else:
        gray = np.max(arr, axis=-1)

    gray = resize_2d(gray, size=size, nearest=False)
    return normalize01(gray)


def component_to_soft_mask(
    component_path: Path,
    size: int,
    mask_percentile: float = 60.0,
    mask_min_value: float = 0.03,
    dilate_iter: int = 1,
    mask_panel: str = "all_bands_max",
) -> np.ndarray:
    """
    Convert a simulated intermediate component image to a soft lens-source mask.

    Default target is the lensed background source / arcs from sources_only.
    If the file is a five-panel montage, only the selected panel(s) are used.
    """
    gray = load_component_gray_panel(component_path, size=size, mask_panel=mask_panel)

    pos = gray[gray > 1e-4]
    if pos.size < 5:
        return np.zeros((size, size), dtype=np.float32)

    thr = max(float(mask_min_value), float(np.percentile(pos, mask_percentile)))
    support = gray >= thr

    if SCIPY_AVAILABLE:
        support = binary_opening(support, iterations=1)
        support = binary_closing(support, iterations=1)
        if dilate_iter > 0:
            support = binary_dilation(support, iterations=dilate_iter)

    soft = gray * support.astype(np.float32)
    return normalize01(soft).astype(np.float32)

def build_input(rgb: np.ndarray, input_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if input_mode == "rgb":
        return rgb.astype(np.float32), np.zeros(rgb.shape[:2], dtype=np.float32)
    if input_mode == "rgb_arc":
        arc = make_arcness_prior(rgb)
        x = np.concatenate([rgb, arc[..., None]], axis=-1)
        return x.astype(np.float32), arc.astype(np.float32)
    raise ValueError(f"Unsupported input_mode: {input_mode}. This script currently supports rgb/rgb_arc.")


def binary_mask_from_prob(prob_map: np.ndarray, percentile: float = 98.0, min_area: int = 8) -> np.ndarray:
    m = normalize01(prob_map)
    if np.max(m) <= 0:
        return np.zeros_like(m, dtype=np.float32)
    vals = m[m > 0]
    if vals.size == 0:
        return np.zeros_like(m, dtype=np.float32)
    thr = np.percentile(vals, percentile)
    mask = m >= thr

    if SCIPY_AVAILABLE:
        mask = binary_opening(mask, iterations=1)
        mask = binary_closing(mask, iterations=1)
        lab, nlab = cc_label(mask)
        keep = np.zeros_like(mask, dtype=bool)
        for i in range(1, nlab + 1):
            comp = lab == i
            if int(comp.sum()) >= int(min_area):
                keep |= comp
        if min_area > 0:
            mask = keep
        mask = binary_dilation(mask, iterations=1)

    return mask.astype(np.float32)


def peak_and_centroid(m: np.ndarray) -> Tuple[int, int, float, float]:
    m = normalize01(m)
    h, w = m.shape
    y_peak, x_peak = np.unravel_index(np.argmax(m), m.shape)
    positive = m > np.percentile(m, 95.0)
    if np.any(positive):
        weights = m * positive.astype(np.float32)
        s = float(weights.sum())
        if s > 1e-8:
            yy, xx = np.mgrid[0:h, 0:w]
            y_cent = float((yy * weights).sum() / s)
            x_cent = float((xx * weights).sum() / s)
        else:
            y_cent, x_cent = float(y_peak), float(x_peak)
    else:
        y_cent, x_cent = float(y_peak), float(x_peak)
    return int(x_peak), int(y_peak), float(x_cent), float(y_cent)


# =========================================================
# 3b. Geometry-aware scoring for real-domain false-positive suppression
# =========================================================

def safe_sigmoid_like(x: float, center: float, scale: float) -> float:
    try:
        return float(1.0 / (1.0 + math.exp(-(x - center) / max(scale, 1e-6))))
    except Exception:
        return 0.0


def triangular_annulus_score(r: float, inner: float, outer: float) -> float:
    """1 inside the preferred annulus, smoothly decays outside."""
    if inner <= r <= outer:
        return 1.0
    if r < inner:
        return max(0.0, r / max(inner, 1e-6))
    return max(0.0, 1.0 - (r - outer) / max(0.25, 1.0 - outer))


def compute_lens_geometry_metrics(
    rgb: np.ndarray,
    seg_prob: np.ndarray,
    seg_mask: np.ndarray,
    inner_ratio: float = 0.06,
    outer_ratio: float = 0.48,
    central_ratio: float = 0.08,
    max_mask_area_ratio: float = 0.045,
    min_component_area: int = 8,
    artifact_border_ratio: float = 0.06,
    max_good_distance_ratio: float = 0.34,
    artifact_elongation_thr: float = 7.0,
    artifact_line_length_thr: float = 0.32,
    artifact_thinness_thr: float = 0.13,
    artifact_edge_overlap_thr: float = 0.18,
) -> Dict[str, float]:
    """
    Compute hand-crafted geometry metrics to demote common false positives:
      - edge-on disks: large elongated mask through/near galaxy body
      - compact blue galaxies / close pairs: round compact components
      - bright isolated sources: compact, non-tangential, non-annular sources

    Good lens candidates should have a localized mask in an annulus around the
    central lens galaxy, with elongated/tangential morphology and limited central
    overlap.
    """
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    seg = normalize01(seg_prob)
    mask = np.asarray(seg_mask > 0, dtype=bool)
    h, w = seg.shape
    size = float(min(h, w))

    if mask.sum() == 0:
        return {
            "geometry_score": 0.0,
            "geometry_penalty": 0.20,
            "central_overlap": 0.0,
            "total_mask_area_ratio": 0.0,
            "n_components": 0,
            "best_tangent_score": 0.0,
            "best_elongation": 0.0,
            "best_distance_ratio": 0.0,
            "best_compactness": 0.0,
            "artifact_streak_score": 0.0,
            "edge_overlap": 0.0,
            "best_line_length_ratio": 0.0,
            "best_thinness_ratio": 0.0,
            "distance_penalty": 1.0,
            "artifact_penalty": 1.0,
        }

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cy, cx = estimate_center(gray)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    central = rr < central_ratio * size
    central_overlap = float((mask & central).sum() / max(mask.sum(), 1))
    total_area_ratio = float(mask.mean())

    if SCIPY_AVAILABLE:
        lab, nlab = cc_label(mask)
    else:
        lab = mask.astype(np.int32)
        nlab = 1

    best_score = 0.0
    best_tangent = 0.0
    best_elong = 0.0
    best_dist = 0.0
    best_compact = 0.0
    valid_components = 0
    compact_round_components = 0
    max_streak_score = 0.0
    max_edge_overlap = 0.0
    best_line_length = 0.0
    best_thinness = 1.0

    for k in range(1, nlab + 1):
        comp = lab == k
        area = int(comp.sum())
        if area < int(min_component_area):
            continue
        valid_components += 1

        ys, xs = np.nonzero(comp)
        y_mean = float(np.mean(ys))
        x_mean = float(np.mean(xs))
        dy = y_mean - cy
        dx = x_mean - cx
        dist_ratio = float(math.sqrt(dx * dx + dy * dy) / size)
        ann_score = triangular_annulus_score(dist_ratio, inner_ratio, outer_ratio)

        coords = np.stack([xs - x_mean, ys - y_mean], axis=1).astype(np.float32)
        if coords.shape[0] >= 3:
            cov = np.cov(coords, rowvar=False)
            vals, vecs = np.linalg.eigh(cov + np.eye(2) * 1e-6)
            order = np.argsort(vals)[::-1]
            vals = vals[order]
            vec = vecs[:, order[0]]
            elong = float(math.sqrt(max(vals[0], 1e-6) / max(vals[1], 1e-6)))
            major_angle = float(math.atan2(vec[1], vec[0]))
            radial_angle = float(math.atan2(dy, dx)) if (abs(dx) + abs(dy)) > 1e-6 else 0.0
            tangent_score = abs(math.sin(major_angle - radial_angle))
        else:
            elong = 1.0
            tangent_score = 0.0

        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bbox_h = y1 - y0 + 1
        bbox_w = x1 - x0 + 1
        bbox_area = max(1, bbox_h * bbox_w)
        compactness = float(area / bbox_area)
        comp_area_ratio = float(area / (h * w))

        # Artifact diagnostics: satellite trails, diffraction spikes, detector streaks
        # are usually very long, very straight/thin, often close to image borders,
        # and often far from the central lens galaxy. The previous scorer rewarded
        # elongation too much, so these features were promoted as false positives.
        bbox_diag_ratio = float(math.sqrt(float(bbox_h * bbox_h + bbox_w * bbox_w)) / size)
        thinness_ratio = float(1.0 / max(elong, 1e-6))
        border_pix = (
            (ys < artifact_border_ratio * size)
            | (ys > (h - 1 - artifact_border_ratio * size))
            | (xs < artifact_border_ratio * size)
            | (xs > (w - 1 - artifact_border_ratio * size))
        )
        edge_overlap = float(border_pix.sum() / max(area, 1))
        max_edge_overlap = max(max_edge_overlap, edge_overlap)

        streak_by_shape = (
            elong >= artifact_elongation_thr
            and bbox_diag_ratio >= artifact_line_length_thr
            and thinness_ratio <= artifact_thinness_thr
        )
        streak_by_edge = (
            bbox_diag_ratio >= artifact_line_length_thr
            and edge_overlap >= artifact_edge_overlap_thr
            and thinness_ratio <= max(0.20, artifact_thinness_thr * 1.5)
        )
        far_from_lens = dist_ratio > max_good_distance_ratio
        streak_score = 0.0
        if streak_by_shape or streak_by_edge:
            streak_score = 0.55
        if (streak_by_shape or streak_by_edge) and far_from_lens:
            streak_score = max(streak_score, 0.85)
        if bbox_diag_ratio > 0.50 and edge_overlap > 0.10:
            streak_score = max(streak_score, 0.90)
        max_streak_score = max(max_streak_score, float(streak_score))
        if streak_score >= max_streak_score:
            best_line_length = bbox_diag_ratio
            best_thinness = thinness_ratio

        # Long thin features are preferred over round compact sources.
        elong_score = max(0.0, min(1.0, (elong - 1.35) / 3.5))
        roundness = min(1.0, 1.0 / max(elong, 1e-6))
        compact_round = compactness * roundness
        if compact_round > 0.45 and area < 0.010 * h * w:
            compact_round_components += 1

        # Extremely large connected masks often correspond to edge-on disks / galaxy body.
        comp_area_penalty = 1.0
        max_comp_area_ratio = max_mask_area_ratio * 0.85
        if comp_area_ratio > max_comp_area_ratio:
            comp_area_penalty = max(0.10, max_comp_area_ratio / max(comp_area_ratio, 1e-8))

        # A lens arc should be elongated and approximately tangential in the annulus.
        comp_score = ann_score * (0.25 + 0.35 * tangent_score + 0.40 * elong_score)
        comp_score *= (1.0 - 0.45 * min(1.0, compact_round))
        comp_score *= comp_area_penalty
        # Do not let a long straight trail become the best "arc" component.
        comp_score *= max(0.05, 1.0 - 0.90 * streak_score)

        if comp_score > best_score:
            best_score = float(comp_score)
            best_tangent = float(tangent_score)
            best_elong = float(elong)
            best_dist = float(dist_ratio)
            best_compact = float(compactness)

    n_components = int(valid_components)

    # Global penalties.
    area_penalty = 1.0
    if total_area_ratio > max_mask_area_ratio:
        area_penalty = max(0.08, max_mask_area_ratio / max(total_area_ratio, 1e-8))

    center_penalty = max(0.05, 1.0 - 0.85 * central_overlap)
    many_component_penalty = max(0.65, 1.0 - 0.05 * max(0, n_components - 3))
    compact_pair_penalty = max(0.60, 1.0 - 0.12 * compact_round_components)

    # Real strong-lens arcs in these cutouts should usually be close to the
    # central lens galaxy. Very far, border-touching, straight features are more
    # likely to be satellite trails, diffraction spikes, or detector artifacts.
    if best_dist <= max_good_distance_ratio:
        distance_penalty = 1.0
    else:
        distance_penalty = max(0.08, 1.0 - 2.2 * (best_dist - max_good_distance_ratio))
    artifact_penalty = max(0.04, 1.0 - max_streak_score)
    edge_penalty = max(0.08, 1.0 - 0.85 * max_edge_overlap)

    geometry_penalty = float(
        area_penalty
        * center_penalty
        * many_component_penalty
        * compact_pair_penalty
        * distance_penalty
        * artifact_penalty
        * edge_penalty
    )
    geometry_score = float(max(0.0, min(1.0, best_score * geometry_penalty)))

    return {
        "geometry_score": geometry_score,
        "geometry_penalty": geometry_penalty,
        "central_overlap": float(central_overlap),
        "total_mask_area_ratio": float(total_area_ratio),
        "n_components": float(n_components),
        "best_tangent_score": float(best_tangent),
        "best_elongation": float(best_elong),
        "best_distance_ratio": float(best_dist),
        "best_compactness": float(best_compact),
        "artifact_streak_score": float(max_streak_score),
        "edge_overlap": float(max_edge_overlap),
        "best_line_length_ratio": float(best_line_length),
        "best_thinness_ratio": float(best_thinness),
        "distance_penalty": float(distance_penalty),
        "artifact_penalty": float(artifact_penalty),
    }


def compute_rank_score(prob: float, seg_top: float, geom: Dict[str, float], rank_by: str) -> float:
    if rank_by == "prob":
        return float(prob)
    if rank_by == "prob_mask":
        return float(prob) * (0.5 + 0.5 * float(seg_top))
    # geometry-aware ranking. This is the recommended mode for real COSMOS-Web.
    geo = float(geom.get("geometry_score", 0.0))
    penalty = float(geom.get("geometry_penalty", 1.0))
    return float(prob) * (0.35 + 0.25 * float(seg_top) + 0.40 * geo) * penalty


# =========================================================
# 4. Datasets
# =========================================================

INPUT_MODES = ["rgb", "rgb_arc"]


def input_channels(input_mode: str) -> int:
    if input_mode == "rgb":
        return 3
    if input_mode == "rgb_arc":
        return 4
    raise ValueError(input_mode)


class SimLensDataset(Dataset):
    def __init__(
        self,
        items: List[Dict],
        sim_rgb_dir: Path,
        img_size: int,
        input_mode: str,
        mask_kind: str,
        require_rgb_cache: bool = False,
        rgb_origin_lower: bool = False,
        augment: bool = False,
        mask_percentile: float = 60.0,
        mask_min_value: float = 0.03,
        mask_dilate_iter: int = 1,
        mask_panel: str = "all_bands_max",
        sim_input_source: str = "npy",
        search_rgb_dir: Optional[Path] = None,
    ):
        self.items = list(items)
        self.sim_rgb_dir = Path(sim_rgb_dir)
        self.img_size = int(img_size)
        self.input_mode = input_mode
        self.mask_kind = mask_kind
        self.require_rgb_cache = bool(require_rgb_cache)
        self.rgb_origin_lower = bool(rgb_origin_lower)
        self.augment = bool(augment)
        self.mask_percentile = float(mask_percentile)
        self.mask_min_value = float(mask_min_value)
        self.mask_dilate_iter = int(mask_dilate_iter)
        self.mask_panel = str(mask_panel)
        self.sim_input_source = str(sim_input_source)
        self.search_rgb_dir = Path(search_rgb_dir) if search_rgb_dir else None

    def __len__(self):
        return len(self.items)

    def _augment(self, x: np.ndarray, rgb: np.ndarray, arc: np.ndarray, mask: np.ndarray):
        if random.random() < 0.5:
            x = np.flip(x, axis=1).copy()
            rgb = np.flip(rgb, axis=1).copy()
            arc = np.flip(arc, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        if random.random() < 0.5:
            x = np.flip(x, axis=0).copy()
            rgb = np.flip(rgb, axis=0).copy()
            arc = np.flip(arc, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
        k = random.randint(0, 3)
        if k > 0:
            x = np.rot90(x, k, axes=(0, 1)).copy()
            rgb = np.rot90(rgb, k, axes=(0, 1)).copy()
            arc = np.rot90(arc, k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()

        if random.random() < 0.65:
            scale = random.uniform(0.80, 1.20)
            shift = random.uniform(-0.04, 0.04)
            # Do not over-perturb the arcness channel if present.
            x[..., :3] = np.clip(x[..., :3] * scale + shift, 0.0, 1.0)

        if random.random() < 0.25:
            noise = np.random.normal(0.0, random.uniform(0.003, 0.015), size=x[..., :3].shape).astype(np.float32)
            x[..., :3] = np.clip(x[..., :3] + noise, 0.0, 1.0)

        return x, rgb, arc, mask

    def __getitem__(self, idx: int):
        item = self.items[idx]
        path = Path(item["path"])
        label_value = float(item["label"])

        is_hard_negative = item.get("kind", "") == "hard_negative" or item.get("domain", "") == "real_hard_negative"
        if is_hard_negative:
            rgb = load_search_rgb_or_npy(
                path,
                size=self.img_size,
                rgb_dir=self.search_rgb_dir,
                require_rgb_cache=False,
                rgb_origin_lower=self.rgb_origin_lower,
            )
        else:
            rgb = load_sim_rgb_or_npy(
                path,
                sim_rgb_dir=self.sim_rgb_dir,
                size=self.img_size,
                require_rgb_cache=self.require_rgb_cache,
                rgb_origin_lower=self.rgb_origin_lower,
                sim_input_source=self.sim_input_source,
            )

        x, arc = build_input(rgb, self.input_mode)

        if label_value > 0.5 and not is_hard_negative:
            comp_path = find_mask_component_for_sim(path, self.sim_rgb_dir, self.mask_kind)
            if comp_path is None:
                # If the component is missing, train classification but use zero mask.
                mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
                mask_found = 0
            else:
                mask = component_to_soft_mask(
                    comp_path,
                    size=self.img_size,
                    mask_percentile=self.mask_percentile,
                    mask_min_value=self.mask_min_value,
                    dilate_iter=self.mask_dilate_iter,
                    mask_panel=self.mask_panel,
                )
                mask_found = 1
        else:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.float32)
            mask_found = 1

        if self.augment:
            x, rgb, arc, mask = self._augment(x, rgb, arc, mask)

        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1)).float(),
            "label": torch.tensor([label_value], dtype=torch.float32),
            "mask": torch.from_numpy(mask[None, ...]).float(),
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "arc": torch.from_numpy(arc[None, ...]).float(),
            "name": path.stem,
            "path": str(path),
            "mask_found": torch.tensor([mask_found], dtype=torch.float32),
        }


class SearchLensDataset(Dataset):
    def __init__(
        self,
        files: List[Path],
        img_size: int,
        input_mode: str,
        search_rgb_dir: Optional[Path] = None,
        require_rgb_cache: bool = False,
        rgb_origin_lower: bool = False,
    ):
        self.files = list(files)
        self.img_size = int(img_size)
        self.input_mode = input_mode
        self.search_rgb_dir = Path(search_rgb_dir) if search_rgb_dir else None
        self.require_rgb_cache = bool(require_rgb_cache)
        self.rgb_origin_lower = bool(rgb_origin_lower)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        path = Path(self.files[idx])
        rgb = load_search_rgb_or_npy(
            path,
            size=self.img_size,
            rgb_dir=self.search_rgb_dir,
            require_rgb_cache=self.require_rgb_cache,
            rgb_origin_lower=self.rgb_origin_lower,
        )
        x, arc = build_input(rgb, self.input_mode)

        source_id = infer_source_id_from_filename(path)

        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1)).float(),
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "arc": torch.from_numpy(arc[None, ...]).float(),
            "name": path.stem,
            "path": str(path),
            "source_id": str(source_id) if source_id is not None else "",
        }


# =========================================================
# 5. Model
# =========================================================

class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3):
        super().__init__()
        pad = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNAct(in_ch, out_ch),
            ConvBNAct(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvBNAct(out_ch + skip_ch, out_ch),
            ConvBNAct(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Robust crop/pad for odd image sizes.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class LensMultiTaskNet(nn.Module):
    """
    Small U-Net encoder-decoder with:
      - classification head from bottleneck
      - segmentation head for lens/arcs localization
    """
    def __init__(self, in_ch: int = 4, base: int = 32, dropout: float = 0.20):
        super().__init__()
        self.down1 = DownBlock(in_ch, base)
        self.down2 = DownBlock(base, base * 2)
        self.down3 = DownBlock(base * 2, base * 4)

        self.bottleneck = nn.Sequential(
            ConvBNAct(base * 4, base * 8),
            ConvBNAct(base * 8, base * 8),
        )

        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base * 8, 1),
        )

        self.up3 = UpBlock(base * 8, base * 4, base * 4)
        self.up2 = UpBlock(base * 4, base * 2, base * 2)
        self.up1 = UpBlock(base * 2, base, base)
        self.seg_head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        b = self.bottleneck(x)

        cls_feat = self.cls_pool(b).flatten(1)
        cls_logit = self.cls_head(cls_feat)

        d = self.up3(b, s3)
        d = self.up2(d, s2)
        d = self.up1(d, s1)
        seg_logit = self.seg_head(d)

        return cls_logit, seg_logit


# =========================================================
# 6. Losses and metrics
# =========================================================

def soft_dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    inter = torch.sum(prob * target, dim=dims)
    denom = torch.sum(prob, dim=dims) + torch.sum(target, dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def binary_metrics(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    probs = np.asarray(probs).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(int)
    preds = (probs >= thr).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    acc = (tp + tn) / max(len(labels), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def mask_iou_at_threshold(prob: np.ndarray, target: np.ndarray, thr: float = 0.35) -> float:
    pred = prob >= thr
    gt = target >= thr
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    inter = np.logical_and(pred, gt).sum()
    return float(inter / max(union, 1))


def make_balanced_sampler(items: List[Dict], samples_per_epoch: int = 0) -> WeightedRandomSampler:
    labels = np.array([int(float(it["label"])) for it in items])
    n_pos = max(int((labels == 1).sum()), 1)
    n_neg = max(int((labels == 0).sum()), 1)
    weights = np.where(labels == 1, 1.0 / n_pos, 1.0 / n_neg).astype(np.float64)
    if samples_per_epoch <= 0:
        samples_per_epoch = 2 * max(n_pos, n_neg)
    return WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=samples_per_epoch, replacement=True)


# =========================================================
# 7. Training
# =========================================================

def train(args, device: torch.device) -> str:
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    sim_rgb_dir = Path(args.sim_rgb_dir) if args.sim_rgb_dir else Path(args.sim_root) / "jpg_rgb"

    train_items, val_items = make_sim_items(args)

    train_ds = SimLensDataset(
        train_items,
        sim_rgb_dir=sim_rgb_dir,
        img_size=args.img_size,
        input_mode=args.input_mode,
        mask_kind=args.mask_kind,
        require_rgb_cache=args.require_rgb_cache,
        rgb_origin_lower=args.rgb_origin_lower,
        augment=True,
        mask_percentile=args.mask_percentile,
        mask_min_value=args.mask_min_value,
        mask_dilate_iter=args.mask_dilate_iter,
        mask_panel=args.mask_panel,
        sim_input_source=args.sim_input_source,
        search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
    )
    val_ds = SimLensDataset(
        val_items,
        sim_rgb_dir=sim_rgb_dir,
        img_size=args.img_size,
        input_mode=args.input_mode,
        mask_kind=args.mask_kind,
        require_rgb_cache=args.require_rgb_cache,
        rgb_origin_lower=args.rgb_origin_lower,
        augment=False,
        mask_percentile=args.mask_percentile,
        mask_min_value=args.mask_min_value,
        mask_dilate_iter=args.mask_dilate_iter,
        mask_panel=args.mask_panel,
        sim_input_source=args.sim_input_source,
        search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
    )

    sampler = make_balanced_sampler(train_items, samples_per_epoch=args.samples_per_epoch)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = LensMultiTaskNet(
        in_ch=input_channels(args.input_mode),
        base=args.base_channels,
        dropout=args.dropout,
    ).to(device)

    cls_loss_fn = nn.BCEWithLogitsLoss()
    seg_bce_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    best_score = -1.0
    best_path = out_dir / "best_sim_lens_multitask.pt"
    last_path = out_dir / "last_sim_lens_multitask.pt"
    log_path = out_dir / "train_log.csv"

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "lr", "train_loss", "train_cls_loss", "train_seg_loss",
            "val_loss", "val_cls_loss", "val_seg_loss",
            "val_acc", "val_precision", "val_recall", "val_f1",
            "val_mask_iou_pos", "tp", "tn", "fp", "fn", "mask_found_ratio",
        ])

    print(f"[INFO] device: {device}")
    print(f"[INFO] input_mode={args.input_mode}; in_channels={input_channels(args.input_mode)}")
    print(f"[INFO] classification + segmentation training")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_cls_sum = 0.0
        tr_seg_sum = 0.0
        tr_count = 0

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                cls_logit, seg_logit = model(x)

                cls_loss = cls_loss_fn(cls_logit, y)
                seg_bce = seg_bce_fn(seg_logit, mask)
                seg_dice = soft_dice_loss_from_logits(seg_logit, mask)
                seg_loss = args.seg_bce_weight * seg_bce + args.seg_dice_weight * seg_dice

                loss = args.cls_loss_weight * cls_loss + args.seg_loss_weight * seg_loss

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_cls_sum += float(cls_loss.item()) * bs
            tr_seg_sum += float(seg_loss.item()) * bs
            tr_count += bs

            if args.print_every > 0 and step % args.print_every == 0:
                print(
                    f"[TRAIN] epoch {epoch:03d}/{args.epochs}, "
                    f"step {step:04d}/{len(train_loader)}, "
                    f"loss={float(loss.item()):.4f}, "
                    f"cls={float(cls_loss.item()):.4f}, seg={float(seg_loss.item()):.4f}",
                    flush=True,
                )

        scheduler.step()

        train_loss = tr_loss_sum / max(tr_count, 1)
        train_cls = tr_cls_sum / max(tr_count, 1)
        train_seg = tr_seg_sum / max(tr_count, 1)

        model.eval()
        val_loss_sum = 0.0
        val_cls_sum = 0.0
        val_seg_sum = 0.0
        val_count = 0

        all_probs, all_labels = [], []
        pos_ious = []
        mask_found_total = 0.0
        mask_found_count = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)

                cls_logit, seg_logit = model(x)

                cls_loss = cls_loss_fn(cls_logit, y)
                seg_bce = seg_bce_fn(seg_logit, mask)
                seg_dice = soft_dice_loss_from_logits(seg_logit, mask)
                seg_loss = args.seg_bce_weight * seg_bce + args.seg_dice_weight * seg_dice
                loss = args.cls_loss_weight * cls_loss + args.seg_loss_weight * seg_loss

                probs = torch.sigmoid(cls_logit).detach().cpu().numpy().reshape(-1)
                labels = y.detach().cpu().numpy().reshape(-1)
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.tolist())

                seg_prob = torch.sigmoid(seg_logit).detach().cpu().numpy()[:, 0]
                mask_np = mask.detach().cpu().numpy()[:, 0]
                for i in range(len(labels)):
                    if labels[i] > 0.5:
                        pos_ious.append(mask_iou_at_threshold(seg_prob[i], mask_np[i], thr=args.mask_eval_thr))

                mask_found_total += float(batch["mask_found"].sum().item())
                mask_found_count += int(batch["mask_found"].numel())

                bs = x.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_cls_sum += float(cls_loss.item()) * bs
                val_seg_sum += float(seg_loss.item()) * bs
                val_count += bs

        val_loss = val_loss_sum / max(val_count, 1)
        val_cls = val_cls_sum / max(val_count, 1)
        val_seg = val_seg_sum / max(val_count, 1)

        metrics = binary_metrics(np.array(all_probs), np.array(all_labels), thr=args.eval_thr)
        val_iou = float(np.mean(pos_ious)) if len(pos_ious) > 0 else 0.0
        mask_found_ratio = mask_found_total / max(mask_found_count, 1)
        lr_now = optimizer.param_groups[0]["lr"]

        # Primary selection by classification F1, tie-break by positive-mask IoU.
        score = metrics["f1"] + 0.15 * val_iou

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"lr={lr_now:.2e}, "
            f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"val_acc={metrics['acc']:.4f}, val_p={metrics['precision']:.4f}, "
            f"val_r={metrics['recall']:.4f}, val_f1={metrics['f1']:.4f}, "
            f"val_pos_mask_iou={val_iou:.4f}, mask_found={mask_found_ratio:.3f}"
        )

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, lr_now, train_loss, train_cls, train_seg,
                val_loss, val_cls, val_seg,
                metrics["acc"], metrics["precision"], metrics["recall"], metrics["f1"],
                val_iou, metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"],
                mask_found_ratio,
            ])

        ckpt = {
            "model": model.state_dict(),
            "input_mode": args.input_mode,
            "base_channels": args.base_channels,
            "img_size": args.img_size,
            "dropout": args.dropout,
            "args": vars(args),
        }
        torch.save(ckpt, last_path)

        if score > best_score:
            best_score = score
            torch.save(ckpt, best_path)
            print(f"[SAVE] best checkpoint updated: {best_path}")

    print(f"[DONE] training finished. best score={best_score:.4f}")
    print(f"[INFO] best weights: {best_path}")
    return str(best_path)


# =========================================================
# 8. Elliptical ID filtering and inference
# =========================================================

def read_elliptical_ids(id_file: Path) -> Tuple[set, set]:
    raw_set = set()
    int_set = set()
    with open(id_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # In case a csv-like file is accidentally provided, use first token.
            s = re.split(r"[,\s]+", s)[0].strip()
            if not s:
                continue
            raw_set.add(s)
            try:
                int_set.add(int(float(s)))
            except Exception:
                pass
    return raw_set, int_set


def infer_source_id_from_filename(path: Path) -> Optional[int]:
    """
    Extract a likely source id from 54k candidate names.

    Common forms:
      123456_4band.npy
      something_123456_4band.npy

    We use the longest integer group, or the first group before 4band.
    """
    stem = path.stem
    # Prefer number before _4band
    m = re.search(r"(\d+)(?=_4band)", stem)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", stem)
    if not nums:
        return None
    # Longest integer group is usually safest.
    nums = sorted(nums, key=lambda x: len(x), reverse=True)
    return int(nums[0])


def file_matches_elliptical_ids(path: Path, raw_ids: set, int_ids: set, mode: str = "auto") -> bool:
    if mode == "none":
        return True

    stem = path.stem
    if mode in ["auto", "substring"]:
        # exact-ish string matching
        candidates = [
            stem,
            stem.replace("_4band", ""),
            stem.split("_4band")[0],
        ]
        for c in candidates:
            if c in raw_ids:
                return True
        # substring fallback for more complex filenames
        for rid in raw_ids:
            if rid and rid in stem:
                return True

    if mode in ["auto", "integer"]:
        nums = re.findall(r"\d+", stem)
        for n in nums:
            try:
                if int(n) in int_ids:
                    return True
            except Exception:
                pass

    return False


def list_search_files(args) -> List[Path]:
    search_dir = Path(args.search_dir)
    files = sorted([p for p in search_dir.glob(args.search_pattern) if is_valid_data_file(p)])
    if args.max_infer > 0:
        files = files[:args.max_infer]

    print(f"[INFO] total search files before elliptical filter: {len(files)}")

    if args.id_filter_mode == "none":
        return files

    id_file = Path(args.elliptical_id_file)
    if not id_file.exists():
        raise FileNotFoundError(f"elliptical id file not found: {id_file}")

    raw_ids, int_ids = read_elliptical_ids(id_file)
    print(f"[INFO] elliptical id file: {id_file}")
    print(f"[INFO] loaded elliptical ids: raw={len(raw_ids)}, int={len(int_ids)}")

    filtered = [p for p in files if file_matches_elliptical_ids(p, raw_ids, int_ids, mode=args.id_filter_mode)]
    print(f"[INFO] search files after elliptical filter: {len(filtered)}")

    if len(filtered) == 0 and not args.allow_empty_filter_use_all:
        raise RuntimeError(
            "No search files matched the elliptical IDs. This usually means the file names do not contain "
            "SE++_source_id directly. Check one 54k filename and compare it with elliptical_source_ids.txt. "
            "You can temporarily use --id-filter-mode none or --allow-empty-filter-use-all for debugging."
        )
    if len(filtered) == 0 and args.allow_empty_filter_use_all:
        print("[WARN] zero files matched IDs; using all search files because --allow-empty-filter-use-all was set.")
        filtered = files

    return filtered


def tensor_chw_to_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def infer(args, device: torch.device, weights_path: Optional[str] = None) -> None:
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    if weights_path is None or str(weights_path) == "":
        weights_path = args.weights
    if not weights_path:
        raise RuntimeError("Infer mode requires --weights or use --mode all.")

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    ckpt = torch.load(weights_path, map_location="cpu")
    input_mode = ckpt.get("input_mode", args.input_mode)
    img_size = int(ckpt.get("img_size", args.img_size))
    base_channels = int(ckpt.get("base_channels", args.base_channels))
    dropout = float(ckpt.get("dropout", args.dropout))

    model = LensMultiTaskNet(
        in_ch=input_channels(input_mode),
        base=base_channels,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    files = list_search_files(args)
    if len(files) == 0:
        raise RuntimeError("No search files to infer.")

    ds = SearchLensDataset(
        files,
        img_size=img_size,
        input_mode=input_mode,
        search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
        require_rgb_cache=args.require_rgb_cache,
        rgb_origin_lower=args.rgb_origin_lower,
    )

    loader = DataLoader(
        ds,
        batch_size=args.infer_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    records = []
    score_csv = out_dir / "elliptical_lens_scores.csv"

    print(f"[INFO] inference files: {len(files)}")
    print(f"[INFO] weights: {weights_path}")
    print(f"[INFO] input_mode from checkpoint: {input_mode}, img_size={img_size}")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            x = batch["image"].to(device, non_blocking=True)

            cls_logit, seg_logit = model(x)
            probs = torch.sigmoid(cls_logit).detach().cpu().numpy().reshape(-1)
            seg_probs = torch.sigmoid(seg_logit).detach().cpu().numpy()[:, 0]

            names = batch["name"]
            paths = batch["path"]
            source_ids = batch["source_id"]
            rgb_batch = batch["rgb"].detach().cpu()

            for i in range(len(names)):
                seg = seg_probs[i]
                seg_mask = binary_mask_from_prob(seg, percentile=args.loc_percentile, min_area=args.loc_min_area)
                x_peak, y_peak, x_cent, y_cent = peak_and_centroid(seg)

                rgb_i = tensor_chw_to_hwc(rgb_batch[i])
                geom = compute_lens_geometry_metrics(
                    rgb_i,
                    seg,
                    seg_mask,
                    inner_ratio=args.geometry_inner_ratio,
                    outer_ratio=args.geometry_outer_ratio,
                    central_ratio=args.geometry_central_ratio,
                    max_mask_area_ratio=args.geometry_max_mask_area_ratio,
                    min_component_area=args.geometry_min_component_area,
                    artifact_border_ratio=args.artifact_border_ratio,
                    max_good_distance_ratio=args.geometry_max_good_distance_ratio,
                    artifact_elongation_thr=args.artifact_elongation_thr,
                    artifact_line_length_thr=args.artifact_line_length_thr,
                    artifact_thinness_thr=args.artifact_thinness_thr,
                    artifact_edge_overlap_thr=args.artifact_edge_overlap_thr,
                )

                seg_top = topk_mean_np(seg, ratio=0.01)
                area_ratio = float(seg_mask.mean())
                rank_score = compute_rank_score(float(probs[i]), float(seg_top), geom, args.rank_by)

                rec = {
                    "source_id": str(source_ids[i]),
                    "name": str(names[i]),
                    "npy_path": str(paths[i]),
                    "lens_prob": float(probs[i]),
                    "seg_top1pct": float(seg_top),
                    "seg_mask_area_ratio": float(area_ratio),
                    "rank_score": float(rank_score),
                    "x_peak": int(x_peak),
                    "y_peak": int(y_peak),
                    "x_centroid_top5pct": float(x_cent),
                    "y_centroid_top5pct": float(y_cent),
                }
                rec.update(geom)
                records.append(rec)

            if args.print_every > 0 and (batch_idx + 1) % args.print_every == 0:
                done = min((batch_idx + 1) * args.infer_batch_size, len(files))
                print(f"[INFER] processed {done}/{len(files)}", flush=True)

    records.sort(key=lambda r: r["rank_score"], reverse=True)

    with open(score_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "rank", "source_id", "name", "npy_path",
            "lens_prob", "seg_top1pct", "seg_mask_area_ratio",
            "geometry_score", "geometry_penalty", "central_overlap", "total_mask_area_ratio",
            "n_components", "best_tangent_score", "best_elongation", "best_distance_ratio", "best_compactness",
            "artifact_streak_score", "edge_overlap", "best_line_length_ratio", "best_thinness_ratio",
            "distance_penalty", "artifact_penalty",
            "rank_score", "x_peak", "y_peak", "x_centroid_top5pct", "y_centroid_top5pct",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, rec in enumerate(records, start=1):
            row = {"rank": rank}
            row.update(rec)
            writer.writerow(row)

    print(f"[DONE] inference finished.")
    print(f"[INFO] score CSV: {score_csv}")

    if args.save_top_k > 0:
        save_top_visuals(args, model, records[:args.save_top_k], device, input_mode=input_mode, img_size=img_size, out_dir=out_dir)


def load_one_search_for_visual(
    path: Path,
    img_size: int,
    input_mode: str,
    search_rgb_dir: Optional[Path],
    require_rgb_cache: bool,
    rgb_origin_lower: bool,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    rgb = load_search_rgb_or_npy(
        path,
        size=img_size,
        rgb_dir=search_rgb_dir,
        require_rgb_cache=require_rgb_cache,
        rgb_origin_lower=rgb_origin_lower,
    )
    x, arc = build_input(rgb, input_mode)
    xt = torch.from_numpy(x.transpose(2, 0, 1))[None].float()
    return xt, rgb, arc


def save_top_visuals(
    args,
    model: LensMultiTaskNet,
    top_records: List[Dict],
    device: torch.device,
    input_mode: str,
    img_size: int,
    out_dir: Path,
) -> None:
    vis_dir = out_dir / "top_elliptical_candidates_visuals"
    ensure_dir(vis_dir)

    print(f"[INFO] saving top-{len(top_records)} visualizations to {vis_dir}")

    model.eval()
    with torch.no_grad():
        for rank, rec in enumerate(top_records, start=1):
            path = Path(rec["npy_path"])
            name = rec["name"]
            xt, rgb, arc = load_one_search_for_visual(
                path,
                img_size=img_size,
                input_mode=input_mode,
                search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
                require_rgb_cache=args.require_rgb_cache,
                rgb_origin_lower=args.rgb_origin_lower,
            )
            xt = xt.to(device)
            cls_logit, seg_logit = model(xt)
            prob = float(torch.sigmoid(cls_logit)[0, 0].detach().cpu().item())
            seg = torch.sigmoid(seg_logit)[0, 0].detach().cpu().numpy()
            seg_mask = binary_mask_from_prob(seg, percentile=args.loc_percentile, min_area=args.loc_min_area)
            geom = compute_lens_geometry_metrics(
                rgb, seg, seg_mask,
                inner_ratio=args.geometry_inner_ratio,
                outer_ratio=args.geometry_outer_ratio,
                central_ratio=args.geometry_central_ratio,
                max_mask_area_ratio=args.geometry_max_mask_area_ratio,
                min_component_area=args.geometry_min_component_area,
            )

            prefix = f"rank{rank:04d}_prob{prob:.4f}_geo{geom['geometry_score']:.3f}_{name}"
            with open(vis_dir / f"{prefix}_geometry.txt", "w", encoding="utf-8") as gf:
                for kk, vv in geom.items():
                    gf.write(f"{kk}: {vv}\n")
            save_rgb_png(rgb, vis_dir / f"{prefix}_rgb.png")
            save_gray_png(seg, vis_dir / f"{prefix}_seg_prob.png")
            save_gray_png(seg_mask, vis_dir / f"{prefix}_seg_mask.png")
            save_gray_png(arc, vis_dir / f"{prefix}_arcness.png")
            save_rgb_png(heat_overlay(rgb, seg, alpha=0.65), vis_dir / f"{prefix}_seg_overlay.png")
            save_rgb_png(mask_overlay(rgb, seg_mask, alpha=0.55), vis_dir / f"{prefix}_mask_overlay.png")

    print(f"[INFO] top candidate visuals saved: {vis_dir}")


# =========================================================
# 9. Debug visualization for simulated masks
# =========================================================

def debug_masks(args) -> None:
    out_dir = Path(args.output) / "debug_sim_masks"
    ensure_dir(out_dir)

    sim_npy_dir = Path(args.sim_npy_dir) if args.sim_npy_dir else Path(args.sim_root) / "npy"
    sim_rgb_dir = Path(args.sim_rgb_dir) if args.sim_rgb_dir else Path(args.sim_root) / "jpg_rgb"

    lens_files = [p for p in list_sim_npy_files(sim_npy_dir, include_epochs=False) if parse_sim_kind(p) == "lens"]
    if len(lens_files) == 0:
        raise RuntimeError(f"No lens files found in {sim_npy_dir}")

    n = min(args.debug_n, len(lens_files))
    print(f"[INFO] saving {n} debug mask examples to {out_dir}")

    for p in lens_files[:n]:
        rgb = load_sim_rgb_or_npy(
            p,
            sim_rgb_dir=sim_rgb_dir,
            size=args.img_size,
            require_rgb_cache=args.require_rgb_cache,
            rgb_origin_lower=args.rgb_origin_lower,
            sim_input_source=args.sim_input_source,
        )
        comp = find_mask_component_for_sim(p, sim_rgb_dir, args.mask_kind)
        if comp is None:
            print(f"[WARN] mask component not found for {p.name}")
            mask = np.zeros((args.img_size, args.img_size), dtype=np.float32)
        else:
            mask = component_to_soft_mask(
                comp,
                size=args.img_size,
                mask_percentile=args.mask_percentile,
                mask_min_value=args.mask_min_value,
                dilate_iter=args.mask_dilate_iter,
                mask_panel=args.mask_panel,
            )

        save_rgb_png(rgb, out_dir / f"{p.stem}_rgb.png")
        save_gray_png(mask, out_dir / f"{p.stem}_target_mask.png")
        save_rgb_png(heat_overlay(rgb, mask, alpha=0.65), out_dir / f"{p.stem}_target_overlay.png")

    print("[DONE] debug masks saved.")


# =========================================================
# 10. Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=str, default="all", choices=["train", "infer", "all", "debug_masks"])

    # Simulated data root
    parser.add_argument(
        "--sim-root",
        type=str,
        default="/work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545",
        help="Root containing npy/ and jpg_rgb/",
    )
    parser.add_argument("--sim-npy-dir", type=str, default="", help="Optional override for simulated npy directory")
    parser.add_argument("--sim-rgb-dir", type=str, default="", help="Optional override for simulated jpg_rgb directory")
    parser.add_argument("--include-epochs", action="store_true", help="Use *_epochXX augmentation files too. Split is grouped by base id.")
    parser.add_argument("--max-lens-train", type=int, default=0, help="0 means all lens files")
    parser.add_argument("--max-nonlens-train", type=int, default=0, help="0 means all nonlens files")

    # Which intermediate component is used as segmentation supervision
    parser.add_argument(
        "--mask-kind",
        type=str,
        default="intermediate_sources_only",
        choices=["intermediate_lens_sources", "intermediate_lens_only", "intermediate_sources_only", "auto"],
        help="Use intermediate_sources_only by default as clean lensed-source/arc position supervision.",
    )
    parser.add_argument("--mask-panel", type=str, default="all_bands_max", choices=["all_bands_max", "f115w", "f150w", "f277w", "f444w", "rgb", "full"], help="Panel used when intermediate JPGs are five-panel montages.")
    parser.add_argument("--sim-input-source", type=str, default="npy", choices=["npy", "jpg", "auto"], help="Use npy by default to avoid training on diagnostic montage JPGs.")
    parser.add_argument("--mask-percentile", type=float, default=60.0)
    parser.add_argument("--mask-min-value", type=float, default=0.03)
    parser.add_argument("--mask-dilate-iter", type=int, default=1)
    parser.add_argument("--mask-eval-thr", type=float, default=0.35)
    parser.add_argument("--debug-n", type=int, default=20)

    # 54k elliptical search
    parser.add_argument("--search-dir", type=str, default="/work/yang/54k_cw_candidates")
    parser.add_argument("--search-rgb-dir", type=str, default="/work/yang/54k_rgb_preview/rgb")
    parser.add_argument("--search-pattern", type=str, default="*_4band.npy")
    parser.add_argument(
        "--elliptical-id-file",
        type=str,
        default="/home/yangz2/code/glaxy_classification/jwst-classification/data/elliptical_ids_by_redshift/elliptical_source_ids.txt",
    )
    parser.add_argument("--id-filter-mode", type=str, default="auto", choices=["auto", "substring", "integer", "none"])
    parser.add_argument("--allow-empty-filter-use-all", action="store_true")

    # Hard negative mining from real high-score false positives
    parser.add_argument("--hard-negative-list", type=str, default="", help="Txt file with curated false-positive paths/names/source_ids, one per line.")
    parser.add_argument("--hard-negative-csv", type=str, default="", help="Previous elliptical_lens_scores.csv; top rows can be used as provisional hard negatives.")
    parser.add_argument("--hard-negative-top-k", type=int, default=0, help="Use only first K rows from hard-negative CSV. 0 means all selected rows.")
    parser.add_argument("--hard-negative-max", type=int, default=0, help="Cap unique hard negatives. 0 means no cap.")
    parser.add_argument("--hard-negative-min-prob", type=float, default=0.0, help="When reading CSV, keep rows with lens_prob >= this value.")
    parser.add_argument("--hard-negative-repeat", type=int, default=2, help="Repeat curated hard negatives in training set to strengthen suppression.")

    # Output / checkpoint
    parser.add_argument("--output", type=str, default="/home/yangz2/code/glaxy_classification/jwst-classification/results/sim_supervised_lens_elliptical")
    parser.add_argument("--weights", type=str, default="")

    # Model
    parser.add_argument("--input-mode", type=str, default="rgb_arc", choices=INPUT_MODES)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.20)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--samples-per-epoch", type=int, default=0, help="0 means balanced 2*max(n_pos,n_neg)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cls-loss-weight", type=float, default=1.0)
    parser.add_argument("--seg-loss-weight", type=float, default=0.7)
    parser.add_argument("--seg-bce-weight", type=float, default=0.5)
    parser.add_argument("--seg-dice-weight", type=float, default=0.5)
    parser.add_argument("--eval-thr", type=float, default=0.50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")

    # Inference
    parser.add_argument("--infer-batch-size", type=int, default=128)
    parser.add_argument("--max-infer", type=int, default=0, help="0 means all")
    parser.add_argument("--save-top-k", type=int, default=500)
    parser.add_argument("--rank-by", type=str, default="geometry", choices=["prob", "prob_mask", "geometry"], help="geometry is recommended for real COSMOS-Web reranking.")
    parser.add_argument("--loc-percentile", type=float, default=98.0)
    parser.add_argument("--loc-min-area", type=int, default=8)
    parser.add_argument("--geometry-inner-ratio", type=float, default=0.06)
    parser.add_argument("--geometry-outer-ratio", type=float, default=0.48)
    parser.add_argument("--geometry-central-ratio", type=float, default=0.08)
    parser.add_argument("--geometry-max-mask-area-ratio", type=float, default=0.045)
    parser.add_argument("--geometry-min-component-area", type=int, default=8)
    parser.add_argument("--geometry-max-good-distance-ratio", type=float, default=0.34, help="Demote predicted masks too far from the central lens galaxy.")
    parser.add_argument("--artifact-border-ratio", type=float, default=0.06, help="Border band used to detect edge-touching streak artifacts.")
    parser.add_argument("--artifact-elongation-thr", type=float, default=7.0, help="Very elongated connected components are likely straight artifacts.")
    parser.add_argument("--artifact-line-length-thr", type=float, default=0.32, help="Component bbox diagonal / image size threshold for long streak artifacts.")
    parser.add_argument("--artifact-thinness-thr", type=float, default=0.13, help="Minor/major PCA ratio threshold for thin straight artifacts.")
    parser.add_argument("--artifact-edge-overlap-thr", type=float, default=0.18, help="Fraction of a component touching the border band for artifact penalty.")
    parser.add_argument("--print-every", type=int, default=20)

    # RGB cache behavior
    parser.add_argument("--require-rgb-cache", action="store_true")
    parser.add_argument("--rgb-origin-lower", action="store_true")

    # System
    parser.add_argument("--cuda", type=int, default=0, help="GPU id; use -1 for CPU")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.cuda >= 0 and torch.cuda.is_available():
        if args.cuda >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested cuda:{args.cuda}, but only {torch.cuda.device_count()} CUDA devices are visible."
            )
        device = torch.device(f"cuda:{args.cuda}")
        torch.backends.cudnn.benchmark = True
        print(f"[INFO] using CUDA device: cuda:{args.cuda}")
        print(f"[INFO] GPU name: {torch.cuda.get_device_name(args.cuda)}")
    else:
        device = torch.device("cpu")
        print("[WARN] using CPU.")

    if args.mode == "debug_masks":
        debug_masks(args)
        return

    best_weights = None
    if args.mode in ["train", "all"]:
        best_weights = train(args, device)

    if args.mode in ["infer", "all"]:
        infer(args, device, weights_path=best_weights)


if __name__ == "__main__":
    main()
