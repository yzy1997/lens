#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
jwst_cowls_54k_lens_cam_detector.py

Weakly supervised JWST/COSMOS-Web strong-lens candidate detector.

核心思想：
1. 用 COWLS / real_cowls_lenses 作为 weak positive；
2. 从 /work/yang/54k_cw_candidates 随机抽样作为 weak negative；
3. 训练 image-level classifier，而不是直接训练无 GT 的 U-Net mask；
4. 对 54k 全量推理，输出 lens probability 排名；
5. 用 CAM + arcness prior 给出近似 lens 位置，不把它称为人工 ground truth mask。

推荐首次运行：
python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_cowls_54k_lens_cam_detector_cached_rgb.py \
  --mode all \
  --pos-dir /work/yang/cosmos-web/real_cowls_lenses \
  --pos-rgb-dir /work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb \
  --search-dir /work/yang/54k_cw_candidates \
  --search-rgb-dir /work/yang/54k_rgb_preview/rgb \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/jwst_54k_lens_cam_results \
  --input-mode rgb_arc \
  --epochs 50 \
  --batch-size 128 \
  --infer-batch-size 256 \
  --neg-train-size 1000 \  少量负样本的推理1000个
  --val-ratio 0.10 \
  --num-workers 8 \
  --cuda 1 \
  --amp \
  --require-rgb-cache \
  --rgb-origin-lower \
  --save-top-k 500 \
  --print-every 20

只推理：
python -u /home/yangz2/code/glaxy_classification/jwst-classification/src/jwst_cowls_54k_lens_cam_detector_cached_rgb.py \
  --mode infer \
  --weights /work/yang/cosmos-web/jwst_54k_lens_cam_results/best_lens_camnet.pt \
  --search-dir /work/yang/54k_cw_candidates \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/jwst_54k_lens_cam_infer \
  --cuda 1 \
  --save-top-k 500
"""

import os
import csv
import math
import argparse
import random
import heapq
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    from scipy.ndimage import gaussian_filter, binary_opening, binary_closing, binary_dilation, label
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# =========================================================
# 1. Basic utils
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def list_npy_files(folder: Path, pattern: str) -> List[Path]:
    files = sorted(Path(folder).glob(pattern))
    files = [p for p in files if not p.name.startswith("._") and p.suffix == ".npy"]
    return files


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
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
    img = img.astype(np.float32)
    img = np.where(np.isfinite(img), img, np.nan)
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


def load_4band_npy(npy_path: Path) -> np.ndarray:
    """
    Load 4-band npy and convert to [H, W, 4].
    Supported shapes: [4,H,W], [H,W,4], [1,4,H,W], [1,H,W,4], [H,4,W].
    """
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 3:
        raise ValueError(f"Unsupported ndim {arr.ndim} for {npy_path}: shape={arr.shape}")

    if arr.shape[0] == 4:
        arr = np.moveaxis(arr, 0, -1)
    elif arr.shape[-1] == 4:
        pass
    elif arr.shape[1] == 4:
        arr = np.moveaxis(arr, 1, -1)
    else:
        raise ValueError(f"Cannot identify 4-band axis for {npy_path}: shape={arr.shape}")

    return arr.astype(np.float32)


def resize_hw_or_hwc(arr: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """Resize [H,W] or [H,W,C] using PIL."""
    mode = Image.NEAREST if is_mask else Image.BILINEAR
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32))
        im = im.resize((size, size), mode)
        return np.asarray(im).astype(np.float32)

    if arr.ndim == 3:
        outs = []
        for c in range(arr.shape[-1]):
            im = Image.fromarray(arr[..., c].astype(np.float32))
            im = im.resize((size, size), mode)
            outs.append(np.asarray(im).astype(np.float32))
        return np.stack(outs, axis=-1).astype(np.float32)

    raise ValueError(f"Unsupported shape for resize: {arr.shape}")


def make_rgb_from_4band(arr4: np.ndarray) -> np.ndarray:
    """
    Synthesize RGB from 4 bands.
    Assumed band order: [F115W, F150W, F277W, F444W].
    """
    f115 = arr4[..., 0]
    f150 = arr4[..., 1]
    f277 = arr4[..., 2]
    f444 = arr4[..., 3]

    red = f444
    green = 0.65 * f277 + 0.35 * f150
    blue = 0.70 * f150 + 0.30 * f115

    r = robust_asinh_normalize(red)
    g = robust_asinh_normalize(green)
    b = robust_asinh_normalize(blue)
    return np.dstack([r, g, b]).astype(np.float32)


def find_rgb_path(rgb_dir: Optional[Path], npy_path: Path) -> Optional[Path]:
    """
    Find a cached RGB png that corresponds to an npy file.

    Supported names:
        272_4band.npy             -> 272_4band_rgb.png
        COSJxxx_4band_stack.npy   -> COSJxxx_4band_stack_rgb.png
    """
    if rgb_dir is None or str(rgb_dir) == "" or not Path(rgb_dir).exists():
        return None
    rgb_dir = Path(rgb_dir)
    candidates = [
        rgb_dir / f"{npy_path.stem}_rgb.png",
        rgb_dir / f"{npy_path.stem}.png",
        rgb_dir / f"{npy_path.name}_rgb.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_rgb_png(rgb_path: Path, size: int, rgb_origin_lower: bool = False) -> np.ndarray:
    """Load cached RGB png.

    If the png was saved by matplotlib.pyplot.imsave(..., origin='lower'),
    it is vertically flipped relative to the original numpy array. Set
    rgb_origin_lower=True to flip it back when using it together with 4-band npy.
    """
    img = Image.open(rgb_path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    arr = (np.asarray(img).astype(np.float32) / 255.0).astype(np.float32)
    if rgb_origin_lower:
        arr = np.flipud(arr).copy()
    return arr


def load_rgb_or_make(
    npy_path: Path,
    arr4_resized: Optional[np.ndarray],
    rgb_dir: Optional[Path],
    size: int,
    require_rgb_cache: bool = False,
    rgb_origin_lower: bool = False,
) -> np.ndarray:
    rgb_path = find_rgb_path(rgb_dir, npy_path)
    if rgb_path is not None:
        return load_rgb_png(rgb_path, size=size, rgb_origin_lower=rgb_origin_lower)

    if require_rgb_cache:
        raise FileNotFoundError(
            f"Cached RGB not found for {npy_path.name} in {rgb_dir}. "
            f"Expected something like {npy_path.stem}_rgb.png"
        )

    if arr4_resized is None:
        arr4_resized = load_4band_npy(npy_path)
        arr4_resized = resize_hw_or_hwc(arr4_resized, size, is_mask=False)

    return make_rgb_from_4band(arr4_resized)


def build_input_arrays(
    path: Path,
    img_size: int,
    input_mode: str,
    rgb_dir: Optional[Path] = None,
    require_rgb_cache: bool = False,
    rgb_origin_lower: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build model input x, display RGB, and arcness map.

    For input_mode in [rgb, rgb_arc], this function can use only cached RGB
    and skip loading the 4-band npy, which is much faster for full 54k training.
    For input_mode in [4band, both, both_arc], the 4-band npy is still loaded.
    """
    need_4band = input_mode in ["4band", "both", "both_arc"]
    arr4 = None
    arr4_norm = None

    if need_4band:
        arr4 = load_4band_npy(path)
        arr4 = resize_hw_or_hwc(arr4, img_size, is_mask=False)
        arr4_norm = np.stack([robust_asinh_normalize(arr4[..., i]) for i in range(4)], axis=-1).astype(np.float32)

    rgb = load_rgb_or_make(
        path,
        arr4_resized=arr4,
        rgb_dir=rgb_dir,
        size=img_size,
        require_rgb_cache=require_rgb_cache,
        rgb_origin_lower=rgb_origin_lower,
    )

    if input_mode in ["rgb_arc", "both_arc"]:
        arc = make_arcness_prior(rgb)
    else:
        arc = np.zeros((img_size, img_size), dtype=np.float32)

    if input_mode == "rgb":
        x = rgb
    elif input_mode == "rgb_arc":
        x = np.concatenate([rgb, arc[..., None]], axis=-1)
    elif input_mode == "4band":
        x = arr4_norm
    elif input_mode == "both":
        x = np.concatenate([rgb, arr4_norm], axis=-1)
    elif input_mode == "both_arc":
        x = np.concatenate([rgb, arr4_norm, arc[..., None]], axis=-1)
    else:
        raise ValueError(input_mode)

    return x.astype(np.float32), rgb.astype(np.float32), arc.astype(np.float32)


def save_gray_png(arr: np.ndarray, out_path: Path):
    ensure_dir(out_path.parent)
    arr = normalize01(arr)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def save_rgb_png(arr: np.ndarray, out_path: Path):
    ensure_dir(out_path.parent)
    arr = np.nan_to_num(arr)
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Overlay heat map on RGB. Red/yellow means stronger positive evidence."""
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h = normalize01(heat)[..., None]
    heat_rgb = np.zeros_like(rgb)
    heat_rgb[..., 0] = h[..., 0]
    heat_rgb[..., 1] = 0.65 * h[..., 0]
    a = alpha * h
    out = rgb * (1.0 - a) + heat_rgb * a
    return np.clip(out, 0.0, 1.0)


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    m = (mask > 0).astype(np.float32)[..., None]
    color = np.zeros_like(rgb)
    color[..., 0] = 1.0
    out = rgb * (1.0 - alpha * m) + color * (alpha * m)
    return np.clip(out, 0.0, 1.0)


# =========================================================
# 2. Arcness prior, used only as an astrophysical heuristic
# =========================================================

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
    r_inner = inner_ratio * min(h, w)
    r_outer = outer_ratio * min(h, w)
    return ((rr >= r_inner) & (rr <= r_outer)).astype(np.float32)


def make_arcness_prior(
    rgb: np.ndarray,
    inner_ratio: float = 0.055,
    outer_ratio: float = 0.48,
    residual_weight: float = 0.70,
    blue_weight: float = 0.30,
) -> np.ndarray:
    """
    Continuous arc-like prior map.
    It is NOT ground truth. It only encodes: annulus + high-pass residual + blue excess.
    """
    rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w, _ = rgb.shape
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cy, cx = estimate_center(gray)
    ann = make_annulus_mask(h, w, cy, cx, inner_ratio, outer_ratio)

    if SCIPY_AVAILABLE:
        smooth_bg = gaussian_filter(gray, sigma=max(4.0, h / 25.0))
        residual = gray - smooth_bg
    else:
        residual = gray - float(np.mean(gray))

    # Only positive fine structures.
    res = np.maximum(residual, 0.0)
    res = normalize01(res)

    # Blue excess can capture blue arcs, but should not dominate.
    blue_excess = rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1])
    blue = normalize01(np.maximum(blue_excess, 0.0))

    prior = residual_weight * res + blue_weight * blue
    prior = prior * ann

    # Remove extremely dim background fluctuation.
    if ann.sum() > 10:
        valid_gray = gray[ann > 0]
        floor = np.percentile(valid_gray, 35.0)
        prior = prior * (gray > floor).astype(np.float32)

    return normalize01(prior).astype(np.float32)


def suppress_center_in_map(m: np.ndarray, rgb: np.ndarray, suppress_ratio: float) -> np.ndarray:
    if suppress_ratio <= 0:
        return m.astype(np.float32)
    h, w = m.shape
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cy, cx = estimate_center(gray)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    out = m.copy().astype(np.float32)
    out[rr < suppress_ratio * min(h, w)] = 0.0
    return out


def threshold_location_map(m: np.ndarray, percentile: float = 98.5, min_area: int = 10) -> np.ndarray:
    m = normalize01(m)
    if np.max(m) <= 0:
        return np.zeros_like(m, dtype=np.float32)
    thr = np.percentile(m[m > 0], percentile) if np.any(m > 0) else 1.0
    mask = (m >= thr).astype(bool)

    if SCIPY_AVAILABLE:
        mask = binary_opening(mask, iterations=1)
        mask = binary_closing(mask, iterations=1)
        lab, nlab = label(mask)
        filtered = np.zeros_like(mask, dtype=bool)
        for i in range(1, nlab + 1):
            comp = lab == i
            area = int(comp.sum())
            if area < min_area:
                continue
            filtered |= comp
        mask = binary_dilation(filtered, iterations=1)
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
# 3. Dataset
# =========================================================

INPUT_MODES = ["rgb", "rgb_arc", "4band", "both", "both_arc"]


def input_channels(input_mode: str) -> int:
    if input_mode == "rgb":
        return 3
    if input_mode == "rgb_arc":
        return 4
    if input_mode == "4band":
        return 4
    if input_mode == "both":
        return 7
    if input_mode == "both_arc":
        return 8
    raise ValueError(f"Unknown input_mode: {input_mode}")


class LensClassificationDataset(Dataset):
    def __init__(
        self,
        items: List[Dict],
        img_size: int = 256,
        input_mode: str = "rgb_arc",
        pos_rgb_dir: Optional[Path] = None,
        search_rgb_dir: Optional[Path] = None,
        require_rgb_cache: bool = False,
        rgb_origin_lower: bool = False,
        augment: bool = False,
        center_dropout_prob: float = 0.0,
    ):
        self.items = list(items)
        self.img_size = int(img_size)
        self.input_mode = input_mode
        self.pos_rgb_dir = Path(pos_rgb_dir) if pos_rgb_dir else None
        self.search_rgb_dir = Path(search_rgb_dir) if search_rgb_dir else None
        self.require_rgb_cache = bool(require_rgb_cache)
        self.rgb_origin_lower = bool(rgb_origin_lower)
        self.augment = bool(augment)
        self.center_dropout_prob = float(center_dropout_prob)
        assert input_mode in INPUT_MODES

    def __len__(self):
        return len(self.items)

    def _load_arrays(self, path: Path, source: str):
        rgb_dir = self.pos_rgb_dir if source == "pos" else self.search_rgb_dir
        x, rgb, arc = build_input_arrays(
            path=path,
            img_size=self.img_size,
            input_mode=self.input_mode,
            rgb_dir=rgb_dir,
            require_rgb_cache=self.require_rgb_cache,
            rgb_origin_lower=self.rgb_origin_lower,
        )
        return x, rgb, arc

    def _augment(self, x: np.ndarray, rgb: np.ndarray, arc: np.ndarray):
        if random.random() < 0.5:
            x = np.flip(x, axis=1).copy()
            rgb = np.flip(rgb, axis=1).copy()
            arc = np.flip(arc, axis=1).copy()
        if random.random() < 0.5:
            x = np.flip(x, axis=0).copy()
            rgb = np.flip(rgb, axis=0).copy()
            arc = np.flip(arc, axis=0).copy()
        k = random.randint(0, 3)
        if k > 0:
            x = np.rot90(x, k, axes=(0, 1)).copy()
            rgb = np.rot90(rgb, k, axes=(0, 1)).copy()
            arc = np.rot90(arc, k, axes=(0, 1)).copy()

        # Mild intensity jitter.
        if random.random() < 0.5:
            scale = random.uniform(0.85, 1.15)
            shift = random.uniform(-0.03, 0.03)
            x = np.clip(x * scale + shift, 0.0, 1.0)

        # Central dropout: discourage the classifier from relying only on the bright central lens galaxy.
        if self.center_dropout_prob > 0 and random.random() < self.center_dropout_prob:
            h, w = x.shape[:2]
            gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            cy, cx = estimate_center(gray)
            yy, xx = np.mgrid[0:h, 0:w]
            ratio = random.uniform(0.055, 0.13)
            rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            m = rr < ratio * min(h, w)
            factor = random.uniform(0.15, 0.55)
            x[m, :] *= factor

        return x, rgb, arc

    def __getitem__(self, idx: int):
        item = self.items[idx]
        path = Path(item["path"])
        source = item.get("source", "neg")
        label_value = float(item["label"])

        x, rgb, arc = self._load_arrays(path, source=source)
        if self.augment:
            x, rgb, arc = self._augment(x, rgb, arc)

        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1)).float(),
            "label": torch.tensor([label_value], dtype=torch.float32),
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "arc": torch.from_numpy(arc[None, ...]).float(),
            "name": path.stem,
            "path": str(path),
            "source": source,
        }


class LensSearchDataset(Dataset):
    def __init__(
        self,
        files: List[Path],
        img_size: int = 256,
        input_mode: str = "rgb_arc",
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
        assert input_mode in INPUT_MODES

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        path = Path(self.files[idx])
        x, rgb, arc = build_input_arrays(
            path=path,
            img_size=self.img_size,
            input_mode=self.input_mode,
            rgb_dir=self.search_rgb_dir,
            require_rgb_cache=self.require_rgb_cache,
            rgb_origin_lower=self.rgb_origin_lower,
        )

        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1)).float(),
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "arc": torch.from_numpy(arc[None, ...]).float(),
            "name": path.stem,
            "path": str(path),
        }


# =========================================================
# 4. CAM classifier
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


class LensCAMNet(nn.Module):
    """
    GAP-based classifier. Since the final classifier is linear after global average pooling,
    we can compute a class activation map without backprop.
    """
    def __init__(self, in_ch: int = 8, base: int = 32, dropout: float = 0.20):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNAct(in_ch, base),
            ConvBNAct(base, base),
            nn.MaxPool2d(2),

            ConvBNAct(base, base * 2),
            ConvBNAct(base * 2, base * 2),
            nn.MaxPool2d(2),

            ConvBNAct(base * 2, base * 4),
            ConvBNAct(base * 4, base * 4),
            nn.MaxPool2d(2),

            ConvBNAct(base * 4, base * 8),
            ConvBNAct(base * 8, base * 8),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base * 8, 1)

    def forward(self, x, return_fmap: bool = False):
        fmap = self.features(x)
        feat = self.pool(fmap).flatten(1)
        feat = self.dropout(feat)
        logits = self.fc(feat)
        if return_fmap:
            return logits, fmap
        return logits


def make_cam_from_fmap(model: LensCAMNet, fmap: torch.Tensor, out_size: int) -> torch.Tensor:
    """Return CAM maps in [B,1,H,W], normalized per sample."""
    w = model.fc.weight[0].detach()  # [C]
    cam = torch.einsum("bchw,c->bhw", fmap.detach(), w)
    cam = F.relu(cam).unsqueeze(1)
    cam = F.interpolate(cam, size=(out_size, out_size), mode="bilinear", align_corners=False)

    b = cam.shape[0]
    flat = cam.view(b, -1)
    mn = flat.min(dim=1)[0].view(b, 1, 1, 1)
    mx = flat.max(dim=1)[0].view(b, 1, 1, 1)
    cam = (cam - mn) / (mx - mn + 1e-6)
    return cam.clamp(0, 1)


# =========================================================
# 5. Train / validation
# =========================================================

def split_list(files: List[Path], val_ratio: float, seed: int) -> Tuple[List[Path], List[Path]]:
    files = list(files)
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_ratio)) if len(files) > 1 else 0
    return files[n_val:], files[:n_val]


def make_train_items(args) -> Tuple[List[Dict], List[Dict]]:
    pos_dir = Path(args.pos_dir)
    search_dir = Path(args.search_dir)

    pos_files = list_npy_files(pos_dir, args.pos_pattern)
    neg_files_all = list_npy_files(search_dir, args.search_pattern)

    if len(pos_files) == 0:
        raise RuntimeError(f"No positive npy files found in {pos_dir} with pattern {args.pos_pattern}")
    if len(neg_files_all) == 0:
        raise RuntimeError(f"No 54k/search npy files found in {search_dir} with pattern {args.search_pattern}")

    rng = random.Random(args.seed)
    rng.shuffle(neg_files_all)
    n_neg = min(int(args.neg_train_size), len(neg_files_all))
    neg_files = neg_files_all[:n_neg]

    pos_train, pos_val = split_list(pos_files, args.val_ratio, args.seed)
    neg_train, neg_val = split_list(neg_files, args.val_ratio, args.seed + 11)

    train_items = [{"path": str(p), "label": 1.0, "source": "pos"} for p in pos_train]
    train_items += [{"path": str(p), "label": 0.0, "source": "neg"} for p in neg_train]

    val_items = [{"path": str(p), "label": 1.0, "source": "pos"} for p in pos_val]
    val_items += [{"path": str(p), "label": 0.0, "source": "neg"} for p in neg_val]

    rng.shuffle(train_items)
    rng.shuffle(val_items)

    print(f"[INFO] positive COWLS files: {len(pos_files)}")
    print(f"[INFO] 54k/search files: {len(neg_files_all)}")
    print(f"[INFO] sampled weak negatives for training+validation: {len(neg_files)}")
    print(f"[INFO] train positives: {len(pos_train)}, train weak negatives: {len(neg_train)}")
    print(f"[INFO] val positives: {len(pos_val)}, val weak negatives: {len(neg_val)}")
    print("[WARN] 54k negatives are weak negatives. A few true lenses may exist in them.")

    return train_items, val_items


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


def make_balanced_sampler(items: List[Dict], samples_per_epoch: int = 0) -> WeightedRandomSampler:
    labels = np.array([int(it["label"]) for it in items])
    n_pos = max(int((labels == 1).sum()), 1)
    n_neg = max(int((labels == 0).sum()), 1)
    weights = np.where(labels == 1, 1.0 / n_pos, 1.0 / n_neg).astype(np.float64)
    if samples_per_epoch <= 0:
        samples_per_epoch = 2 * max(n_pos, n_neg)
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=samples_per_epoch, replacement=True)


def train(args, device: torch.device) -> str:
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    train_items, val_items = make_train_items(args)

    train_ds = LensClassificationDataset(
        train_items,
        img_size=args.img_size,
        input_mode=args.input_mode,
        pos_rgb_dir=Path(args.pos_rgb_dir) if args.pos_rgb_dir else None,
        search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
        require_rgb_cache=args.require_rgb_cache,
        rgb_origin_lower=args.rgb_origin_lower,
        augment=True,
        center_dropout_prob=args.center_dropout_prob,
    )
    val_ds = LensClassificationDataset(
        val_items,
        img_size=args.img_size,
        input_mode=args.input_mode,
        pos_rgb_dir=Path(args.pos_rgb_dir) if args.pos_rgb_dir else None,
        search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
        require_rgb_cache=args.require_rgb_cache,
        rgb_origin_lower=args.rgb_origin_lower,
        augment=False,
        center_dropout_prob=0.0,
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

    model = LensCAMNet(
        in_ch=input_channels(args.input_mode),
        base=args.base_channels,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    best_f1 = -1.0
    best_path = out_dir / "best_lens_camnet.pt"
    last_path = out_dir / "last_lens_camnet.pt"
    log_path = out_dir / "train_log.csv"

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_acc", "val_precision", "val_recall", "val_f1", "tp", "tn", "fp", "fn"])

    print(f"[INFO] input_mode: {args.input_mode}, in_channels={input_channels(args.input_mode)}")
    print(f"[INFO] pos_rgb_dir: {args.pos_rgb_dir}")
    print(f"[INFO] search_rgb_dir: {args.search_rgb_dir}")
    print(f"[INFO] require_rgb_cache: {args.require_rgb_cache}")
    print(f"[INFO] rgb_origin_lower: {args.rgb_origin_lower}")
    print(f"[INFO] device: {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

            if args.print_every > 0 and step % args.print_every == 0:
                print(
                    f"[TRAIN] epoch {epoch:03d}/{args.epochs}, "
                    f"step {step:04d}/{len(train_loader)}, "
                    f"loss={float(loss.item()):.4f}",
                    flush=True,
                )

        scheduler.step()
        train_loss = train_loss_sum / max(train_count, 1)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        all_probs = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                logits = model(x)
                loss = criterion(logits, y)

                probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                labels = y.detach().cpu().numpy().reshape(-1)
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.tolist())

                bs = x.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_count += bs

        val_loss = val_loss_sum / max(val_count, 1)
        metrics = binary_metrics(np.array(all_probs), np.array(all_labels), thr=args.eval_thr)
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"lr={lr_now:.2e}, train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"val_acc={metrics['acc']:.4f}, val_p={metrics['precision']:.4f}, "
            f"val_r={metrics['recall']:.4f}, val_f1={metrics['f1']:.4f}"
        )

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, lr_now, train_loss, val_loss,
                metrics["acc"], metrics["precision"], metrics["recall"], metrics["f1"],
                metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"],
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

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(ckpt, best_path)
            print(f"[SAVE] best checkpoint updated: {best_path}")

    print(f"[DONE] training finished. Best val_f1={best_f1:.4f}")
    print(f"[INFO] best weights: {best_path}")
    return str(best_path)


# =========================================================
# 6. Inference on 54k
# =========================================================

def tensor_chw_to_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def combine_cam_arc(cam: np.ndarray, arc: np.ndarray, rgb: np.ndarray, args) -> np.ndarray:
    cam = normalize01(cam)
    arc = normalize01(arc)
    if args.suppress_center_ratio > 0:
        cam = suppress_center_in_map(cam, rgb, args.suppress_center_ratio)
        arc = suppress_center_in_map(arc, rgb, args.suppress_center_ratio)
    combined = (1.0 - args.arc_fusion_weight) * cam + args.arc_fusion_weight * arc
    return normalize01(combined)


def infer(args, device: torch.device, weights_path: Optional[str] = None):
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

    model = LensCAMNet(in_ch=input_channels(input_mode), base=base_channels, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    search_dir = Path(args.search_dir)
    files = list_npy_files(search_dir, args.search_pattern)
    if args.max_infer > 0:
        files = files[:args.max_infer]
    if len(files) == 0:
        raise RuntimeError(f"No npy files found in {search_dir} with pattern {args.search_pattern}")

    ds = LensSearchDataset(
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

    score_csv = out_dir / "lens_scores_54k.csv"
    records = []

    print(f"[INFO] inference files: {len(files)}")
    print(f"[INFO] weights: {weights_path}")
    print(f"[INFO] input_mode from checkpoint: {input_mode}, img_size={img_size}")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            x = batch["image"].to(device, non_blocking=True)
            logits, fmap = model(x, return_fmap=True)
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            cams = make_cam_from_fmap(model, fmap, out_size=img_size).detach().cpu().numpy()[:, 0]

            rgb_batch = batch["rgb"].detach().cpu()
            arc_batch = batch["arc"].detach().cpu().numpy()[:, 0]
            names = batch["name"]
            paths = batch["path"]

            for i in range(len(names)):
                rgb = tensor_chw_to_hwc(rgb_batch[i])
                arc = arc_batch[i]
                cam = cams[i]
                combined = combine_cam_arc(cam, arc, rgb, args)
                loc_mask = threshold_location_map(combined, percentile=args.loc_percentile, min_area=args.loc_min_area)
                x_peak, y_peak, x_cent, y_cent = peak_and_centroid(combined)

                cam_top = topk_mean_np(cam, ratio=0.01)
                arc_top = topk_mean_np(arc, ratio=0.01)
                comb_top = topk_mean_np(combined, ratio=0.01)
                area_ratio = float(loc_mask.mean())

                # Ranking score: classifier probability dominates; localization confidence is auxiliary.
                if args.rank_by == "prob":
                    rank_score = float(probs[i])
                elif args.rank_by == "prob_combined":
                    rank_score = float(probs[i]) * (0.5 + 0.5 * comb_top)
                else:
                    rank_score = float(comb_top)

                records.append({
                    "name": str(names[i]),
                    "npy_path": str(paths[i]),
                    "lens_prob": float(probs[i]),
                    "rank_score": float(rank_score),
                    "cam_top1pct": float(cam_top),
                    "arcness_top1pct": float(arc_top),
                    "combined_top1pct": float(comb_top),
                    "loc_mask_area_ratio": float(area_ratio),
                    "x_peak": int(x_peak),
                    "y_peak": int(y_peak),
                    "x_centroid_top5pct": float(x_cent),
                    "y_centroid_top5pct": float(y_cent),
                })

            if (batch_idx + 1) % args.print_every == 0:
                done = min((batch_idx + 1) * args.infer_batch_size, len(files))
                print(f"[INFER] processed {done}/{len(files)}")

    records.sort(key=lambda r: r["rank_score"], reverse=True)

    with open(score_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "rank", "name", "npy_path", "lens_prob", "rank_score",
            "cam_top1pct", "arcness_top1pct", "combined_top1pct",
            "loc_mask_area_ratio", "x_peak", "y_peak", "x_centroid_top5pct", "y_centroid_top5pct",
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


def load_single_for_visual(
    path: Path,
    img_size: int,
    input_mode: str,
    search_rgb_dir: Optional[Path] = None,
    require_rgb_cache: bool = False,
    rgb_origin_lower: bool = False,
):
    x, rgb, arc = build_input_arrays(
        path=path,
        img_size=img_size,
        input_mode=input_mode,
        rgb_dir=search_rgb_dir,
        require_rgb_cache=require_rgb_cache,
        rgb_origin_lower=rgb_origin_lower,
    )
    xt = torch.from_numpy(x.transpose(2, 0, 1))[None].float()
    return xt, rgb, arc


def save_top_visuals(args, model, top_records: List[Dict], device, input_mode: str, img_size: int, out_dir: Path):
    vis_dir = out_dir / "top_candidates_visuals"
    ensure_dir(vis_dir)
    model.eval()

    print(f"[INFO] saving top-{len(top_records)} visualizations to {vis_dir}")

    with torch.no_grad():
        for rank, rec in enumerate(top_records, start=1):
            path = Path(rec["npy_path"])
            name = rec["name"]
            xt, rgb, arc = load_single_for_visual(
                path,
                img_size,
                input_mode,
                search_rgb_dir=Path(args.search_rgb_dir) if args.search_rgb_dir else None,
                require_rgb_cache=args.require_rgb_cache,
                rgb_origin_lower=args.rgb_origin_lower,
            )
            xt = xt.to(device)
            logits, fmap = model(xt, return_fmap=True)
            prob = float(torch.sigmoid(logits)[0, 0].detach().cpu().item())
            cam = make_cam_from_fmap(model, fmap, out_size=img_size)[0, 0].detach().cpu().numpy()
            combined = combine_cam_arc(cam, arc, rgb, args)
            loc_mask = threshold_location_map(combined, percentile=args.loc_percentile, min_area=args.loc_min_area)

            prefix = f"rank{rank:04d}_prob{prob:.4f}_{name}"
            save_rgb_png(rgb, vis_dir / f"{prefix}_rgb.png")
            save_gray_png(cam, vis_dir / f"{prefix}_cam.png")
            save_gray_png(arc, vis_dir / f"{prefix}_arcness.png")
            save_gray_png(combined, vis_dir / f"{prefix}_combined.png")
            save_gray_png(loc_mask, vis_dir / f"{prefix}_loc_mask.png")
            save_rgb_png(heat_overlay(rgb, combined, alpha=0.60), vis_dir / f"{prefix}_combined_overlay.png")
            save_rgb_png(mask_overlay(rgb, loc_mask, alpha=0.55), vis_dir / f"{prefix}_mask_overlay.png")

    print(f"[INFO] top candidate visuals saved: {vis_dir}")


# =========================================================
# 7. Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=str, default="all", choices=["train", "infer", "all"])

    # Positive COWLS data
    parser.add_argument("--pos-dir", type=str, default="/work/yang/cosmos-web/real_cowls_lenses")
    parser.add_argument("--pos-rgb-dir", type=str, default="/work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb")
    parser.add_argument("--pos-pattern", type=str, default="*_4band_stack.npy")

    # 54k search / weak negative data
    parser.add_argument("--search-dir", type=str, default="/work/yang/54k_cw_candidates")
    parser.add_argument("--search-rgb-dir", type=str, default="/work/yang/54k_rgb_preview/rgb", help="cached RGB directory for 54k/search npy files")
    parser.add_argument("--search-pattern", type=str, default="*_4band.npy")
    parser.add_argument("--require-rgb-cache", action="store_true", help="raise an error if a cached RGB png is missing")
    parser.add_argument("--rgb-origin-lower", action="store_true", help="use this if cached PNGs were saved with matplotlib imsave(..., origin='lower')")

    parser.add_argument("--output", type=str, default="/work/yang/cosmos-web/jwst_54k_lens_cam_results")
    parser.add_argument("--weights", type=str, default="")

    parser.add_argument("--input-mode", type=str, default="rgb_arc", choices=INPUT_MODES)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.20)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--neg-train-size", type=int, default=4000, help="number of 54k samples used as weak negatives")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--samples-per-epoch", type=int, default=0, help="0 means 2*max(n_pos,n_neg) with balanced sampler")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--center-dropout-prob", type=float, default=0.30)
    parser.add_argument("--eval-thr", type=float, default=0.50)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", help="use mixed precision on CUDA")

    # Inference
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--max-infer", type=int, default=0, help="0 means all files; useful for quick test")
    parser.add_argument("--save-top-k", type=int, default=300)
    parser.add_argument("--rank-by", type=str, default="prob", choices=["prob", "prob_combined", "combined"])
    parser.add_argument("--print-every", type=int, default=20)

    # Localization map
    parser.add_argument("--arc-fusion-weight", type=float, default=0.35, help="combined=(1-w)*CAM+w*arcness")
    parser.add_argument("--suppress-center-ratio", type=float, default=0.055, help="suppress bright central galaxy in localization map")
    parser.add_argument("--loc-percentile", type=float, default=98.5)
    parser.add_argument("--loc-min-area", type=int, default=10)

    # System
    parser.add_argument("--cuda", type=int, default=0, help="GPU id, e.g. --cuda 0; use --cuda -1 for CPU")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.cuda >= 0 and torch.cuda.is_available():
        if args.cuda >= torch.cuda.device_count():
            raise RuntimeError(f"Requested cuda:{args.cuda}, but only {torch.cuda.device_count()} CUDA devices are visible.")
        device = torch.device(f"cuda:{args.cuda}")
        torch.backends.cudnn.benchmark = True
        print(f"[INFO] using CUDA device: cuda:{args.cuda}")
        print(f"[INFO] GPU name: {torch.cuda.get_device_name(args.cuda)}")
    else:
        device = torch.device("cpu")
        print("[WARN] using CPU.")

    best_weights = None
    if args.mode in ["train", "all"]:
        best_weights = train(args, device)

    if args.mode in ["infer", "all"]:
        infer(args, device, weights_path=best_weights)


if __name__ == "__main__":
    main()
