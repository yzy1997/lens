#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mine_clean_lens_positives_v2_noisefilter.py

Mine clean simulated strong-lens positive samples from JWST/COSMOS-Web lens
simulations, with improved artifact removal and blank/noise rejection.

Main goals
----------
1. Use intermediate_sources_only as the lens/source position supervision.
2. Remove montage artifacts: top titles, panel borders, tiny colored speckles.
3. Reject meaningless/blank/noise-only images before they enter clean positives.
4. Keep clean lens systems and produce a clean_npy directory for downstream
   supervised training.

Typical usage
-------------
python -u mine_clean_lens_positives_v2_noisefilter.py \
  --sim-root /work/yang/jwst-lens-simulate/ml-quick_20251208_123521_date_20251208_123545 \
  --output /home/yangz2/code/glaxy_classification/jwst-classification/results/clean_positive_mining_v2_noisefilter \
  --mask-kind intermediate_sources_only \
  --mask-panel all_bands_max \
  --mask-percentile 88 \
  --mask-min-value 0.08 \
  --mask-dilate-iter 0 \
  --ignore-top-ratio 0.12 \
  --ignore-border-ratio 0.035 \
  --mask-remove-small-area 30 \
  --max-mask-components 6 \
  --reject-blank-rgb \
  --min-raw-snr 7.0 \
  --min-smooth-source-area-ratio 0.00025 \
  --min-mask-rgb-contrast 0.05 \
  --min-clean-score 0.28 \
  --min-mask-area-ratio 0.0005 \
  --max-mask-area-ratio 0.12 \
  --min-distance-ratio 0.015 \
  --max-central-overlap 0.70 \
  --make-clean-npy-dir \
  --include-positive-epochs \
  --include-nonlens-epochs \
  --save-visuals 300
"""

import argparse
import csv
import math
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy.ndimage import (
        gaussian_filter,
        binary_opening,
        binary_closing,
        binary_dilation,
        label as cc_label,
    )
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


EPOCH_RE = re.compile(r"_epoch\d+$")


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def is_valid_data_file(p: Path) -> bool:
    return p.is_file() and (not p.name.startswith("._"))


def strip_epoch(stem: str) -> str:
    return EPOCH_RE.sub("", stem)


def parse_sim_kind(path: Path) -> Optional[str]:
    stem = strip_epoch(path.stem)
    if stem.startswith("cosmos_lens_"):
        return "lens"
    if stem.startswith("cosmos_nonlens_"):
        return "nonlens"
    return None


def list_sim_npy_files(sim_npy_dir: Path, include_epochs: bool = True) -> List[Path]:
    files: List[Path] = []
    for p in sorted(sim_npy_dir.glob("cosmos_*.npy")):
        if not is_valid_data_file(p):
            continue
        if parse_sim_kind(p) not in ["lens", "nonlens"]:
            continue
        if (not include_epochs) and ("_epoch" in p.stem):
            continue
        files.append(p)
    return files


def find_existing_file(folder: Path, stem: str, exts: Tuple[str, ...]) -> Optional[Path]:
    for ext in exts:
        p = folder / f"{stem}{ext}"
        if p.exists() and is_valid_data_file(p):
            return p
    return None


def find_rgb_for_sim(npy_path: Path, sim_rgb_dir: Path) -> Optional[Path]:
    for stem in [npy_path.stem, strip_epoch(npy_path.stem)]:
        p = find_existing_file(sim_rgb_dir, stem, (".jpg", ".jpeg", ".png"))
        if p is not None:
            return p
    return None


def find_component_for_sim(npy_path: Path, sim_rgb_dir: Path, mask_kind: str) -> Optional[Path]:
    if mask_kind == "auto":
        kinds = ["intermediate_sources_only", "intermediate_lens_sources", "intermediate_lens_only"]
    else:
        kinds = [mask_kind]

    stems = [npy_path.stem, strip_epoch(npy_path.stem)]
    for kind in kinds:
        folder = sim_rgb_dir / kind
        if not folder.exists():
            continue
        for stem in stems:
            p = find_existing_file(folder, stem, (".jpg", ".jpeg", ".png"))
            if p is not None:
                return p
    return None


def normalize01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - mn) / (mx - mn + eps)).astype(np.float32)


def robust_asinh_normalize(img: np.ndarray, pmin: float = 0.5, pmax: float = 99.5, stretch: float = 8.0) -> np.ndarray:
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
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr[..., None].astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Unsupported npy shape for {npy_path}: {arr.shape}")

    if arr.shape[-1] in [1, 2, 3, 4, 5, 6, 7, 8]:
        hwc = arr
    elif arr.shape[0] in [1, 2, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 0, -1)
    elif arr.shape[1] in [1, 2, 3, 4, 5, 6, 7, 8]:
        hwc = np.moveaxis(arr, 1, -1)
    else:
        hwc = arr
    return hwc.astype(np.float32)


def make_rgb_from_hwc(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        g = robust_asinh_normalize(arr)
        return np.dstack([g, g, g]).astype(np.float32)
    if arr.shape[-1] >= 4:
        f115, f150, f277, f444 = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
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
    g = robust_asinh_normalize(arr[..., 0])
    return np.dstack([g, g, g]).astype(np.float32)


def load_rgb_from_npy(npy_path: Path, size: int) -> Tuple[np.ndarray, np.ndarray]:
    raw = load_npy_hwc(npy_path)
    raw_rs = resize_hwc(raw, size=size, nearest=False)
    rgb = make_rgb_from_hwc(raw_rs)
    return rgb, raw_rs


def save_rgb_png(arr: np.ndarray, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def save_gray_png(arr: np.ndarray, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    arr = normalize01(arr)
    Image.fromarray((arr * 255).astype(np.uint8)).save(out_path)


def heat_overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.60) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    h = normalize01(heat)[..., None]
    color = np.zeros_like(rgb)
    color[..., 0] = h[..., 0]
    color[..., 1] = 0.25 * h[..., 0]
    return np.clip(rgb * (1.0 - alpha * h) + color * (alpha * h), 0.0, 1.0)


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    m = (mask > 0).astype(np.float32)[..., None]
    color = np.zeros_like(rgb)
    color[..., 0] = 1.0
    return np.clip(rgb * (1.0 - alpha * m) + color * (alpha * m), 0.0, 1.0)


def crop_artifact_regions(gray: np.ndarray, ignore_top_ratio: float, ignore_border_ratio: float) -> np.ndarray:
    out = np.asarray(gray, dtype=np.float32).copy()
    h, w = out.shape
    top = int(round(ignore_top_ratio * h))
    border = int(round(ignore_border_ratio * min(h, w)))
    if top > 0:
        out[:top, :] = 0.0
    if border > 0:
        out[:, :border] = 0.0
        out[:, w - border:] = 0.0
        out[:border, :] = 0.0
        out[h - border:, :] = 0.0
    return out


def load_component_gray_panel(
    component_path: Path,
    size: int,
    mask_panel: str,
    ignore_top_ratio: float,
    ignore_border_ratio: float,
) -> np.ndarray:
    """
    Load intermediate component image. If it is a 5-panel montage, extract panel(s):
    F115W | F150W | F277W | F444W | RGB.

    Artifact removal is applied inside each extracted panel before resizing.
    This removes title text and panel border lines before thresholding.
    """
    im = Image.open(component_path).convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    is_montage = (w / max(h, 1)) > 2.5

    def panel_gray(panel: np.ndarray) -> np.ndarray:
        g = np.max(panel, axis=-1)
        return crop_artifact_regions(g, ignore_top_ratio=ignore_top_ratio, ignore_border_ratio=ignore_border_ratio)

    if is_montage:
        panel_w = w // 5
        panels = []
        for k in range(5):
            x0 = k * panel_w
            x1 = (k + 1) * panel_w if k < 4 else w
            panels.append(arr[:, x0:x1, :])
        panel_map = {"f115w": 0, "f150w": 1, "f277w": 2, "f444w": 3, "rgb": 4}
        mp = mask_panel.lower()
        if mp == "all_bands_max":
            grays = [panel_gray(panels[k]) for k in range(4)]
            gray = np.max(np.stack(grays, axis=0), axis=0)
        elif mp in panel_map:
            gray = panel_gray(panels[panel_map[mp]])
        else:
            gray = crop_artifact_regions(np.max(arr, axis=-1), ignore_top_ratio, ignore_border_ratio)
    else:
        gray = crop_artifact_regions(np.max(arr, axis=-1), ignore_top_ratio, ignore_border_ratio)

    gray = resize_2d(gray, size=size, nearest=False)
    return normalize01(gray)


def remove_small_and_score_components(
    gray: np.ndarray,
    support: np.ndarray,
    min_area: int,
    max_components: int,
) -> np.ndarray:
    if not SCIPY_AVAILABLE:
        return support.astype(bool)
    lab, nlab = cc_label(support.astype(bool))
    comps = []
    for k in range(1, nlab + 1):
        comp = lab == k
        area = int(comp.sum())
        if area < min_area:
            continue
        mean_int = float(gray[comp].mean()) if area > 0 else 0.0
        max_int = float(gray[comp].max()) if area > 0 else 0.0
        score = area * (0.50 * mean_int + 0.50 * max_int)
        comps.append((score, k, area))
    if not comps:
        return np.zeros_like(support, dtype=bool)
    comps.sort(reverse=True)
    if max_components > 0:
        comps = comps[:max_components]
    out = np.zeros_like(support, dtype=bool)
    for _, k, _ in comps:
        out |= (lab == k)
    return out


def component_to_clean_mask(
    component_path: Path,
    size: int,
    mask_panel: str,
    mask_percentile: float,
    mask_min_value: float,
    mask_dilate_iter: int,
    ignore_top_ratio: float,
    ignore_border_ratio: float,
    remove_small_area: int,
    max_components: int,
) -> Tuple[np.ndarray, np.ndarray]:
    gray = load_component_gray_panel(
        component_path,
        size=size,
        mask_panel=mask_panel,
        ignore_top_ratio=ignore_top_ratio,
        ignore_border_ratio=ignore_border_ratio,
    )
    pos = gray[gray > 1e-5]
    if pos.size < 8:
        return np.zeros((size, size), dtype=np.float32), gray

    thr = max(float(mask_min_value), float(np.percentile(pos, mask_percentile)))
    support = gray >= thr
    if SCIPY_AVAILABLE:
        support = binary_opening(support, iterations=1)
        support = binary_closing(support, iterations=1)
        support = remove_small_and_score_components(gray, support, min_area=remove_small_area, max_components=max_components)
        if mask_dilate_iter > 0:
            support = binary_dilation(support, iterations=mask_dilate_iter)

    mask = gray * support.astype(np.float32)
    mask = normalize01(mask)
    return mask.astype(np.float32), gray.astype(np.float32)


def robust_mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1e-6
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return max(1.4826 * mad, 1e-6)


def raw_image_validity_metrics(raw: np.ndarray, rgb: np.ndarray, args) -> Dict[str, float]:
    """Reject blank/noise-only images using raw-band and smoothed-RGB statistics."""
    raw = np.asarray(raw, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    if raw.ndim == 2:
        raw = raw[..., None]

    max_raw_snr = 0.0
    max_smooth_area = 0.0
    for c in range(raw.shape[-1]):
        band = np.nan_to_num(raw[..., c].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if SCIPY_AVAILABLE:
            smooth = gaussian_filter(band, sigma=args.noise_smooth_sigma)
        else:
            smooth = band
        med = float(np.median(smooth))
        sigma = robust_mad(smooth)
        z = (smooth - med) / sigma
        max_raw_snr = max(max_raw_snr, float(np.max(z)))
        max_smooth_area = max(max_smooth_area, float((z > args.smooth_source_snr_thr).mean()))

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if SCIPY_AVAILABLE:
        gray_smooth = gaussian_filter(gray, sigma=args.rgb_smooth_sigma)
    else:
        gray_smooth = gray
    rgb_p99 = float(np.percentile(gray_smooth, 99.0))
    rgb_p50 = float(np.percentile(gray_smooth, 50.0))
    rgb_p01 = float(np.percentile(gray_smooth, 1.0))
    rgb_contrast = float(rgb_p99 - rgb_p50)
    rgb_dynamic = float(rgb_p99 - rgb_p01)

    # Count coherent bright connected components in smoothed RGB.
    source_area_ratio = 0.0
    n_coherent_sources = 0
    if SCIPY_AVAILABLE:
        thr = max(rgb_p50 + args.min_rgb_contrast_for_source, float(np.percentile(gray_smooth, 99.2)))
        support = gray_smooth > thr
        lab, nlab = cc_label(support)
        for k in range(1, nlab + 1):
            area = int((lab == k).sum())
            if area >= args.min_coherent_source_area:
                n_coherent_sources += 1
                source_area_ratio += float(area / gray_smooth.size)
    else:
        source_area_ratio = float((gray_smooth > np.percentile(gray_smooth, 99.2)).mean())
        n_coherent_sources = int(source_area_ratio > 0)

    return {
        "raw_max_snr": max_raw_snr,
        "smooth_source_area_ratio": max_smooth_area,
        "rgb_contrast": rgb_contrast,
        "rgb_dynamic": rgb_dynamic,
        "coherent_source_area_ratio": source_area_ratio,
        "n_coherent_sources": float(n_coherent_sources),
    }


def mask_rgb_contrast_metrics(rgb: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    m = mask > 0
    if int(m.sum()) < 3:
        return {"mask_rgb_contrast": 0.0, "mask_rgb_mean": 0.0, "bg_rgb_mean": float(np.mean(gray))}
    bg = ~m
    mask_mean = float(np.mean(gray[m]))
    bg_med = float(np.median(gray[bg])) if bg.sum() > 0 else float(np.median(gray))
    return {
        "mask_rgb_contrast": float(mask_mean - bg_med),
        "mask_rgb_mean": mask_mean,
        "bg_rgb_mean": bg_med,
    }


def estimate_center(rgb: np.ndarray) -> Tuple[int, int]:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = gray.shape
    if SCIPY_AVAILABLE:
        smooth = gaussian_filter(gray, sigma=max(2.0, h / 40.0))
        cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
        return int(cy), int(cx)
    return h // 2, w // 2


def triangular_annulus_score(r: float, inner: float, outer: float) -> float:
    if inner <= r <= outer:
        return 1.0
    if r < inner:
        return max(0.0, r / max(inner, 1e-6))
    return max(0.0, 1.0 - (r - outer) / max(0.25, 1.0 - outer))


def compute_mask_geometry(rgb: np.ndarray, mask: np.ndarray, args) -> Dict[str, float]:
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    mask_bool = np.asarray(mask > 0, dtype=bool)
    h, w = mask_bool.shape
    size = float(min(h, w))
    area = int(mask_bool.sum())
    area_ratio = float(area / max(h * w, 1))
    if area == 0:
        return {
            "mask_area_ratio": 0.0,
            "central_overlap": 0.0,
            "n_components": 0.0,
            "best_elongation": 0.0,
            "best_distance_ratio": 0.0,
            "best_tangent_score": 0.0,
            "best_compactness": 0.0,
            "geometry_score": 0.0,
        }

    cy, cx = estimate_center(rgb)
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    central = rr < args.central_ratio * size
    central_overlap = float((mask_bool & central).sum() / max(area, 1))

    if SCIPY_AVAILABLE:
        lab, nlab = cc_label(mask_bool)
    else:
        lab = mask_bool.astype(np.int32)
        nlab = 1

    best_score = 0.0
    best_elong = 0.0
    best_dist = 0.0
    best_tangent = 0.0
    best_compact = 0.0
    n_components = 0

    for k in range(1, nlab + 1):
        comp = lab == k
        comp_area = int(comp.sum())
        if comp_area < args.mask_remove_small_area:
            continue
        n_components += 1
        ys, xs = np.nonzero(comp)
        y_mean = float(np.mean(ys))
        x_mean = float(np.mean(xs))
        dy = y_mean - cy
        dx = x_mean - cx
        dist_ratio = float(math.sqrt(dx * dx + dy * dy) / size)
        ann_score = triangular_annulus_score(dist_ratio, args.min_distance_ratio, args.geometry_outer_ratio)
        coords = np.stack([xs - x_mean, ys - y_mean], axis=1).astype(np.float32)
        if coords.shape[0] >= 3:
            cov = np.cov(coords, rowvar=False) + np.eye(2) * 1e-6
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals = vals[order]
            vec = vecs[:, order[0]]
            elong = float(math.sqrt(max(vals[0], 1e-6) / max(vals[1], 1e-6)))
            major_angle = float(math.atan2(vec[1], vec[0]))
            radial_angle = float(math.atan2(dy, dx)) if (abs(dx) + abs(dy)) > 1e-6 else 0.0
            tangent = abs(math.sin(major_angle - radial_angle))
        else:
            elong = 1.0
            tangent = 0.0
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bbox_area = max(1, (y1 - y0 + 1) * (x1 - x0 + 1))
        compact = float(comp_area / bbox_area)
        elong_score = max(0.0, min(1.0, (elong - 1.05) / 3.0))
        comp_score = ann_score * (0.30 + 0.35 * tangent + 0.35 * elong_score)
        # very round and compact spots are less useful as clean lens-location labels
        round_compact = compact * min(1.0, 1.0 / max(elong, 1e-6))
        comp_score *= (1.0 - 0.35 * min(1.0, round_compact))
        if comp_score > best_score:
            best_score = float(comp_score)
            best_elong = float(elong)
            best_dist = float(dist_ratio)
            best_tangent = float(tangent)
            best_compact = float(compact)

    center_penalty = 1.0
    if central_overlap > args.max_central_overlap:
        center_penalty = max(0.15, 1.0 - 0.70 * (central_overlap - args.max_central_overlap) / max(1e-6, 1.0 - args.max_central_overlap))
    area_penalty = 1.0
    if area_ratio > args.max_mask_area_ratio:
        area_penalty = max(0.10, args.max_mask_area_ratio / max(area_ratio, 1e-8))
    geometry_score = float(max(0.0, min(1.0, best_score * center_penalty * area_penalty)))

    return {
        "mask_area_ratio": area_ratio,
        "central_overlap": central_overlap,
        "n_components": float(n_components),
        "best_elongation": best_elong,
        "best_distance_ratio": best_dist,
        "best_tangent_score": best_tangent,
        "best_compactness": best_compact,
        "geometry_score": geometry_score,
    }


def quality_decision(metrics: Dict[str, float], args) -> Tuple[bool, str, float]:
    reasons = []

    # hard rejections: blank/noise-only or invalid mask
    if args.reject_blank_rgb:
        if metrics["raw_max_snr"] < args.min_raw_snr:
            reasons.append("low_raw_snr")
        if metrics["smooth_source_area_ratio"] < args.min_smooth_source_area_ratio:
            reasons.append("low_smooth_source_area")
        if metrics["rgb_contrast"] < args.min_rgb_contrast:
            reasons.append("low_rgb_contrast")
        if metrics["n_coherent_sources"] < args.min_coherent_sources:
            reasons.append("no_coherent_source")

    if metrics["mask_area_ratio"] < args.min_mask_area_ratio:
        reasons.append("mask_too_small")
    if metrics["mask_area_ratio"] > args.max_mask_area_ratio:
        reasons.append("mask_too_large")
    if metrics["mask_rgb_contrast"] < args.min_mask_rgb_contrast:
        reasons.append("low_mask_rgb_contrast")
    if metrics["n_components"] <= 0:
        reasons.append("no_valid_mask_component")
    if metrics["best_distance_ratio"] < args.min_distance_ratio:
        reasons.append("too_central")
    if metrics["best_elongation"] < args.min_elongation and metrics["best_tangent_score"] < args.min_tangent_score:
        # keep ring-like systems when tangent is high even if component elongation is modest
        reasons.append("not_arc_like")
    if (not args.allow_high_central_overlap) and metrics["central_overlap"] > args.max_central_overlap:
        reasons.append("high_central_overlap")

    # clean score: combine visibility, source/mask contrast and geometry.
    snr_score = max(0.0, min(1.0, (metrics["raw_max_snr"] - args.min_raw_snr) / max(args.min_raw_snr, 1e-6)))
    rgb_score = max(0.0, min(1.0, metrics["rgb_contrast"] / max(args.good_rgb_contrast, 1e-6)))
    mask_contrast_score = max(0.0, min(1.0, metrics["mask_rgb_contrast"] / max(args.good_mask_rgb_contrast, 1e-6)))
    geom_score = float(metrics["geometry_score"])
    area_score = 1.0
    if metrics["mask_area_ratio"] < args.min_mask_area_ratio:
        area_score = metrics["mask_area_ratio"] / max(args.min_mask_area_ratio, 1e-8)
    elif metrics["mask_area_ratio"] > args.max_mask_area_ratio:
        area_score = args.max_mask_area_ratio / max(metrics["mask_area_ratio"], 1e-8)
    area_score = max(0.0, min(1.0, area_score))

    clean_score = float(
        0.28 * geom_score
        + 0.22 * mask_contrast_score
        + 0.20 * rgb_score
        + 0.15 * snr_score
        + 0.15 * area_score
    )

    if clean_score < args.min_clean_score:
        reasons.append("low_clean_score")

    accepted = len(reasons) == 0
    return accepted, ";".join(reasons) if reasons else "accepted", clean_score


def link_or_copy(src: Path, dst: Path, copy_files: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def write_visual(rgb: np.ndarray, mask: np.ndarray, out_prefix: Path, title: str = "") -> None:
    save_rgb_png(rgb, out_prefix.with_name(out_prefix.name + "_rgb.png"))
    save_gray_png(mask, out_prefix.with_name(out_prefix.name + "_mask.png"))
    save_rgb_png(mask_overlay(rgb, mask), out_prefix.with_name(out_prefix.name + "_overlay.png"))
    # optional compact side-by-side overview
    rgb_img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    ov_img = Image.fromarray((np.clip(mask_overlay(rgb, mask), 0, 1) * 255).astype(np.uint8))
    canvas = Image.new("RGB", (rgb_img.width * 2, rgb_img.height), (0, 0, 0))
    canvas.paste(rgb_img, (0, 0))
    canvas.paste(ov_img, (rgb_img.width, 0))
    if title:
        d = ImageDraw.Draw(canvas)
        d.text((5, 5), title, fill=(255, 255, 255))
    canvas.save(out_prefix.with_name(out_prefix.name + "_compare.png"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-root", type=str, required=True)
    parser.add_argument("--sim-npy-dir", type=str, default="")
    parser.add_argument("--sim-rgb-dir", type=str, default="")
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--mask-kind", type=str, default="intermediate_sources_only", choices=["intermediate_sources_only", "intermediate_lens_sources", "intermediate_lens_only", "auto"])
    parser.add_argument("--mask-panel", type=str, default="all_bands_max", choices=["all_bands_max", "f115w", "f150w", "f277w", "f444w", "rgb", "full"])
    parser.add_argument("--img-size", type=int, default=256)

    # Mask extraction / artifact cleaning
    parser.add_argument("--mask-percentile", type=float, default=88.0)
    parser.add_argument("--mask-min-value", type=float, default=0.08)
    parser.add_argument("--mask-dilate-iter", type=int, default=0)
    parser.add_argument("--ignore-top-ratio", type=float, default=0.12)
    parser.add_argument("--ignore-border-ratio", type=float, default=0.035)
    parser.add_argument("--mask-remove-small-area", type=int, default=30)
    parser.add_argument("--max-mask-components", type=int, default=6)

    # Blank/noise rejection
    parser.add_argument("--reject-blank-rgb", action="store_true")
    parser.add_argument("--noise-smooth-sigma", type=float, default=1.5)
    parser.add_argument("--rgb-smooth-sigma", type=float, default=1.2)
    parser.add_argument("--smooth-source-snr-thr", type=float, default=5.0)
    parser.add_argument("--min-raw-snr", type=float, default=7.0)
    parser.add_argument("--min-smooth-source-area-ratio", type=float, default=0.00025)
    parser.add_argument("--min-rgb-contrast", type=float, default=0.025)
    parser.add_argument("--good-rgb-contrast", type=float, default=0.12)
    parser.add_argument("--min-rgb-contrast-for-source", type=float, default=0.035)
    parser.add_argument("--min-coherent-source-area", type=int, default=10)
    parser.add_argument("--min-coherent-sources", type=int, default=1)

    # Quality thresholds
    parser.add_argument("--min-clean-score", type=float, default=0.28)
    parser.add_argument("--min-mask-area-ratio", type=float, default=0.0005)
    parser.add_argument("--max-mask-area-ratio", type=float, default=0.12)
    parser.add_argument("--min-mask-rgb-contrast", type=float, default=0.05)
    parser.add_argument("--good-mask-rgb-contrast", type=float, default=0.18)
    parser.add_argument("--min-elongation", type=float, default=1.05)
    parser.add_argument("--min-tangent-score", type=float, default=0.15)
    parser.add_argument("--min-distance-ratio", type=float, default=0.015)
    parser.add_argument("--geometry-outer-ratio", type=float, default=0.55)
    parser.add_argument("--central-ratio", type=float, default=0.08)
    parser.add_argument("--max-central-overlap", type=float, default=0.70)
    parser.add_argument("--allow-high-central-overlap", action="store_true")

    # Clean directory creation
    parser.add_argument("--make-clean-npy-dir", action="store_true")
    parser.add_argument("--include-positive-epochs", action="store_true")
    parser.add_argument("--include-nonlens-epochs", action="store_true")
    parser.add_argument("--copy-files", action="store_true", help="Copy files instead of symlinking into clean_npy.")

    # Visuals
    parser.add_argument("--save-visuals", type=int, default=300)
    parser.add_argument("--save-rejected-noise", type=int, default=100)
    parser.add_argument("--max-files", type=int, default=0, help="For quick debugging. 0 means all base lens files.")

    args = parser.parse_args()

    sim_root = Path(args.sim_root)
    sim_npy_dir = Path(args.sim_npy_dir) if args.sim_npy_dir else sim_root / "npy"
    sim_rgb_dir = Path(args.sim_rgb_dir) if args.sim_rgb_dir else sim_root / "jpg_rgb"
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    base_lens_files = [p for p in list_sim_npy_files(sim_npy_dir, include_epochs=False) if parse_sim_kind(p) == "lens"]
    if args.max_files > 0:
        base_lens_files = base_lens_files[:args.max_files]
    if not base_lens_files:
        raise RuntimeError(f"No base cosmos_lens_*.npy files found in {sim_npy_dir}")

    print(f"[INFO] sim_npy_dir: {sim_npy_dir}")
    print(f"[INFO] sim_rgb_dir: {sim_rgb_dir}")
    print(f"[INFO] base lens files to score: {len(base_lens_files)}")
    print(f"[INFO] output: {out_dir}")

    rows = []
    clean_keys = set()
    rejected_keys = set()

    for idx, npy_path in enumerate(base_lens_files, start=1):
        comp = find_component_for_sim(npy_path, sim_rgb_dir, args.mask_kind)
        if comp is None:
            row = {
                "name": npy_path.stem,
                "npy_path": str(npy_path),
                "component_path": "",
                "accepted": 0,
                "reject_reason": "missing_component",
                "clean_score": 0.0,
            }
            rows.append(row)
            rejected_keys.add(strip_epoch(npy_path.stem))
            continue

        try:
            rgb, raw = load_rgb_from_npy(npy_path, size=args.img_size)
            mask, component_gray = component_to_clean_mask(
                comp,
                size=args.img_size,
                mask_panel=args.mask_panel,
                mask_percentile=args.mask_percentile,
                mask_min_value=args.mask_min_value,
                mask_dilate_iter=args.mask_dilate_iter,
                ignore_top_ratio=args.ignore_top_ratio,
                ignore_border_ratio=args.ignore_border_ratio,
                remove_small_area=args.mask_remove_small_area,
                max_components=args.max_mask_components,
            )
            img_metrics = raw_image_validity_metrics(raw, rgb, args)
            geom_metrics = compute_mask_geometry(rgb, mask, args)
            contrast_metrics = mask_rgb_contrast_metrics(rgb, mask)
            metrics = {}
            metrics.update(img_metrics)
            metrics.update(geom_metrics)
            metrics.update(contrast_metrics)

            accepted, reason, clean_score = quality_decision(metrics, args)
            key = strip_epoch(npy_path.stem)
            if accepted:
                clean_keys.add(key)
            else:
                rejected_keys.add(key)

            row = {
                "name": npy_path.stem,
                "base_key": key,
                "npy_path": str(npy_path),
                "component_path": str(comp),
                "accepted": int(accepted),
                "reject_reason": reason,
                "clean_score": clean_score,
            }
            row.update(metrics)
            rows.append(row)

        except Exception as e:
            row = {
                "name": npy_path.stem,
                "npy_path": str(npy_path),
                "component_path": str(comp),
                "accepted": 0,
                "reject_reason": f"error:{type(e).__name__}:{e}",
                "clean_score": 0.0,
            }
            rows.append(row)
            rejected_keys.add(strip_epoch(npy_path.stem))

        if idx % 200 == 0:
            print(f"[INFO] processed {idx}/{len(base_lens_files)}")

    # CSV
    score_csv = out_dir / "clean_lens_positive_scores.csv"
    fieldnames = sorted(set(k for r in rows for k in r.keys()))
    # Put key columns first.
    preferred = ["accepted", "clean_score", "reject_reason", "name", "base_key", "npy_path", "component_path"]
    fieldnames = preferred + [f for f in fieldnames if f not in preferred]
    with open(score_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: float(x.get("clean_score", 0.0)), reverse=True):
            writer.writerow(r)

    clean_txt = out_dir / "clean_lens_positives.txt"
    rejected_txt = out_dir / "rejected_lens_positives.txt"
    clean_rows = [r for r in rows if int(r.get("accepted", 0)) == 1]
    rejected_rows = [r for r in rows if int(r.get("accepted", 0)) == 0]
    clean_rows_sorted = sorted(clean_rows, key=lambda x: float(x.get("clean_score", 0.0)), reverse=True)
    rejected_rows_sorted = sorted(rejected_rows, key=lambda x: float(x.get("clean_score", 0.0)), reverse=True)

    with open(clean_txt, "w", encoding="utf-8") as f:
        for r in clean_rows_sorted:
            f.write(str(r["npy_path"]) + "\n")
    with open(rejected_txt, "w", encoding="utf-8") as f:
        for r in rejected_rows_sorted:
            f.write(f"{r.get('npy_path','')}\t{r.get('reject_reason','')}\t{r.get('clean_score',0.0)}\n")

    print(f"[DONE] scored base lens files: {len(rows)}")
    print(f"[INFO] accepted clean base lenses: {len(clean_rows)}")
    print(f"[INFO] rejected base lenses: {len(rejected_rows)}")
    print(f"[INFO] scores CSV: {score_csv}")
    print(f"[INFO] clean list: {clean_txt}")

    # Visuals: clean top, rejected near-threshold, rejected noise/blank.
    if args.save_visuals > 0:
        clean_vis = out_dir / "visuals_clean_top"
        rej_vis = out_dir / "visuals_rejected_near_threshold"
        noise_vis = out_dir / "visuals_rejected_noise_blank"
        ensure_dir(clean_vis)
        ensure_dir(rej_vis)
        ensure_dir(noise_vis)

        def save_rows_visual(selected_rows: List[Dict], folder: Path, prefix_name: str, max_n: int) -> None:
            n = min(max_n, len(selected_rows))
            for i, r in enumerate(selected_rows[:n], start=1):
                try:
                    npy_path = Path(r["npy_path"])
                    comp = Path(r["component_path"])
                    rgb, _ = load_rgb_from_npy(npy_path, size=args.img_size)
                    mask, _ = component_to_clean_mask(
                        comp,
                        size=args.img_size,
                        mask_panel=args.mask_panel,
                        mask_percentile=args.mask_percentile,
                        mask_min_value=args.mask_min_value,
                        mask_dilate_iter=args.mask_dilate_iter,
                        ignore_top_ratio=args.ignore_top_ratio,
                        ignore_border_ratio=args.ignore_border_ratio,
                        remove_small_area=args.mask_remove_small_area,
                        max_components=args.max_mask_components,
                    )
                    score = float(r.get("clean_score", 0.0))
                    name = str(r.get("name", npy_path.stem))
                    out_prefix = folder / f"{i:04d}_score{score:.3f}_{prefix_name}_{name}"
                    write_visual(rgb, mask, out_prefix, title=f"score={score:.3f} {r.get('reject_reason','')}")
                except Exception as e:
                    print(f"[WARN] failed to save visual for {r.get('npy_path','')}: {e}")

        save_rows_visual(clean_rows_sorted, clean_vis, "clean", args.save_visuals)

        # rejected rows with high scores are threshold-borderline; useful for checking if threshold is too strict.
        near = [r for r in rejected_rows_sorted if "low_raw_snr" not in str(r.get("reject_reason", "")) and "no_coherent_source" not in str(r.get("reject_reason", ""))]
        save_rows_visual(near, rej_vis, "rejected", args.save_visuals)

        noise = [r for r in rejected_rows_sorted if any(k in str(r.get("reject_reason", "")) for k in ["low_raw_snr", "low_smooth_source_area", "low_rgb_contrast", "no_coherent_source"])]
        save_rows_visual(noise, noise_vis, "noise", args.save_rejected_noise)

        print(f"[INFO] clean visuals: {clean_vis}")
        print(f"[INFO] rejected near-threshold visuals: {rej_vis}")
        print(f"[INFO] rejected noise/blank visuals: {noise_vis}")

    # Build clean_npy directory.
    if args.make_clean_npy_dir:
        clean_npy = out_dir / "clean_npy"
        ensure_dir(clean_npy)
        all_files_with_epochs = list_sim_npy_files(sim_npy_dir, include_epochs=True)
        n_link_lens = 0
        n_link_nonlens = 0

        for p in all_files_with_epochs:
            kind = parse_sim_kind(p)
            key = strip_epoch(p.stem)
            if kind == "lens":
                if key not in clean_keys:
                    continue
                if (not args.include_positive_epochs) and ("_epoch" in p.stem):
                    continue
                link_or_copy(p, clean_npy / p.name, copy_files=args.copy_files)
                n_link_lens += 1
            elif kind == "nonlens":
                if (not args.include_nonlens_epochs) and ("_epoch" in p.stem):
                    continue
                link_or_copy(p, clean_npy / p.name, copy_files=args.copy_files)
                n_link_nonlens += 1

        print(f"[INFO] clean_npy: {clean_npy}")
        print(f"[INFO] linked/copied clean lens files: {n_link_lens}")
        print(f"[INFO] linked/copied nonlens files: {n_link_nonlens}")


if __name__ == "__main__":
    main()
