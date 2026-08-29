#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
lens_weak_unet_detector.py

Weakly-supervised strong gravitational lens detector for COSMOS-Web real_cowls_lenses.

功能：
1. 读取 4-band npy:
   /work/yang/cosmos-web/real_cowls_lenses/*_4band_stack.npy

2. 读取已经合成好的 RGB:
   /work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb/*_rgb.png

3. 自动生成 pseudo lens mask:
   - 中心亮星系定位
   - 平滑背景扣除
   - annulus 环形区域约束
   - 高通残差阈值
   - 连通域过滤

4. 用轻量 U-Net 训练 lens mask detector

5. 输出：
   - predicted probability map
   - binary mask
   - RGB overlay
   - pseudo mask
   - score csv

推荐使用：
python lens_weak_unet_detector.py \
  --mode all \
  --npy-dir /work/yang/cosmos-web/real_cowls_lenses \
  --rgb-dir /work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb \
  --output /work/yang/cosmos-web/lens_unet_results \
  --input-mode both \
  --epochs 80 \
  --batch-size 8 \
  --cuda 0
"""

import os
import csv
import math
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


try:
    from scipy.ndimage import (
        gaussian_filter,
        binary_opening,
        binary_closing,
        binary_dilation,
        label,
    )
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# =========================================================
# 1. 基础工具
# =========================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def robust_asinh_normalize(
    img: np.ndarray,
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
) -> np.ndarray:
    """
    天文图像常用归一化：
    percentile clipping + asinh stretch
    """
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
    读取 4-band npy，并统一为 [H, W, 4]
    支持：
    [4,H,W], [H,W,4], [1,4,H,W], [1,H,W,4], [H,4,W]
    """
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 3:
        raise ValueError(f"Unsupported ndim: {arr.shape}")

    if arr.shape[0] == 4:
        arr = np.moveaxis(arr, 0, -1)
    elif arr.shape[-1] == 4:
        pass
    elif arr.shape[1] == 4:
        arr = np.moveaxis(arr, 1, -1)
    else:
        raise ValueError(f"Cannot identify 4-band axis: {arr.shape}")

    return arr.astype(np.float32)


def resize_hw_or_hwc(arr: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """
    使用 PIL resize，支持 [H,W] 或 [H,W,C]
    """
    if arr.ndim == 2:
        mode = Image.NEAREST if is_mask else Image.BILINEAR
        im = Image.fromarray(arr.astype(np.float32))
        im = im.resize((size, size), mode)
        return np.asarray(im).astype(np.float32)

    if arr.ndim == 3:
        outs = []
        mode = Image.NEAREST if is_mask else Image.BILINEAR
        for c in range(arr.shape[-1]):
            im = Image.fromarray(arr[..., c].astype(np.float32))
            im = im.resize((size, size), mode)
            outs.append(np.asarray(im).astype(np.float32))
        return np.stack(outs, axis=-1)

    raise ValueError(f"Unsupported shape for resize: {arr.shape}")


def make_rgb_from_4band(arr4: np.ndarray) -> np.ndarray:
    """
    如果没有现成 RGB，就从 4-band 合成 RGB。
    默认 band 顺序：
    F115W, F150W, F277W, F444W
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


def load_rgb(rgb_path: Path, size: int) -> np.ndarray:
    img = Image.open(rgb_path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def save_gray_png(arr: np.ndarray, out_path: Path):
    ensure_dir(out_path.parent)
    arr = np.nan_to_num(arr)
    arr = np.clip(arr, 0.0, 1.0)
    im = Image.fromarray((arr * 255).astype(np.uint8))
    im.save(out_path)


def save_rgb_png(arr: np.ndarray, out_path: Path):
    ensure_dir(out_path.parent)
    arr = np.nan_to_num(arr)
    arr = np.clip(arr, 0.0, 1.0)
    im = Image.fromarray((arr * 255).astype(np.uint8))
    im.save(out_path)


def make_overlay(rgb: np.ndarray, mask: np.ndarray, prob: np.ndarray = None, alpha: float = 0.45) -> np.ndarray:
    """
    在 RGB 上用红色覆盖 lens mask。
    如果提供 prob，则用 prob 控制透明度。
    """
    rgb = np.clip(rgb.copy(), 0, 1)
    mask = mask.astype(bool)

    overlay = rgb.copy()

    if prob is None:
        strength = mask.astype(np.float32)
    else:
        strength = np.clip(prob, 0, 1) * mask.astype(np.float32)

    red_layer = np.zeros_like(rgb)
    red_layer[..., 0] = 1.0

    a = alpha * strength[..., None]
    overlay = overlay * (1 - a) + red_layer * a
    return np.clip(overlay, 0, 1)


# =========================================================
# 2. pseudo mask 生成
# =========================================================

def generate_pseudo_mask(
    rgb: np.ndarray,
    pseudo_percentile: float = 96.5,
    min_area: int = 12,
    max_area_ratio: float = 0.08,
    inner_radius_ratio: float = 0.06,
    outer_radius_ratio: float = 0.48,
) -> np.ndarray:
    """
    根据 RGB 图自动生成 weak pseudo lens mask。

    思路：
    1. 灰度图；
    2. 用 Gaussian blur 估计平滑背景；
    3. residual = gray - smooth；
    4. 在中心周围 annulus 里找高残差细长结构；
    5. 蓝色过量区域作为补充；
    6. 连通域过滤。

    输出：
    mask: [H,W], float32, 0/1
    """
    h, w, _ = rgb.shape

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    if SCIPY_AVAILABLE:
        # 找中心亮源位置
        smooth_center = gaussian_filter(gray, sigma=max(2.0, h / 40.0))
        cy, cx = np.unravel_index(np.argmax(smooth_center), smooth_center.shape)

        # 背景扣除
        smooth_bg = gaussian_filter(gray, sigma=max(4.0, h / 25.0))
        residual = gray - smooth_bg

    else:
        # fallback：不用 scipy 的简化版本
        cy, cx = h // 2, w // 2
        residual = gray - gray.mean()

    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    r_inner = inner_radius_ratio * min(h, w)
    r_outer = outer_radius_ratio * min(h, w)

    annulus = (rr >= r_inner) & (rr <= r_outer)

    valid_res = residual[annulus]
    if valid_res.size < 10:
        return np.zeros((h, w), dtype=np.float32)

    thr_res = np.percentile(valid_res, pseudo_percentile)

    # 高通残差候选区域
    cand_res = (residual > thr_res) & annulus

    # lens arc 经常在短波段更明显，这里增加一个 blue-excess 线索
    blue_excess = rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1])
    valid_blue = blue_excess[annulus]
    if valid_blue.size > 10:
        thr_blue = np.percentile(valid_blue, 97.0)
        cand_blue = (blue_excess > thr_blue) & annulus
    else:
        cand_blue = np.zeros_like(cand_res)

    # 防止把极暗噪声当成 lens
    gray_floor = np.percentile(gray[annulus], 45.0)
    candidate = (cand_res | cand_blue) & (gray > gray_floor)

    if SCIPY_AVAILABLE:
        candidate = binary_opening(candidate, iterations=1)
        candidate = binary_closing(candidate, iterations=1)

        labeled, nlab = label(candidate)

        filtered = np.zeros_like(candidate, dtype=bool)
        max_area = int(max_area_ratio * h * w)

        for lab_id in range(1, nlab + 1):
            comp = labeled == lab_id
            area = int(comp.sum())

            if area < min_area:
                continue
            if area > max_area:
                continue

            ys, xs = np.where(comp)
            if len(xs) < 2 or len(ys) < 2:
                continue

            bbox_h = ys.max() - ys.min() + 1
            bbox_w = xs.max() - xs.min() + 1
            aspect = max(bbox_h / max(bbox_w, 1), bbox_w / max(bbox_h, 1))

            # lens arc 可以比较细长；但也不要过度强制，否则会漏掉短弧
            if aspect < 1.1 and area < 30:
                continue

            filtered |= comp

        # 稍微膨胀，让训练目标不要太细
        filtered = binary_dilation(filtered, iterations=1)
        return filtered.astype(np.float32)

    else:
        return candidate.astype(np.float32)


# =========================================================
# 3. Dataset
# =========================================================

class LensWeakDataset(Dataset):
    def __init__(
        self,
        npy_files,
        rgb_dir: Path,
        img_size: int = 256,
        input_mode: str = "both",
        augment: bool = False,
        pseudo_percentile: float = 96.5,
        min_area: int = 12,
        save_pseudo_dir: Path = None,
    ):
        self.npy_files = list(npy_files)
        self.rgb_dir = Path(rgb_dir)
        self.img_size = img_size
        self.input_mode = input_mode
        self.augment = augment
        self.pseudo_percentile = pseudo_percentile
        self.min_area = min_area
        self.save_pseudo_dir = save_pseudo_dir

        assert input_mode in ["rgb", "4band", "both"]

    def __len__(self):
        return len(self.npy_files)

    def _find_rgb_path(self, npy_path: Path) -> Path:
        # npy stem: COSJxxx_4band_stack
        # rgb name: COSJxxx_4band_stack_rgb.png
        return self.rgb_dir / f"{npy_path.stem}_rgb.png"

    def _load_sample(self, npy_path: Path):
        arr4 = load_4band_npy(npy_path)

        # resize 4band
        arr4 = resize_hw_or_hwc(arr4, self.img_size, is_mask=False)

        # normalize each band
        arr4_norm = []
        for i in range(4):
            arr4_norm.append(robust_asinh_normalize(arr4[..., i]))
        arr4_norm = np.stack(arr4_norm, axis=-1).astype(np.float32)

        rgb_path = self._find_rgb_path(npy_path)

        if rgb_path.exists():
            rgb = load_rgb(rgb_path, self.img_size)
        else:
            rgb = make_rgb_from_4band(arr4)

        mask = generate_pseudo_mask(
            rgb,
            pseudo_percentile=self.pseudo_percentile,
            min_area=self.min_area,
        )

        if self.save_pseudo_dir is not None:
            out_path = self.save_pseudo_dir / f"{npy_path.stem}_pseudo.png"
            save_gray_png(mask, out_path)

            overlay = make_overlay(rgb, mask)
            save_rgb_png(overlay, self.save_pseudo_dir / f"{npy_path.stem}_pseudo_overlay.png")

        if self.input_mode == "rgb":
            x = rgb
        elif self.input_mode == "4band":
            x = arr4_norm
        else:
            x = np.concatenate([rgb, arr4_norm], axis=-1)  # 7 channels

        return x.astype(np.float32), mask.astype(np.float32), rgb.astype(np.float32)

    def _augment(self, x, mask, rgb):
        # random horizontal flip
        if random.random() < 0.5:
            x = np.flip(x, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
            rgb = np.flip(rgb, axis=1).copy()

        # random vertical flip
        if random.random() < 0.5:
            x = np.flip(x, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
            rgb = np.flip(rgb, axis=0).copy()

        # random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            x = np.rot90(x, k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
            rgb = np.rot90(rgb, k, axes=(0, 1)).copy()

        # intensity jitter
        if random.random() < 0.5:
            scale = random.uniform(0.85, 1.15)
            shift = random.uniform(-0.03, 0.03)
            x = np.clip(x * scale + shift, 0.0, 1.0)

        return x, mask, rgb

    def __getitem__(self, idx):
        npy_path = self.npy_files[idx]
        x, mask, rgb = self._load_sample(npy_path)

        if self.augment:
            x, mask, rgb = self._augment(x, mask, rgb)

        # HWC -> CHW
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask[None, ...]).float()
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1)).float()

        return {
            "image": x,
            "mask": mask,
            "rgb": rgb,
            "path": str(npy_path),
            "name": npy_path.stem,
        }


# =========================================================
# 4. U-Net
# =========================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetSmall(nn.Module):
    def __init__(self, in_ch=7, base=32):
        super().__init__()

        self.inc = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))

        self.up2 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.conv2 = DoubleConv(base * 8, base * 4)

        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.conv1 = DoubleConv(base * 4, base * 2)

        self.up0 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.conv0 = DoubleConv(base * 2, base)

        self.outc = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)

        y2 = self.up2(x3)
        y2 = self._match_size(y2, x2)
        y2 = torch.cat([x2, y2], dim=1)
        y2 = self.conv2(y2)

        y1 = self.up1(y2)
        y1 = self._match_size(y1, x1)
        y1 = torch.cat([x1, y1], dim=1)
        y1 = self.conv1(y1)

        y0 = self.up0(y1)
        y0 = self._match_size(y0, x0)
        y0 = torch.cat([x0, y0], dim=1)
        y0 = self.conv0(y0)

        return self.outc(y0)

    @staticmethod
    def _match_size(x, ref):
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


# =========================================================
# 5. Loss / Metrics
# =========================================================

def dice_loss_from_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = torch.sum(probs * targets, dims)
    denom = torch.sum(probs, dims) + torch.sum(targets, dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def dice_score_from_logits(logits, targets, thr=0.5, eps=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > thr).float()
    dims = (1, 2, 3)
    inter = torch.sum(preds * targets, dims)
    denom = torch.sum(preds, dims) + torch.sum(targets, dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return dice.mean().item()


def build_model(input_mode: str, base: int = 32):
    if input_mode == "rgb":
        in_ch = 3
    elif input_mode == "4band":
        in_ch = 4
    elif input_mode == "both":
        in_ch = 7
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    return UNetSmall(in_ch=in_ch, base=base)


# =========================================================
# 6. Train / Infer
# =========================================================

def split_files(files, val_ratio=0.2, seed=42):
    files = list(files)
    rng = random.Random(seed)
    rng.shuffle(files)

    n_val = max(1, int(len(files) * val_ratio))
    val_files = files[:n_val]
    train_files = files[n_val:]

    return train_files, val_files


def train(args, device):
    npy_dir = Path(args.npy_dir)
    rgb_dir = Path(args.rgb_dir)
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    files = sorted(npy_dir.glob(args.pattern))
    files = [p for p in files if not p.name.startswith("._")]

    if args.file:
        files = [Path(args.file)]

    if len(files) == 0:
        raise RuntimeError(f"No npy files found in {npy_dir} with pattern {args.pattern}")

    train_files, val_files = split_files(files, val_ratio=args.val_ratio, seed=args.seed)

    print(f"[INFO] total files: {len(files)}")
    print(f"[INFO] train files: {len(train_files)}")
    print(f"[INFO] val files: {len(val_files)}")
    print(f"[INFO] input mode: {args.input_mode}")
    print(f"[INFO] device: {device}")

    pseudo_dir = out_dir / "pseudo_masks" if args.save_pseudo else None

    train_ds = LensWeakDataset(
        train_files,
        rgb_dir=rgb_dir,
        img_size=args.img_size,
        input_mode=args.input_mode,
        augment=True,
        pseudo_percentile=args.pseudo_percentile,
        min_area=args.min_area,
        save_pseudo_dir=pseudo_dir,
    )

    val_ds = LensWeakDataset(
        val_files,
        rgb_dir=rgb_dir,
        img_size=args.img_size,
        input_mode=args.input_mode,
        augment=False,
        pseudo_percentile=args.pseudo_percentile,
        min_area=args.min_area,
        save_pseudo_dir=pseudo_dir,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(args.input_mode, base=args.base_channels).to(device)

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_path = out_dir / "best_lens_unet.pt"
    last_path = out_dir / "last_lens_unet.pt"

    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_dice", "val_loss", "val_dice"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_dice_sum = 0.0
        train_count = 0

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss_bce = bce(logits, y)
            loss_dice = dice_loss_from_logits(logits, y)
            loss = loss_bce + args.dice_weight * loss_dice

            loss.backward()
            optimizer.step()

            bs = x.size(0)
            train_loss_sum += loss.item() * bs
            train_dice_sum += dice_score_from_logits(logits.detach(), y) * bs
            train_count += bs

        train_loss = train_loss_sum / max(train_count, 1)
        train_dice = train_dice_sum / max(train_count, 1)

        model.eval()
        val_loss_sum = 0.0
        val_dice_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["mask"].to(device, non_blocking=True)

                logits = model(x)
                loss_bce = bce(logits, y)
                loss_dice = dice_loss_from_logits(logits, y)
                loss = loss_bce + args.dice_weight * loss_dice

                bs = x.size(0)
                val_loss_sum += loss.item() * bs
                val_dice_sum += dice_score_from_logits(logits, y) * bs
                val_count += bs

        val_loss = val_loss_sum / max(val_count, 1)
        val_dice = val_dice_sum / max(val_count, 1)

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f}, train_dice={train_dice:.4f}, "
            f"val_loss={val_loss:.4f}, val_dice={val_dice:.4f}"
        )

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, train_dice, val_loss, val_dice])

        ckpt = {
            "model": model.state_dict(),
            "input_mode": args.input_mode,
            "base_channels": args.base_channels,
            "img_size": args.img_size,
            "args": vars(args),
        }
        torch.save(ckpt, last_path)

        if val_dice > best_val:
            best_val = val_dice
            torch.save(ckpt, best_path)
            print(f"[SAVE] best checkpoint updated: {best_path}")

    print(f"[DONE] training finished. Best val dice={best_val:.4f}")
    print(f"[INFO] best weights: {best_path}")

    return str(best_path)


def tensor_to_numpy_rgb(t):
    """
    [3,H,W] tensor -> [H,W,3] numpy
    """
    arr = t.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    return np.clip(arr, 0, 1)


def infer(args, device, weights_path=None):
    npy_dir = Path(args.npy_dir)
    rgb_dir = Path(args.rgb_dir)
    out_dir = Path(args.output)
    ensure_dir(out_dir)

    if weights_path is None:
        weights_path = args.weights

    if not weights_path:
        raise RuntimeError("Infer mode requires --weights or train first with --mode all.")

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    ckpt = torch.load(weights_path, map_location="cpu")
    input_mode = ckpt.get("input_mode", args.input_mode)
    base_channels = ckpt.get("base_channels", args.base_channels)
    img_size = ckpt.get("img_size", args.img_size)

    model = build_model(input_mode, base=base_channels).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    if args.file:
        files = [Path(args.file)]
    else:
        files = sorted(npy_dir.glob(args.pattern))
        files = [p for p in files if not p.name.startswith("._")]

    ds = LensWeakDataset(
        files,
        rgb_dir=rgb_dir,
        img_size=img_size,
        input_mode=input_mode,
        augment=False,
        pseudo_percentile=args.pseudo_percentile,
        min_area=args.min_area,
        save_pseudo_dir=(out_dir / "pseudo_masks" if args.save_pseudo else None),
    )

    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    prob_dir = out_dir / "pred_prob"
    mask_dir = out_dir / "pred_mask"
    overlay_dir = out_dir / "overlay"
    ensure_dir(prob_dir)
    ensure_dir(mask_dir)
    ensure_dir(overlay_dir)

    score_csv = out_dir / "lens_scores.csv"

    records = []

    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            name = batch["name"][0]

            logits = model(x)
            prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
            mask = (prob >= args.pred_thr).astype(np.float32)

            rgb = tensor_to_numpy_rgb(batch["rgb"][0])

            prob_path = prob_dir / f"{name}_prob.png"
            mask_path = mask_dir / f"{name}_mask.png"
            overlay_path = overlay_dir / f"{name}_overlay.png"

            save_gray_png(prob, prob_path)
            save_gray_png(mask, mask_path)

            overlay = make_overlay(rgb, mask, prob=prob, alpha=0.55)
            save_rgb_png(overlay, overlay_path)

            # score: top 1% probability mean + area
            flat = prob.reshape(-1)
            k = max(1, int(0.01 * flat.size))
            top_score = float(np.mean(np.partition(flat, -k)[-k:]))
            area_ratio = float(mask.mean())
            max_prob = float(prob.max())

            records.append({
                "name": name,
                "npy_path": batch["path"][0],
                "max_prob": max_prob,
                "top1pct_prob_mean": top_score,
                "mask_area_ratio": area_ratio,
                "prob_png": str(prob_path),
                "mask_png": str(mask_path),
                "overlay_png": str(overlay_path),
            })

            print(
                f"[INFER] {name}: "
                f"max_prob={max_prob:.4f}, "
                f"top1pct={top_score:.4f}, "
                f"area={area_ratio:.5f}"
            )

    with open(score_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "name",
            "npy_path",
            "max_prob",
            "top1pct_prob_mean",
            "mask_area_ratio",
            "prob_png",
            "mask_png",
            "overlay_png",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"[DONE] inference finished.")
    print(f"[INFO] scores: {score_csv}")
    print(f"[INFO] overlays: {overlay_dir}")


# =========================================================
# 7. Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["train", "infer", "all"],
        help="train: 只训练; infer: 只推理; all: 训练后对全部文件推理",
    )

    parser.add_argument(
        "--npy-dir",
        type=str,
        default="/work/yang/cosmos-web/real_cowls_lenses",
        help="real_cowls_lenses npy 文件夹",
    )

    parser.add_argument(
        "--rgb-dir",
        type=str,
        default="/work/yang/cosmos-web/real_cowls_lenses_rgb_all/rgb",
        help="已经合成好的 RGB 文件夹",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="/work/yang/cosmos-web/lens_unet_results",
        help="输出目录",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*_4band_stack.npy",
        help="npy 文件匹配模式",
    )

    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="只处理某一个指定 npy 文件；用于单图测试",
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="infer 模式下指定模型权重",
    )

    parser.add_argument(
        "--input-mode",
        type=str,
        default="both",
        choices=["rgb", "4band", "both"],
        help="输入模式：rgb=3通道, 4band=4通道, both=RGB+4band共7通道",
    )

    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=6.0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument(
        "--pseudo-percentile",
        type=float,
        default=96.5,
        help="pseudo mask residual 阈值百分位，越高越保守",
    )

    parser.add_argument(
        "--min-area",
        type=int,
        default=12,
        help="pseudo mask 连通域最小面积",
    )

    parser.add_argument(
        "--pred-thr",
        type=float,
        default=0.45,
        help="推理时二值化阈值",
    )

    parser.add_argument(
        "--save-pseudo",
        action="store_true",
        help="保存自动生成的 pseudo mask 和 pseudo overlay",
    )

    parser.add_argument(
        "--cuda",
        type=int,
        default=0,
        help="指定使用哪个 CUDA，例如 --cuda 0 或 --cuda 1",
    )

    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda}")
        torch.backends.cudnn.benchmark = True
        print(f"[INFO] using CUDA device: cuda:{args.cuda}")
        print(f"[INFO] GPU name: {torch.cuda.get_device_name(args.cuda)}")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available, using CPU.")

    best_weights = None

    if args.mode in ["train", "all"]:
        best_weights = train(args, device)

    if args.mode in ["infer", "all"]:
        infer(args, device, weights_path=best_weights)


if __name__ == "__main__":
    main()