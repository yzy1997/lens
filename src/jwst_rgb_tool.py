#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
jwst_rgb_tool.py

功能：
1. 批量把 JWST 四波段 .npy 文件合成为 RGB 图
2. 支持指定单个 .npy 文件生成 RGB
3. 支持保存四个 band + RGB 的检查面板图
4. 支持随机抽样、预览拼图、shape 统计
5. 支持可选 GPU 加速（PyTorch）

默认假设波段顺序为：
    F115W, F150W, F277W, F444W

常见用法见文件底部说明。
"""

import os
import math
import csv
import argparse
import random
from pathlib import Path
from collections import Counter

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------
# 可选：tqdm 进度条
# -----------------------------
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

# -----------------------------
# 可选：PyTorch GPU 加速
# -----------------------------
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


BAND_ORDER = ["F115W", "F150W", "F277W", "F444W"]


# =========================================================
# 1. 读入与 shape 规范化
# =========================================================
def load_4band_npy(npy_path: Path) -> np.ndarray:
    """
    读取单个 4-band npy 文件，并统一输出成 [H, W, 4]
    支持格式：
        [4, H, W]
        [H, W, 4]
        [1, 4, H, W]
        [1, H, W, 4]
        [H, 4, W]（少见，也兼容一下）
    """
    if npy_path.name.startswith("._"):
        raise ValueError("这是 macOS 的 AppleDouble 元数据文件，不是真实图像数据。")

    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 3:
        raise ValueError(f"不支持的数组维度: shape={arr.shape}")

    # [4, H, W] -> [H, W, 4]
    if arr.shape[0] == 4:
        arr = np.moveaxis(arr, 0, -1)

    # [H, W, 4] -> 保持
    elif arr.shape[-1] == 4:
        pass

    # [H, 4, W] -> [H, W, 4]
    elif arr.shape[1] == 4:
        arr = np.moveaxis(arr, 1, -1)

    else:
        raise ValueError(f"无法识别 4-band 维度，shape={arr.shape}")

    return arr.astype(np.float32)


# =========================================================
# 2. 归一化（NumPy / Torch 两套）
# =========================================================
def robust_asinh_normalize_numpy(
    img: np.ndarray,
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
) -> np.ndarray:
    """
    用 NumPy 做稳健归一化 + asinh stretch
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


def robust_asinh_normalize_torch(
    img: np.ndarray,
    device: str = "cuda",
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
) -> np.ndarray:
    """
    用 PyTorch 在 GPU/CPU 上做稳健归一化 + asinh stretch
    返回 numpy array
    """
    if not TORCH_AVAILABLE:
        return robust_asinh_normalize_numpy(img, pmin=pmin, pmax=pmax, stretch=stretch)

    t = torch.as_tensor(img, dtype=torch.float32, device=device)
    finite_mask = torch.isfinite(t)
    valid = t[finite_mask]

    if valid.numel() < 10:
        return np.zeros_like(img, dtype=np.float32)

    qmin = pmin / 100.0
    qmax = pmax / 100.0

    lo = torch.quantile(valid, qmin)
    hi = torch.quantile(valid, qmax)

    if (not torch.isfinite(lo)) or (not torch.isfinite(hi)) or (hi <= lo):
        return np.zeros_like(img, dtype=np.float32)

    x = (t - lo) / (hi - lo)
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = torch.clamp(x, 0.0, 1.0)

    if stretch > 0:
        x = torch.asinh(stretch * x) / math.asinh(stretch)

    x = torch.clamp(x, 0.0, 1.0)
    return x.detach().cpu().numpy().astype(np.float32)


def normalize_channel(
    img: np.ndarray,
    backend: str = "numpy",
    device: str = "cpu",
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
) -> np.ndarray:
    if backend == "torch":
        return robust_asinh_normalize_torch(
            img, device=device, pmin=pmin, pmax=pmax, stretch=stretch
        )
    else:
        return robust_asinh_normalize_numpy(
            img, pmin=pmin, pmax=pmax, stretch=stretch
        )


# =========================================================
# 3. RGB 合成
# =========================================================
def make_rgb(
    arr4: np.ndarray,
    backend: str = "numpy",
    device: str = "cpu",
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
    mode: str = "jwst4",
) -> np.ndarray:
    """
    arr4: [H, W, 4]
    band order:
        F115W, F150W, F277W, F444W
    """
    f115 = arr4[..., 0]
    f150 = arr4[..., 1]
    f277 = arr4[..., 2]
    f444 = arr4[..., 3]

    if mode == "jwst4":
        # 推荐的四波段混合方式
        red   = f444
        green = 0.65 * f277 + 0.35 * f150
        blue  = 0.70 * f150 + 0.30 * f115

    elif mode == "simple":
        red   = f444
        green = f277
        blue  = f150

    elif mode == "blue115":
        red   = f444
        green = f277
        blue  = f115

    else:
        raise ValueError(f"未知的 mode: {mode}")

    r = normalize_channel(red,   backend=backend, device=device, pmin=pmin, pmax=pmax, stretch=stretch)
    g = normalize_channel(green, backend=backend, device=device, pmin=pmin, pmax=pmax, stretch=stretch)
    b = normalize_channel(blue,  backend=backend, device=device, pmin=pmin, pmax=pmax, stretch=stretch)

    rgb = np.dstack([r, g, b])
    return np.clip(rgb, 0.0, 1.0)


# =========================================================
# 4. 输出图像
# =========================================================
def save_rgb_image(rgb: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out_path, rgb, origin="lower")


def save_panel_image(
    arr4: np.ndarray,
    rgb: np.ndarray,
    out_path: Path,
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
):
    """
    保存 4 个 band + RGB 的五联图
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    titles = ["F115W", "F150W", "F277W", "F444W", "RGB"]

    for i in range(4):
        band_img = robust_asinh_normalize_numpy(
            arr4[..., i], pmin=pmin, pmax=pmax, stretch=stretch
        )
        axes[i].imshow(band_img, cmap="gray", origin="lower")
        axes[i].set_title(titles[i], fontsize=10)
        axes[i].axis("off")

    axes[4].imshow(rgb, origin="lower")
    axes[4].set_title("RGB", fontsize=10)
    axes[4].axis("off")

    plt.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_preview_grid(rgb_items, out_path: Path, cols: int = 8, max_items: int = 64):
    """
    保存总览拼图
    rgb_items: [(name, rgb), ...]
    """
    rgb_items = rgb_items[:max_items]
    if len(rgb_items) == 0:
        return

    rows = int(np.ceil(len(rgb_items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.0))
    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for ax, (name, rgb) in zip(axes, rgb_items):
        ax.imshow(rgb, origin="lower")
        ax.set_title(name, fontsize=6)
        ax.axis("off")

    plt.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 5. 文件发现与筛选
# =========================================================
def discover_npy_files(input_dir: Path, recursive: bool = False):
    if recursive:
        files = sorted(input_dir.rglob("*_4band.npy"))
    else:
        files = sorted(input_dir.glob("*_4band.npy"))

    files = [p for p in files if not p.name.startswith("._")]
    return files


def select_files(files, max_count=0, random_sample=0, seed=42):
    """
    优先级：
    - 如果 random_sample > 0，则随机抽样
    - 否则如果 max_count > 0，则取前 max_count
    - 否则全量
    """
    files = list(files)

    if random_sample > 0:
        n = min(random_sample, len(files))
        rng = random.Random(seed)
        files = rng.sample(files, n)
        files = sorted(files)

    elif max_count > 0:
        files = files[:max_count]

    return files


# =========================================================
# 6. 单文件处理
# =========================================================
def process_one_file(
    npy_path: Path,
    output_dir: Path,
    backend: str = "numpy",
    device: str = "cpu",
    pmin: float = 1.0,
    pmax: float = 99.7,
    stretch: float = 5.0,
    mode: str = "jwst4",
    save_panel: bool = False,
):
    """
    处理单个文件，返回处理信息字典
    """
    info = {
        "file": str(npy_path),
        "name": npy_path.stem,
        "status": "ok",
        "shape_raw": "",
        "shape_hw4": "",
        "rgb_path": "",
        "panel_path": "",
        "error": "",
    }

    try:
        arr_raw = np.load(npy_path, allow_pickle=False)
        info["shape_raw"] = str(np.asarray(arr_raw).shape)

        arr4 = load_4band_npy(npy_path)
        info["shape_hw4"] = str(arr4.shape)

        rgb = make_rgb(
            arr4,
            backend=backend,
            device=device,
            pmin=pmin,
            pmax=pmax,
            stretch=stretch,
            mode=mode,
        )

        rgb_dir = output_dir / "rgb"
        panel_dir = output_dir / "panel"

        rgb_path = rgb_dir / f"{npy_path.stem}_rgb.png"
        save_rgb_image(rgb, rgb_path)
        info["rgb_path"] = str(rgb_path)

        if save_panel:
            panel_path = panel_dir / f"{npy_path.stem}_panel.png"
            save_panel_image(
                arr4, rgb, panel_path,
                pmin=pmin, pmax=pmax, stretch=stretch
            )
            info["panel_path"] = str(panel_path)

        return info, rgb

    except Exception as e:
        info["status"] = "failed"
        info["error"] = str(e)
        return info, None


# =========================================================
# 7. 工具函数
# =========================================================
def decide_backend_and_device(device_arg: str):
    """
    根据用户参数选择 backend/device
    返回:
        backend: "numpy" 或 "torch"
        device : "cpu" 或 "cuda"
    """
    if device_arg == "cpu":
        return "numpy", "cpu"

    if device_arg == "gpu":
        if TORCH_AVAILABLE and torch.cuda.is_available():
            return "torch", "cuda"
        else:
            print("[WARN] 请求使用 GPU，但未检测到可用的 PyTorch CUDA，自动退回 CPU。")
            return "numpy", "cpu"

    if device_arg == "auto":
        if TORCH_AVAILABLE and torch.cuda.is_available():
            return "torch", "cuda"
        else:
            return "numpy", "cpu"

    raise ValueError(f"未知 device 参数: {device_arg}")


def write_summary_csv(records, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if len(records) == 0:
        return

    fieldnames = list(records[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# =========================================================
# 8. 主程序
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="JWST 4-band NPY -> RGB 工具")

    # 输入方式：目录 or 单文件
    parser.add_argument(
        "--input",
        type=str,
        default="/work/yang/54k_cw_candidates",
        help="批量模式时的输入目录"
    )
    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="指定单个 .npy 文件路径；指定后只处理这一张"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="/work/yang/54k_rgb_preview",
        help="输出目录"
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="是否递归搜索子目录"
    )

    parser.add_argument(
        "--max",
        type=int,
        default=0,
        help="最多处理多少个文件；0 表示不限制"
    )
    parser.add_argument(
        "--random-sample",
        type=int,
        default=0,
        help="随机抽样多少个文件；>0 时优先于 --max"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机抽样种子"
    )

    parser.add_argument(
        "--grid",
        type=int,
        default=64,
        help="预览拼图最多展示多少张"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="jwst4",
        choices=["jwst4", "simple", "blue115"],
        help="RGB 合成模式"
    )

    parser.add_argument(
        "--pmin",
        type=float,
        default=1.0,
        help="归一化下百分位"
    )
    parser.add_argument(
        "--pmax",
        type=float,
        default=99.7,
        help="归一化上百分位"
    )
    parser.add_argument(
        "--stretch",
        type=float,
        default=5.0,
        help="asinh stretch 强度"
    )

    parser.add_argument(
        "--save-panel",
        action="store_true",
        help="是否保存 4-band + RGB 的五联图"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="是否使用 GPU；auto 会自动检测"
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    backend, device = decide_backend_and_device(args.device)

    print("===================================================")
    print("JWST 4-band -> RGB 工具")
    print("===================================================")
    print(f"[INFO] 输出目录: {output_dir}")
    print(f"[INFO] 后端: {backend}")
    print(f"[INFO] device: {device}")
    print(f"[INFO] 假设波段顺序: {BAND_ORDER}")
    print(f"[INFO] RGB 模式: {args.mode}")
    print(f"[INFO] save_panel: {args.save_panel}")
    print("===================================================\n")

    # --------------------------
    # 单文件模式
    # --------------------------
    if args.file:
        npy_path = Path(args.file)
        if not npy_path.exists():
            raise FileNotFoundError(f"指定文件不存在: {npy_path}")

        info, rgb = process_one_file(
            npy_path=npy_path,
            output_dir=output_dir,
            backend=backend,
            device=device,
            pmin=args.pmin,
            pmax=args.pmax,
            stretch=args.stretch,
            mode=args.mode,
            save_panel=args.save_panel,
        )

        summary_csv = output_dir / "summary_single.csv"
        write_summary_csv([info], summary_csv)

        print("[DONE] 单文件处理完成")
        print(f"[INFO] 文件: {info['file']}")
        print(f"[INFO] 原始 shape: {info['shape_raw']}")
        print(f"[INFO] 规范化后 shape: {info['shape_hw4']}")
        print(f"[INFO] RGB 输出: {info['rgb_path']}")
        if args.save_panel:
            print(f"[INFO] Panel 输出: {info['panel_path']}")
        if info["status"] != "ok":
            print(f"[WARN] 处理失败: {info['error']}")
        return

    # --------------------------
    # 批量模式
    # --------------------------
    input_dir = Path(args.input)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    files = discover_npy_files(input_dir, recursive=args.recursive)

    if len(files) == 0:
        print("[ERROR] 没有找到合法的 *_4band.npy 文件。")
        print("[HINT] 请确认目录下是真实 .npy，而不是 ._ 开头的元数据文件。")
        return

    files = select_files(
        files,
        max_count=args.max,
        random_sample=args.random_sample,
        seed=args.seed
    )

    print(f"[INFO] 找到文件数: {len(files)}")
    print()

    records = []
    rgb_items = []
    raw_shape_counter = Counter()
    hw4_shape_counter = Counter()
    status_counter = Counter()

    for npy_path in tqdm(files, desc="Processing"):
        info, rgb = process_one_file(
            npy_path=npy_path,
            output_dir=output_dir,
            backend=backend,
            device=device,
            pmin=args.pmin,
            pmax=args.pmax,
            stretch=args.stretch,
            mode=args.mode,
            save_panel=args.save_panel,
        )

        records.append(info)
        status_counter[info["status"]] += 1

        if info["shape_raw"]:
            raw_shape_counter[info["shape_raw"]] += 1
        if info["shape_hw4"]:
            hw4_shape_counter[info["shape_hw4"]] += 1

        if rgb is not None and len(rgb_items) < args.grid:
            rgb_items.append((npy_path.stem, rgb))

    # 保存 summary
    write_summary_csv(records, output_dir / "summary.csv")

    # 保存预览拼图
    if len(rgb_items) > 0:
        save_preview_grid(
            rgb_items,
            out_path=output_dir / "preview_grid.png",
            cols=8,
            max_items=args.grid
        )

    print("\n================= 处理完成 =================")
    print(f"成功: {status_counter['ok']}")
    print(f"失败: {status_counter['failed']}")
    print(f"summary: {output_dir / 'summary.csv'}")
    if len(rgb_items) > 0:
        print(f"preview grid: {output_dir / 'preview_grid.png'}")

    print("\n[shape 统计] 原始 shape TOP 10:")
    for k, v in raw_shape_counter.most_common(10):
        print(f"  {k:>20s} : {v}")

    print("\n[shape 统计] 规范化后 shape TOP 10:")
    for k, v in hw4_shape_counter.most_common(10):
        print(f"  {k:>20s} : {v}")


if __name__ == "__main__":
    main()