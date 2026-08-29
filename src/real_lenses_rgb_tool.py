#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
real_lenses_rgb_tool.py

将 COSMOS-Web real_cowls_lenses 中的 4-band stack npy 文件恢复为 RGB 彩色图像。

默认输入：
    /work/yang/cosmos-web/real_cowls_lenses

默认文件格式：
    *_4band_stack.npy

默认假设四个波段顺序为：
    F115W, F150W, F277W, F444W

RGB 合成逻辑：
    R = F444W
    G = 0.65 * F277W + 0.35 * F150W
    B = 0.70 * F150W + 0.30 * F115W
"""

import argparse
import csv
import math
import random
from pathlib import Path
from collections import Counter

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BAND_ORDER = ["F115W", "F150W", "F277W", "F444W"]


def load_4band_npy(npy_path: Path) -> np.ndarray:
    """
    读取 4-band npy，并统一成 [H, W, 4]
    支持：
        [4, H, W]
        [H, W, 4]
        [1, 4, H, W]
        [1, H, W, 4]
        [H, 4, W]
    """
    if npy_path.name.startswith("._"):
        raise ValueError("跳过 macOS AppleDouble 元数据文件。")

    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim != 3:
        raise ValueError(f"不支持的数组维度: shape={arr.shape}")

    if arr.shape[0] == 4:
        arr = np.moveaxis(arr, 0, -1)  # [4,H,W] -> [H,W,4]
    elif arr.shape[-1] == 4:
        pass                           # [H,W,4]
    elif arr.shape[1] == 4:
        arr = np.moveaxis(arr, 1, -1)  # [H,4,W] -> [H,W,4]
    else:
        raise ValueError(f"无法识别 4-band 维度: shape={arr.shape}")

    return arr.astype(np.float32)


def robust_asinh_normalize(
    img: np.ndarray,
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
) -> np.ndarray:
    """
    天文图像常用的稳健归一化：
    percentile clipping + asinh stretch

    对 strong lens 比较推荐 pmax=99.5, stretch=8.0，
    因为 lens arcs 往往比较 faint，需要稍微拉伸。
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


def make_rgb(
    arr4: np.ndarray,
    mode: str = "jwst4",
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
) -> np.ndarray:
    """
    arr4: [H, W, 4]
    默认 band 顺序：
        0: F115W
        1: F150W
        2: F277W
        3: F444W
    """
    f115 = arr4[..., 0]
    f150 = arr4[..., 1]
    f277 = arr4[..., 2]
    f444 = arr4[..., 3]

    if mode == "jwst4":
        red = f444
        green = 0.65 * f277 + 0.35 * f150
        blue = 0.70 * f150 + 0.30 * f115

    elif mode == "simple":
        red = f444
        green = f277
        blue = f150

    elif mode == "blue115":
        red = f444
        green = f277
        blue = f115

    else:
        raise ValueError(f"未知 mode: {mode}")

    r = robust_asinh_normalize(red, pmin=pmin, pmax=pmax, stretch=stretch)
    g = robust_asinh_normalize(green, pmin=pmin, pmax=pmax, stretch=stretch)
    b = robust_asinh_normalize(blue, pmin=pmin, pmax=pmax, stretch=stretch)

    rgb = np.dstack([r, g, b])
    return np.clip(rgb, 0.0, 1.0)


def save_rgb(rgb: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out_path, rgb, origin="lower")


def save_panel(
    arr4: np.ndarray,
    rgb: np.ndarray,
    out_path: Path,
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
):
    """
    保存 F115W/F150W/F277W/F444W/RGB 五联图。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    titles = ["F115W", "F150W", "F277W", "F444W", "RGB"]

    for i in range(4):
        band_img = robust_asinh_normalize(
            arr4[..., i],
            pmin=pmin,
            pmax=pmax,
            stretch=stretch,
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


def save_grid(rgb_items, out_path: Path, cols: int = 8, max_items: int = 64):
    """
    保存总览拼图。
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
        ax.set_title(name, fontsize=5)
        ax.axis("off")

    plt.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def process_one_file(
    npy_path: Path,
    output_dir: Path,
    mode: str = "jwst4",
    pmin: float = 0.5,
    pmax: float = 99.5,
    stretch: float = 8.0,
    save_panel_flag: bool = False,
):
    """
    处理单个 npy 文件。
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
        raw = np.load(npy_path, allow_pickle=False)
        info["shape_raw"] = str(np.asarray(raw).shape)

        arr4 = load_4band_npy(npy_path)
        info["shape_hw4"] = str(arr4.shape)

        rgb = make_rgb(
            arr4,
            mode=mode,
            pmin=pmin,
            pmax=pmax,
            stretch=stretch,
        )

        rgb_path = output_dir / "rgb" / f"{npy_path.stem}_rgb.png"
        save_rgb(rgb, rgb_path)
        info["rgb_path"] = str(rgb_path)

        if save_panel_flag:
            panel_path = output_dir / "panel" / f"{npy_path.stem}_panel.png"
            save_panel(
                arr4,
                rgb,
                panel_path,
                pmin=pmin,
                pmax=pmax,
                stretch=stretch,
            )
            info["panel_path"] = str(panel_path)

        return info, rgb

    except Exception as e:
        info["status"] = "failed"
        info["error"] = str(e)
        return info, None


def write_summary_csv(records, out_csv: Path):
    if len(records) == 0:
        return

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default="/work/yang/cosmos-web/real_cowls_lenses",
        help="real_cowls_lenses 文件夹路径",
    )

    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="手动指定某一个 npy 文件。指定后只处理这一个文件。",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="/work/yang/cosmos-web/real_cowls_lenses_rgb",
        help="RGB 输出目录",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*_4band_stack.npy",
        help="批量搜索文件模式",
    )

    parser.add_argument(
        "--max",
        type=int,
        default=0,
        help="最多处理多少个文件；0 表示全部处理",
    )

    parser.add_argument(
        "--random-sample",
        type=int,
        default=0,
        help="随机抽样多少个文件；大于 0 时优先于 --max",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机抽样种子",
    )

    parser.add_argument(
        "--grid",
        type=int,
        default=64,
        help="preview_grid 中最多显示多少张",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="jwst4",
        choices=["jwst4", "simple", "blue115"],
        help="RGB 合成模式",
    )

    parser.add_argument(
        "--pmin",
        type=float,
        default=0.5,
        help="归一化下百分位",
    )

    parser.add_argument(
        "--pmax",
        type=float,
        default=99.5,
        help="归一化上百分位",
    )

    parser.add_argument(
        "--stretch",
        type=float,
        default=8.0,
        help="asinh stretch 强度",
    )

    parser.add_argument(
        "--save-panel",
        action="store_true",
        help="保存 F115W/F150W/F277W/F444W/RGB 五联图",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("===================================================")
    print("COSMOS-Web real_cowls_lenses 4-band -> RGB")
    print("===================================================")
    print(f"[INFO] Band order assumed: {BAND_ORDER}")
    print(f"[INFO] RGB mode: {args.mode}")
    print(f"[INFO] pmin={args.pmin}, pmax={args.pmax}, stretch={args.stretch}")
    print(f"[INFO] output: {output_dir}")
    print("===================================================\n")

    # 单文件模式
    if args.file:
        npy_path = Path(args.file)

        if not npy_path.exists():
            raise FileNotFoundError(f"指定文件不存在: {npy_path}")

        info, rgb = process_one_file(
            npy_path=npy_path,
            output_dir=output_dir,
            mode=args.mode,
            pmin=args.pmin,
            pmax=args.pmax,
            stretch=args.stretch,
            save_panel_flag=args.save_panel,
        )

        write_summary_csv([info], output_dir / "summary_single.csv")

        print("[DONE] 单文件处理完成")
        print(f"[INFO] file: {info['file']}")
        print(f"[INFO] raw shape: {info['shape_raw']}")
        print(f"[INFO] normalized shape: {info['shape_hw4']}")
        print(f"[INFO] RGB: {info['rgb_path']}")

        if args.save_panel:
            print(f"[INFO] panel: {info['panel_path']}")

        if info["status"] != "ok":
            print(f"[ERROR] {info['error']}")

        return

    # 批量模式
    input_dir = Path(args.input)

    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    files = sorted(input_dir.glob(args.pattern))
    files = [p for p in files if not p.name.startswith("._")]

    if len(files) == 0:
        print(f"[ERROR] 没有找到文件: {input_dir / args.pattern}")
        return

    if args.random_sample > 0:
        rng = random.Random(args.seed)
        n = min(args.random_sample, len(files))
        files = sorted(rng.sample(files, n))
    elif args.max > 0:
        files = files[:args.max]

    print(f"[INFO] 输入目录: {input_dir}")
    print(f"[INFO] 文件模式: {args.pattern}")
    print(f"[INFO] 待处理文件数: {len(files)}")

    records = []
    rgb_items = []
    shape_counter = Counter()
    status_counter = Counter()

    for idx, npy_path in enumerate(files, start=1):
        info, rgb = process_one_file(
            npy_path=npy_path,
            output_dir=output_dir,
            mode=args.mode,
            pmin=args.pmin,
            pmax=args.pmax,
            stretch=args.stretch,
            save_panel_flag=args.save_panel,
        )

        records.append(info)
        status_counter[info["status"]] += 1

        if info["shape_hw4"]:
            shape_counter[info["shape_hw4"]] += 1

        if rgb is not None and len(rgb_items) < args.grid:
            rgb_items.append((npy_path.stem, rgb))

        if idx % 20 == 0 or idx == len(files):
            print(f"[INFO] processed {idx}/{len(files)}")

    write_summary_csv(records, output_dir / "summary.csv")

    if len(rgb_items) > 0:
        save_grid(
            rgb_items,
            output_dir / "preview_grid.png",
            cols=8,
            max_items=args.grid,
        )

    print("\n================= DONE =================")
    print(f"成功: {status_counter['ok']}")
    print(f"失败: {status_counter['failed']}")
    print(f"summary: {output_dir / 'summary.csv'}")
    print(f"preview: {output_dir / 'preview_grid.png'}")

    print("\n[规范化后 shape 统计]")
    for k, v in shape_counter.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()