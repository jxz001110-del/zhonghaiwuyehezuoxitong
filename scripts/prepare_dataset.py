# -*- coding: utf-8 -*-
"""
合并多个建筑缺陷公开数据集 → 统一 YOLO 多类别训练集。

背景：不同公开数据集的类别名、class_id 顺序各不相同。
本脚本把它们合并成一套统一类别体系，重映射 class_id，划分 train/val，
并生成训练所需的 dataset.yaml。

使用步骤：
  1. 下载数据集（推荐 Ultralytics / Roboflow 的 YOLO 格式导出包）
  2. 解压到 data/raw/<数据集名>/，目录内需含 images/ 与 labels/
     （labels/*.txt 每行 "class_id cx cy w h"，坐标归一化到 0~1）
  3. 在下方 DATASETS 列表填每个数据集的目录名与「源类别名顺序」（按 class_id）
  4. 运行：python scripts/prepare_dataset.py

输出：data/yolo/ 下的统一数据集与 dataset.yaml。
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 统一类别表：顺序即最终模型 class_id。可按需增删。
UNIFIED_CLASSES = [
    "裂缝", "渗漏", "脱落", "锈蚀", "鼓胀",
    "剥落", "钢筋裸露", "泛碱", "污渍", "侵蚀", "空鼓",
]

# 源类别名 → 统一中文类别名（匹配时忽略大小写与 _ - 空格差异）
SRC_TO_CN = {
    "crack": "裂缝", "cracks": "裂缝",
    "leakage": "渗漏", "leak": "渗漏",
    "abscission": "脱落", "peeling": "脱落", "material loss": "脱落",
    "corrosion": "锈蚀", "corrosion stain": "锈蚀", "rust": "锈蚀",
    "bulge": "鼓胀", "bulging": "鼓胀", "surface bulges": "鼓胀",
    "spalling": "剥落", "spallation": "剥落",
    "exposed bars": "钢筋裸露", "exposed reinforcement bar": "钢筋裸露",
    "efflorescence": "泛碱",
    "stain": "污渍", "stains": "污渍",
    "erosion": "侵蚀",
    "hollow": "空鼓", "hollow areas": "空鼓",
}

# 待合并的数据集（按实际下载目录/类别名填写）
DATASETS = [
    # {"name": "mbdd2025", "names": ["crack", "leakage", "abscission", "corrosion", "bulge"]},
    # {"name": "codebrim", "names": ["crack", "spallation", "efflorescence", "exposed_reinforcement_bar", "corrosion_stain", "background"]},
]


def norm(s: str) -> str:
    key = str(s).strip().lower()
    for ch in ("_", "-"):
        key = key.replace(ch, " ")
    return " ".join(key.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=float, default=0.9, help="训练集占比，默认 0.9")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src_map = {norm(k): v for k, v in SRC_TO_CN.items()}
    cn_to_id = {cn: i for i, cn in enumerate(UNIFIED_CLASSES)}

    out_root = ROOT / "data" / "yolo"
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    all_items: list[tuple[str, str]] = []  # (原始图片绝对路径, 新label文本)

    for ds in DATASETS:
        name = ds["name"]
        names = ds["names"]
        src_dir = ROOT / "data" / "raw" / name
        img_dir = src_dir / "images"
        lbl_dir = src_dir / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            raise SystemExit(f"[{name}] 缺少 images/ 或 labels/ 目录：{src_dir}")

        img_exts = (".jpg", ".jpeg", ".png", ".bmp")
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in img_exts:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            new_lines = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                src_cn = norm(names[int(float(parts[0]))])
                cn = src_map.get(src_cn)
                if cn is None or cn not in cn_to_id:
                    continue  # 跳过未映射的类（如 background）
                parts[0] = str(cn_to_id[cn])
                new_lines.append(" ".join(parts))
            if not new_lines:
                continue
            all_items.append((str(img), "\n".join(new_lines)))

    if not all_items:
        raise SystemExit("未收集到任何标注样本，请检查 DATASETS 配置与 data/raw/ 目录。")

    random.seed(args.seed)
    random.shuffle(all_items)
    n_train = int(len(all_items) * args.split)

    for idx, (img_path, label_text) in enumerate(all_items):
        split = "train" if idx < n_train else "val"
        img = Path(img_path)
        # 用 "数据集名_原文件名" 避免不同数据集重名冲突
        stem = f"{img.parent.parent.name}_{img.stem}"
        shutil.copy(img, out_root / "images" / split / f"{stem}{img.suffix.lower()}")
        (out_root / "labels" / split / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    yaml_lines = [
        f"path: {out_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for i, cn in enumerate(UNIFIED_CLASSES):
        yaml_lines.append(f"  {i}: {cn}")
    (out_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(f"完成：训练 {n_train} 张，验证 {len(all_items) - n_train} 张")
    print(f"数据集配置：{out_root / 'dataset.yaml'}")
    print(f"统一类别：{UNIFIED_CLASSES}")


if __name__ == "__main__":
    main()
