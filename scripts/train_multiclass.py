# -*- coding: utf-8 -*-
"""
YOLO 多类别缺陷检测训练脚本（GPU）。

用法：
    python scripts/train_multiclass.py --epochs 100 --imgsz 640 --batch 16 --weights yolov8s.pt

前置：先运行 scripts/prepare_dataset.py 生成 data/yolo/dataset.yaml。
完成后自动把 best.pt 复制为 models/multiclass.pt，系统侧边栏即可切换使用。
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO 多类别缺陷检测训练")
    ap.add_argument("--weights", default="yolov8s.pt", help="预训练权重（yolov8n/s/m/l/x）")
    ap.add_argument("--epochs", type=int, default=100, help="训练轮数")
    ap.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    ap.add_argument("--batch", type=int, default=16, help="batch size（按显存调，OOM 就调小）")
    ap.add_argument("--device", default="0", help="设备：'0'=GPU0，'cpu'=CPU")
    args = ap.parse_args()

    data_yaml = ROOT / "data" / "yolo" / "dataset.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"未找到 {data_yaml}，请先运行 scripts/prepare_dataset.py")

    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        amp=False,
        workers=0,
        project=str(ROOT / "runs"),
        name="multiclass-training",
        exist_ok=True,
    )

    best = ROOT / "runs" / "multiclass-training" / "weights" / "best.pt"
    if best.exists():
        dest = ROOT / "models" / "multiclass.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, dest)
        print(f"已导出模型 → {dest}")
    else:
        print("未找到 best.pt，请检查训练输出。")


if __name__ == "__main__":
    main()
