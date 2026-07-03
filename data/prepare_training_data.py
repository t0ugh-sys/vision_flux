#!/usr/bin/env python3
"""
Vision Banana - 训练数据准备（离线版）

无需下载任何模型：
  - 边缘检测: OpenCV Canny
  - 目标检测: COCO128 YOLO 标注 → bbox 可视化图

Usage:
    python data/prepare_training_data.py --image_dir /HDD1/datasets/coco128/images/train2017 --tasks edge_detection,object_detection --max_images 128
"""
import os, sys, json, argparse, shutil
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VISION_TASKS

# COCO class names
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# 颜色映射
CLASS_COLORS = {}
rng = np.random.RandomState(42)
for i in range(len(COCO_CLASSES)):
    CLASS_COLORS[i] = tuple(rng.randint(60, 255, 3).tolist())


def load_yolo_labels(label_dir: Path, img_name: str, img_w: int, img_h: int) -> List[Dict]:
    """加载 YOLO 格式标注 (cx, cy, w, h 归一化)"""
    stem = Path(img_name).stem
    label_path = label_dir / f"{stem}.txt"
    if not label_path.exists():
        return []

    boxes = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
                # 归一化 → 像素坐标
                x1 = int((cx - w / 2) * img_w)
                y1 = int((cy - h / 2) * img_h)
                x2 = int((cx + w / 2) * img_w)
                y2 = int((cy + h / 2) * img_h)
                boxes.append({
                    "cls": cls_id,
                    "name": COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}",
                    "bbox": (x1, y1, x2, y2),
                })
    return boxes


def generate_edge_maps(image_dir: Path, output_dir: Path, max_images: int,
                       low_thresh: int = 50, high_thresh: int = 150):
    """Canny 边缘检测（纯离线）"""
    image_files = sorted(image_dir.glob("*"))
    image_files = [f for f in image_files if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if max_images > 0:
        image_files = image_files[:max_images]

    edge_dir = output_dir / "edge"
    edge_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for img_path in tqdm(image_files, desc="[Canny Edge]"):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        blur = cv2.GaussianBlur(img, (5, 5), 1.0)
        edges = cv2.Canny(blur, low_thresh, high_thresh)
        out_path = edge_dir / f"{img_path.stem}_edge.png"
        Image.fromarray(edges).save(str(out_path))
        results.append((img_path.name, f"edge/{out_path.name}"))

    print(f"  → {len(results)} edge maps saved to {edge_dir}")
    return results


def generate_object_detection_visualizations(
    image_dir: Path, label_dir: Path, output_dir: Path, max_images: int
):
    """YOLO 标注 → 目标检测 bbox 可视化图"""
    image_files = sorted(image_dir.glob("*"))
    image_files = [f for f in image_files if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if max_images > 0:
        image_files = image_files[:max_images]

    det_dir = output_dir / "detection"
    det_dir.mkdir(parents=True, exist_ok=True)

    results = []
    skipped = 0
    for img_path in tqdm(image_files, desc="[Detection Viz]"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        boxes = load_yolo_labels(label_dir, img_path.name, w, h)
        if not boxes:
            skipped += 1
            continue

        # 画 bbox
        viz = img.copy()
        for b in boxes:
            x1, y1, x2, y2 = b["bbox"]
            color = CLASS_COLORS.get(b["cls"], (0, 255, 255))
            cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)
            label = b["name"]
            cv2.putText(viz, label, (x1, max(y1 - 5, 15)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        out_path = det_dir / f"{img_path.stem}_det.png"
        cv2.imwrite(str(out_path), viz)
        results.append((img_path.name, f"detection/{out_path.name}"))

    print(f"  → {len(results)} detection viz saved ({skipped} skipped without labels)")
    return results


def create_manifest(
    image_dir: Path,
    output_dir: Path,
    max_images: int,
    tasks: List[str],
    manifest_path: Path,
):
    """生成 manifest.jsonl"""
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(image_dir.glob("*"))
    image_files = [f for f in image_files if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if max_images > 0:
        image_files = image_files[:max_images]

    input_dir = output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    for img_path in tqdm(image_files, desc="[Manifest]"):
        dst = input_dir / img_path.name
        if not dst.exists():
            shutil.copy2(img_path, dst)

        for task_name in tasks:
            task = VISION_TASKS.get(task_name)
            if task is None:
                continue

            suffix_map = {
                "edge_detection": f"edge/{img_path.stem}_edge.png",
                "object_detection": f"detection/{img_path.stem}_det.png",
                "depth_estimation": f"depth/{img_path.stem}_depth.png",
            }
            output_rel = suffix_map.get(task_name)
            output_abs = output_dir / output_rel

            if output_abs.exists():
                lines.append({
                    "input": f"input/{img_path.name}",
                    "output": output_rel,
                    "instruction": task.instruction,
                    "task": task_name,
                })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    cnt = Counter(l["task"] for l in lines)
    print(f"\n[Manifest] {len(lines)} entries → {manifest_path}")
    for t, c in cnt.items():
        print(f"  {t}: {c}")


def main():
    parser = argparse.ArgumentParser(description="Vision Banana - 训练数据准备 (离线)")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="原始图片目录")
    parser.add_argument("--label_dir", type=str, default=None,
                        help="YOLO 标注目录 (用于目标检测)")
    parser.add_argument("--output_dir", type=str,
                        default=str(Path(__file__).parent.parent / "data" / "train"),
                        help="输出目录")
    parser.add_argument("--tasks", type=str, default="edge_detection",
                        help="edge_detection,object_detection")
    parser.add_argument("--max_images", type=int, default=128)
    parser.add_argument("--skip_edge", action="store_true")
    parser.add_argument("--skip_detection", action="store_true")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    tasks = [t.strip() for t in args.tasks.split(",")]

    # 自动检测 label_dir
    label_dir = Path(args.label_dir) if args.label_dir else None
    if label_dir is None and "object_detection" in tasks:
        # 尝试自动发现
        for candidate in [
            image_dir.parent.parent / "labels" / image_dir.name,
            image_dir.parent / "labels",
        ]:
            if candidate.exists():
                label_dir = candidate
                break

    print("=" * 60)
    print("[Vision Banana] 训练数据准备")
    print(f"  图片目录: {image_dir}")
    print(f"  标注目录: {label_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  任务: {tasks}")
    print(f"  最大图片: {args.max_images}")

    if "edge_detection" in tasks and not args.skip_edge:
        generate_edge_maps(image_dir, output_dir, args.max_images)

    if "object_detection" in tasks and not args.skip_detection:
        if label_dir is None:
            print("[WARNING] object_detection 需要 --label_dir")
        else:
            generate_object_detection_visualizations(
                image_dir, label_dir, output_dir, args.max_images
            )

    create_manifest(image_dir, output_dir, args.max_images, tasks,
                    output_dir / "manifest.jsonl")

    print("=" * 60)
    print("[Vision Banana] Done!")


if __name__ == "__main__":
    main()
