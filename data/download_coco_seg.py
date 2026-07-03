#!/usr/bin/env python3
"""
下载 COCO 2017 分割数据集，转换为 Vision Banana 训练格式。

Download:
  - val2017 images (1GB, 5000 images)
  - panoptic_val2017 annotations (~100MB)
  - panoptic semantic label colors

输出格式:
  data/train/
  ├── input/          # 原始 RGB 图片
  ├── seg/            # 语义分割 mask（彩色图）
  ├── depth/          # 深度图（如果需要）
  ├── edge/           # 边缘图（如果需要）
  └── manifest.jsonl  # {input, output, instruction, task}

Usage:
    # 下载 + 转换全部
    python data/download_coco_seg.py --max_images 500

    # 只转换（已下载）
    python data/download_coco_seg.py --download_only
    python data/download_coco_seg.py --convert_only --max_images 500
"""
import os, sys, json, argparse, shutil
from pathlib import Path
from io import BytesIO
from typing import Dict, Tuple, List
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VISION_TASKS, PROJECT_ROOT

# COCO 2017 URLs
COCO_BASE = "http://images.cocodataset.org/zips"
ANNOTATION_BASE = "http://images.cocodataset.org/annotations"

FILES = {
    "val2017": f"{COCO_BASE}/val2017.zip",            # ~1GB
    "panoptic_val2017": f"{ANNOTATION_BASE}/panoptic_annotations_trainval2017.zip",  # ~821MB (includes train)
}

DATA_DIR = PROJECT_ROOT / "data" / "coco"
DOWNLOAD_DIR = DATA_DIR / "downloads"


def download_file(url: str, dest: Path):
    """下载文件带进度条"""
    import urllib.request

    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [downloading] {dest.name} ({url})")

    def _progress(count, block_size, total_size):
        if total_size > 0:
            pct = min(count * block_size / total_size * 100, 100)
            mb = count * block_size / 1e6
            total_mb = total_size / 1e6
            print(f"\r    {mb:.0f}/{total_mb:.0f} MB ({pct:.0f}%)", end="", flush=True)

    urllib.request.urlretrieve(url, str(dest), _progress)
    print()  # newline


def download_coco():
    """下载 COCO val2017 + panoptic 标注"""
    print("=" * 60)
    print("[COCO Download] 下载 COCO 2017 Val + Panoptic Annotations")
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    for name, url in FILES.items():
        dest = DOWNLOAD_DIR / f"{name}.zip"
        download_file(url, dest)

    print("[COCO Download] Complete!")


def extract_zips():
    """解压下载的 zip 文件"""
    import zipfile

    print("[COCO Extract] Extracting...")
    for name in FILES:
        zip_path = DOWNLOAD_DIR / f"{name}.zip"
        if not zip_path.exists():
            print(f"  [skip] {name}.zip not found")
            continue

        extract_dir = DOWNLOAD_DIR
        # Check if already extracted
        if name == "val2017":
            marker = DOWNLOAD_DIR / "val2017"
        else:
            marker = DOWNLOAD_DIR / "annotations"

        if marker.exists():
            print(f"  [skip] {name} already extracted")
            continue

        print(f"  [extracting] {name}.zip → {extract_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(str(extract_dir))

    print("[COCO Extract] Done!")


def load_panoptic_annotations(ann_file: Path) -> Dict:
    """加载 panoptic 标注 (JSON)"""
    # Panoptic annotations can be in:
    # annotations/panoptic_val2017.json
    with open(ann_file) as f:
        return json.load(f)


def convert_panoptic_to_segmentation(
    panoptic_img_path: Path,
    categories: List[Dict],
    output_size: Tuple[int, int] = None,
) -> Image.Image:
    """
    将 COCO panoptic PNG → 彩色语义分割图

    COCO panoptic PNG: 每个像素值是 segment_id
    panoptic annotation: 每个 segment 有 category_id
    COCO stuff categories: 每个有预设颜色
    """
    # 加载 panoptic mask
    pan_img = Image.open(panoptic_img_path)
    if pan_img.mode != "I":  # COCO panoptic is 16-bit
        pan_img = pan_img.convert("I")

    pan = np.array(pan_img, dtype=np.int32)

    # 构建 segment_id → color 映射
    # COCO panoptic: pixel = R + G*256 + B*256*256 encodes segment_id
    # For newer format, it might be directly segment_id as 32-bit

    # 创建 RGB 输出
    h, w = pan.shape
    seg_rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # COCO stuff 颜色映射 (标准 COCO 颜色)
    # 如果 annotations JSON 有 stuff 的 color
    id_to_color = {}
    for cat in categories:
        if "color" in cat:
            id_to_color[cat["id"]] = tuple(cat["color"])
        else:
            # Random consistent color
            np.random.seed(cat["id"])
            id_to_color[cat["id"]] = tuple(np.random.randint(50, 255, 3))

    print(f"  [{panoptic_img_path.name}] Building segment→color map...")

    # 需要 panoptic annotation JSON 来映射 segment_id → category_id
    # 这里假设我们已经有 annotations dict
    return None  # Returns below after proper mapping


def convert_coco_to_vision_banana(
    max_images: int = 500,
    output_dir: Path = None,
):
    """
    转换 COCO panoptic → Vision Banana 训练数据

    流程:
    1. 读取 panoptic_val2017.json → 获取图片/标注对应关系
    2. 对每张图: panoptic PNG → 彩色语义分割图
    3. 复制原图到 input/，分割图到 seg/
    4. 生成 manifest.jsonl
    """
    import pycocotools.coco as coco_module

    output_dir = output_dir or (PROJECT_ROOT / "data" / "train")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 路径
    val_dir = DOWNLOAD_DIR / "val2017"
    ann_dir = DOWNLOAD_DIR / "annotations"
    panoptic_json = ann_dir / "panoptic_val2017.json"

    # Also search for panoptic annotations in the panoptic_val2017 folder
    panoptic_img_dir = ann_dir / "panoptic_val2017"
    if not panoptic_img_dir.exists():
        panoptic_img_dir = ann_dir / "panoptic" / "val2017"

    # Fallback: search for panoptic annotation folders
    if not panoptic_json.exists():
        for p in ann_dir.rglob("panoptic_*2017.json"):
            panoptic_json = p
            break
    if not panoptic_img_dir.exists():
        for p in ann_dir.rglob("panoptic"):
            if p.is_dir():
                panoptic_img_dir = p / "val2017" if (p / "val2017").exists() else p
                break

    print(f"[COCO Convert] Panoptic JSON: {panoptic_json}")
    print(f"[COCO Convert] Panoptic images: {panoptic_img_dir}")
    print(f"[COCO Convert] Val images: {val_dir}")

    if not panoptic_json.exists():
        print("[ERROR] Panoptic JSON not found! Trying alternate paths...")
        # List what's available
        for f in ann_dir.rglob("*"):
            print(f"  {f}")
        return

    # Load panoptic annotations
    with open(panoptic_json) as f:
        panoptic_data = json.load(f)

    annotations = panoptic_data["annotations"]
    categories = panoptic_data.get("categories", [])

    # Build color map: category_id → (R, G, B)
    # COCO official colors for stuff categories
    rng = np.random.RandomState(42)
    cat_color = {}
    for cat in categories:
        if "color" in cat:
            cat_color[cat["id"]] = tuple(cat["color"])
        else:
            cat_color[cat["id"]] = tuple(rng.randint(0, 255, 3).tolist())

    # Build annotation index: image_id → annotation
    ann_by_img = {}
    for ann in annotations:
        ann_by_img[ann["image_id"]] = ann

    # Limit images
    images = panoptic_data.get("images", [])
    if max_images > 0:
        images = images[:max_images]

    print(f"\n[COCO Convert] Processing {len(images)} images...")
    print(f"  Categories: {len(categories)}")
    print(f"  Output: {output_dir}")

    input_dir = output_dir / "input"
    seg_dir = output_dir / "seg"
    input_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    skipped = 0

    for img_info in tqdm(images, desc="Converting"):
        img_id = img_info["id"]
        file_name = img_info["file_name"]

        # Source paths
        src_img = val_dir / file_name
        if not src_img.exists():
            # Try without directory prefix
            src_img = val_dir / Path(file_name).name

        ann = ann_by_img.get(img_id)
        if ann is None:
            skipped += 1
            continue

        # Panoptic mask
        pan_file = ann.get("file_name", "")
        src_pan = panoptic_img_dir / pan_file
        if not src_pan.exists():
            src_pan = panoptic_img_dir / Path(pan_file).name

        if not src_img.exists() or not src_pan.exists():
            skipped += 1
            continue

        # Load panoptic mask
        pan = np.array(Image.open(src_pan), dtype=np.int32)

        # COCO panoptic stores: pixel = segment_id (encoded in RGB)
        # Standard format: R = seg_id % 256, G = (seg_id // 256) % 256, B = (seg_id // 256 // 256) % 256
        if len(pan.shape) == 3 and pan.shape[2] == 3:
            # RGB encoded → decode to segment_id
            seg_ids = pan[:, :, 0] + pan[:, :, 1] * 256 + pan[:, :, 2] * 256 * 256
        else:
            seg_ids = pan

        # Convert segment_id → category_id → color
        segments_info = ann.get("segments_info", [])
        seg_to_cat = {s["id"]: s["category_id"] for s in segments_info}

        seg_rgb = np.zeros((seg_ids.shape[0], seg_ids.shape[1], 3), dtype=np.uint8)
        unique_seg_ids = np.unique(seg_ids)
        for seg_id in unique_seg_ids:
            if seg_id == 0:
                continue
            cat_id = seg_to_cat.get(int(seg_id), 0)
            color = cat_color.get(cat_id, (128, 128, 128))
            seg_rgb[seg_ids == seg_id] = color

        # Save
        stem = Path(file_name).stem
        dst_img = input_dir / f"{stem}.jpg"
        dst_seg = seg_dir / f"{stem}_seg.png"

        # Copy/link input image
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        Image.fromarray(seg_rgb).save(str(dst_seg))

        # Resize to standard size for dataset
        img = Image.open(dst_img)
        seg = Image.open(dst_seg)
        if img.size != (768, 768):
            img = img.resize((768, 768), Image.LANCZOS)
            seg = seg.resize((768, 768), Image.NEAREST)  # Nearest for masks
            img.save(str(dst_img))
            seg.save(str(dst_seg))

        manifest.append({
            "input": f"input/{stem}.jpg",
            "output": f"seg/{stem}_seg.png",
            "instruction": VISION_TASKS["semantic_segmentation"].instruction,
            "task": "semantic_segmentation",
        })

    # Write manifest
    manifest_path = output_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n[COCO Convert] Done!")
    print(f"  Images converted: {len(manifest)}")
    print(f"  Skipped: {skipped}")
    print(f"  Manifest: {manifest_path}")
    print(f"\n  Categories found in data ({len(cat_color)}):")
    for cat in sorted(categories, key=lambda c: c.get("name", ""))[:15]:
        print(f"    id={cat['id']:3d}  color={cat_color[cat['id']]}  {cat.get('name', 'unknown')}")


def main():
    parser = argparse.ArgumentParser(description="COCO 分割数据集下载与转换")
    parser.add_argument("--download", action="store_true", default=True,
                        help="下载 COCO 数据")
    parser.add_argument("--download_only", action="store_true",
                        help="仅下载，不转换")
    parser.add_argument("--convert_only", action="store_true",
                        help="仅转换（已下载）")
    parser.add_argument("--max_images", type=int, default=500,
                        help="最大图片数")
    parser.add_argument("--output_dir", type=str,
                        default=str(PROJECT_ROOT / "data" / "train"),
                        help="输出目录")
    parser.add_argument("--no_extract", action="store_true",
                        help="跳过解压")
    args = parser.parse_args()

    if not args.convert_only:
        download_coco()
        if not args.no_extract:
            extract_zips()

    if not args.download_only:
        convert_coco_to_vision_banana(
            max_images=args.max_images,
            output_dir=Path(args.output_dir),
        )


if __name__ == "__main__":
    main()
