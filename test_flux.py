#!/usr/bin/env python3
"""
Vision Banana - 快速测试脚本
测试模型加载 + 推理是否正常工作
"""
import os
import sys
import argparse
from pathlib import Path

# 设置 HF 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import FP8_CHECKPOINT, VISION_TASKS
from models.flux_loader import load_flux_pipeline
from inference.inference import run_task_inference


def create_test_image(size=768):
    """创建一个简单的测试图片（彩色方块模拟城市场景）"""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Sky (light blue top)
    img[:size//2, :] = [135, 180, 235]
    # Road (gray middle)
    img[size//2:2*size//3, :] = [128, 128, 128]
    # Grass (green bottom)
    img[2*size//3:, :] = [50, 150, 50]
    # A "car" (blue rectangle on road)
    img[size//2+10:size//2+60, size//3:2*size//3] = [0, 0, 220]
    # A "person" (red block)
    img[size//3:size//2, size//4:size//4+40] = [220, 50, 50]
    # Buildings (purple blocks)
    img[20:size//3, 50:150] = [150, 120, 180]
    img[20:size//3, 300:450] = [150, 120, 180]
    img[20:size//3, 550:700] = [150, 120, 180]
    return Image.fromarray(img)


def main():
    parser = argparse.ArgumentParser(description="Vision Banana 快速测试")
    parser.add_argument("--task", type=str, default="semantic_segmentation",
                        choices=list(VISION_TASKS.keys()),
                        help="测试任务")
    parser.add_argument("--use-test-image", action="store_true",
                        help="使用程序生成的测试图片")
    parser.add_argument("--input", type=str, default=None,
                        help="输入图片路径")
    parser.add_argument("--steps", type=int, default=20,
                        help="推理步数 (测试用，减少步数加速)")
    parser.add_argument("--no-cpu-offload", action="store_true",
                        help="禁用 CPU offload")
    parser.add_argument("--check-fp8", action="store_true",
                        help="仅检查 fp8 文件状态")
    args = parser.parse_args()

    # ---- 检查 fp8 ----
    if args.check_fp8:
        ckpt = FP8_CHECKPOINT
        print(f"fp8 checkpoint: {ckpt}")
        if ckpt.exists():
            sz = ckpt.stat().st_size
            expected = 12.33e9
            pct = sz / expected * 100
            print(f"  大小: {sz/1e9:.1f} GB / {expected/1e9:.1f} GB ({pct:.0f}%)")
            if pct >= 99.9:
                print("  ✓ 下载完成")
            else:
                print(f"  下载中，还需 ~{(expected-sz)/1e9:.1f} GB")
        else:
            print(f"  ✗ 文件不存在")
        return

    # ---- 输入图 ----
    if args.input:
        input_img = Image.open(args.input).convert("RGB")
        print(f"输入图: {args.input} ({input_img.size})")
    elif args.use_test_image:
        input_img = create_test_image()
        print(f"使用生成测试图: ({input_img.size})")
    else:
        print("请指定 --input 或 --use-test-image")
        return

    # ---- 加载模型 ----
    print("\n" + "=" * 50)
    print("加载 Flux 模型...")
    pipe = load_flux_pipeline(
        fp8_checkpoint=FP8_CHECKPOINT,
        enable_cpu_offload=not args.no_cpu_offload,
    )

    # ---- 推理 ----
    print(f"\n任务: {args.task}")
    print(f"推理步数: {args.steps} (测试模式)")

    result = run_task_inference(
        input_image=input_img,
        task_name=args.task,
        pipe=pipe,
        config=None,  # 使用默认 config
    )

    # ---- 保存 ----
    out_path = Path("outputs") / f"test_{args.task}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(out_path))
    print(f"\n[Vision Banana] 测试完成！结果: {out_path}")


if __name__ == "__main__":
    main()
