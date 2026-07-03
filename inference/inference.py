"""
Vision Banana - 推理 Pipeline

核心思路：把视觉任务转成图像生成任务
显存策略：CPU 预编码文本 → 加载 transformer 到 GPU
         （24GB 显存足够放 bf16 transformer ~24GB + 少量激活 ~2GB）

Usage:
    python inference/inference.py --input input.jpg --task segmentation
    python inference/inference.py --input input.jpg --instruction "Detect cars in red"
    python inference/inference.py --input ./images/ --task depth --lora ./lora_weights/final
"""
import os
import sys
import argparse
from pathlib import Path
from typing import Optional, List

import torch
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    VISION_TASKS, InferenceConfig,
    FP8_CHECKPOINT, OUTPUT_DIR, LORA_DIR,
)
from models.flux_loader import load_flux_pipeline


# ============================================================
# 核心推理函数
# ============================================================
def run_inference(
    input_image: Image.Image,
    instruction: str,
    pipe,
    config: InferenceConfig = None,
) -> Image.Image:
    """
    Vision Banana 核心推理：
    1. 预编码 prompt（CPU）
    2. 加载 transformer（GPU）
    3. 去噪循环
    4. VAE 解码

    Args:
        input_image: PIL RGB 输入图
        instruction: 自然语言视觉指令
        pipe: FluxImg2ImgPipeline 实例
        config: 推理配置

    Returns:
        PIL Image 输出结果
    """
    if config is None:
        config = InferenceConfig()

    input_image = input_image.resize(
        (config.image_size, config.image_size), Image.LANCZOS
    )

    print(f"[Vision Banana] 推理中...")
    print(f"  Instruction: {instruction[:80]}...")
    print(f"  Steps: {config.num_inference_steps}, "
          f"Guidance: {config.guidance_scale}, "
          f"Strength: {config.strength}")

    # 清空 GPU 缓存
    torch.cuda.empty_cache()

    # 调用推理
    result = pipe(
        prompt=instruction,
        image=input_image,
        strength=config.strength,
        guidance_scale=config.guidance_scale,
        num_inference_steps=config.num_inference_steps,
        height=config.image_size,
        width=config.image_size,
    ).images[0]

    return result


def run_task_inference(
    input_image: Image.Image,
    task_name: str,
    pipe,
    config: InferenceConfig = None,
) -> Image.Image:
    """使用预定义任务进行推理"""
    if task_name not in VISION_TASKS:
        raise ValueError(f"未知任务: {task_name}. 可用: {list(VISION_TASKS.keys())}")

    task = VISION_TASKS[task_name]
    print(f"[Vision Banana] 任务: {task.name} ({task_name})")

    return run_inference(input_image, task.instruction, pipe, config)


# ============================================================
# 批量推理
# ============================================================
def run_batch_inference(
    input_dir: str,
    output_dir: str,
    task_name: Optional[str] = None,
    instruction: Optional[str] = None,
    pipe=None,
    config: InferenceConfig = None,
):
    """对目录下所有图片进行批量推理"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    img_files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in img_exts
    ])

    if not img_files:
        print(f"[Vision Banana] 未找到图片文件: {input_dir}")
        return

    print(f"[Vision Banana] 批量推理: {len(img_files)} 张图片")

    for i, img_path in enumerate(img_files):
        print(f"\n  [{i+1}/{len(img_files)}] {img_path.name}")
        input_img = Image.open(img_path).convert("RGB")

        if task_name:
            result = run_task_inference(input_img, task_name, pipe, config)
        elif instruction:
            result = run_inference(input_img, instruction, pipe, config)

        out_path = output_dir / f"{img_path.stem}_result.png"
        result.save(str(out_path))
        print(f"    → {out_path}")

    print(f"\n[Vision Banana] 完成！结果保存在: {output_dir}")


# ============================================================
# Prompt 构建
# ============================================================
def _build_full_prompt(instruction: str, task_name: Optional[str] = None) -> str:
    if task_name and task_name in VISION_TASKS:
        task = VISION_TASKS[task_name]
        color_lines = []
        for label, color in task.output_colors.items():
            color_lines.append(f"- {label}: RGB{color}")
        color_spec = "\n".join(color_lines)
        return task.prompt_template.format(color_spec=color_spec)

    return f"""You are a vision model that outputs visual results directly as images.
Instruction: {instruction}

Rules:
- The output must be an image that directly shows the answer.
- Do NOT output text, only visual elements (colors, lines, masks, etc.).
- The output layout must precisely match the input image structure."""


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Vision Banana 推理")
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="输入图片路径或目录")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出路径")
    parser.add_argument("--task", "-t", type=str, default=None,
                        help=f"任务: {list(VISION_TASKS.keys())}")
    parser.add_argument("--instruction", type=str, default=None,
                        help="自定义指令")
    parser.add_argument("--lora", type=str, default=None, help="LoRA 路径")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--strength", type=float, default=0.75)
    parser.add_argument("--image_size", type=int, default=768)
    parser.add_argument("--no-cpu-offload", action="store_true")

    args = parser.parse_args()

    if not args.task and not args.instruction:
        parser.error("必须指定 --task 或 --instruction")
    if args.task and args.task not in VISION_TASKS:
        print(f"可用: {list(VISION_TASKS.keys())}")
        parser.error(f"未知任务: {args.task}")

    config = InferenceConfig(
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        strength=args.strength,
        image_size=args.image_size,
    )
    lora_path = Path(args.lora) if args.lora else None

    # 加载模型
    print("[Vision Banana] 加载模型...")
    pipe = load_flux_pipeline(
        lora_weights=lora_path,
        enable_cpu_offload=not args.no_cpu_offload,
    )

    # 推理
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else OUTPUT_DIR

    if input_path.is_dir():
        run_batch_inference(
            input_dir=str(input_path),
            output_dir=str(output_path),
            task_name=args.task,
            instruction=args.instruction,
            pipe=pipe,
            config=config,
        )
    else:
        input_img = Image.open(input_path).convert("RGB")
        if args.task:
            result = run_task_inference(input_img, args.task, pipe, config)
        else:
            result = run_inference(input_img, args.instruction, pipe, config)

        output_path.mkdir(parents=True, exist_ok=True)
        out_file = output_path / f"{input_path.stem}_result.png"
        result.save(str(out_file))
        print(f"[Vision Banana] 结果已保存: {out_file}")


if __name__ == "__main__":
    main()
