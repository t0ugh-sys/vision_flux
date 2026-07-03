#!/usr/bin/env python3
"""
下载 Vision Banana 所需的 Flux 模型组件（从 HF 镜像）

需要下载:
1. VAE (~170MB)
2. CLIP Text Encoder (~1.6GB)
3. T5 Text Encoder (~9GB)
4. Scheduler config (~1KB)
5. Tokenizer files (~1MB)

fp8 Transformer checkpoint 需要单独下载 (~12.3GB)

Usage:
    # 下载全部文本编码器组件
    python scripts/download_models.py

    # 仅下载 VAE + Scheduler (最小依赖)
    python scripts/download_models.py --minimal
"""
import os
import sys
import argparse
from pathlib import Path

# 设置 HF 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import HF_MODEL_ID, FLUX_MODEL_DIR


def download_model(repo_id, subfolder=None, description=""):
    """下载单个模型组件"""
    from huggingface_hub import snapshot_download

    local_dir = FLUX_MODEL_DIR / repo_id.replace("/", "--")
    if subfolder:
        local_dir = local_dir / subfolder

    print(f"\n{'='*50}")
    print(f"下载: {repo_id}/{subfolder or ''}")
    if description:
        print(f"说明: {description}")
    print(f"保存到: {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{subfolder}/**"] if subfolder else None,
            local_dir=local_dir.parent if subfolder else local_dir,
            resume_download=True,
            max_workers=4,
        )
        print(f"  ✓ 完成")
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="下载 Vision Banana 依赖模型")
    parser.add_argument("--minimal", action="store_true",
                        help="仅下载最小依赖 (VAE + Scheduler)")
    parser.add_argument("--skip-t5", action="store_true",
                        help="跳过 T5 (节省 9GB)")
    parser.add_argument("--repo", type=str, default=HF_MODEL_ID,
                        help=f"HF 模型 ID (默认: {HF_MODEL_ID})")
    args = parser.parse_args()

    print("=" * 60)
    print("[Vision Banana] 模型下载工具")
    print(f"  Mirror: {os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')}")
    print(f"  Model: {args.repo}")
    print(f"  存储目录: {FLUX_MODEL_DIR}")

    components = []

    if args.minimal:
        components = [
            ("vae", "VAE 图像编码/解码器 (~170MB)"),
            ("scheduler", "Scheduler 配置文件 (~1KB)"),
        ]
    else:
        components = [
            ("vae", "VAE 图像编码/解码器 (~170MB)"),
            ("tokenizer", "CLIP Tokenizer (~1MB)"),
            ("text_encoder", "CLIP Text Encoder (~1.6GB)"),
            ("tokenizer_2", "T5 Tokenizer (~1MB)"),
        ]
        if not args.skip_t5:
            components.append(("text_encoder_2", "T5-XXL Text Encoder (~9GB)"))

        components.append(("scheduler", "Scheduler 配置文件 (~1KB)"))

    success = True
    for subfolder, desc in components:
        ok = download_model(args.repo, subfolder=subfolder, description=desc)
        if not ok:
            success = False

    if success:
        print("\n" + "=" * 60)
        print("全部组件下载完成！")
        print(f"  模型文件在: {FLUX_MODEL_DIR}")
        print()
        print("下一步:")
        print("  1. 确认 fp8 Transformer checkpoint 下载完成:")
        print(f"     ls -lh {FLUX_MODEL_DIR}/flux1-dev-fp8.safetensors")
        print("     (预期大小: ~12.3 GB)")
        print()
        print("  2. 运行快速测试:")
        print("     conda activate flux")
        print("     python test_flux.py --use-test-image --task semantic_segmentation")
    else:
        print("\n部分组件下载失败，请重试。")


if __name__ == "__main__":
    main()
