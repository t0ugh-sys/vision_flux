"""
Vision Banana Dataset Pipeline

数据格式核心： {输入图, 视觉指令, 输出图}
- 输入图: 原始 RGB 图片
- 视觉指令: 自然语言描述要执行的任务
- 输出图: 标注/分割/深度等 GT 图（以图片形式表达答案）

支持：
1. COCO 语义分割 -> 转成 Vision Banana 格式
2. 自定义 {input, instruction, output} 三元组
3. 在线数据增强 pipeline
"""
import os
import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Callable

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from config import VISION_TASKS, VisionTask


# ============================================================
# 核心 Dataset
# ============================================================
class VisionInstructionDataset(Dataset):
    """
    Vision Banana 核心数据集：
    每一条数据 = (input_image, instruction_text, output_image)

    训练时：concat 输入图 + 输出图（或生成目标图），配合 instruction 做 img2img
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        image_size: int = 768,
        task_names: Optional[List[str]] = None,
        max_samples: int = -1,
        augment: bool = True,
    ):
        """
        Args:
            data_root: 数据根目录
            split: train / val / test
            image_size: 统一 resize 尺寸
            task_names: 使用的视觉任务（如 ["semantic_segmentation", "depth_estimation"]）
            max_samples: 最大样本数 (-1 = 全部)
            augment: 是否数据增强
        """
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.augment = augment and split == "train"

        # 确定使用哪些任务
        if task_names is None:
            task_names = list(VISION_TASKS.keys())
        self.tasks = {name: VISION_TASKS[name] for name in task_names if name in VISION_TASKS}

        # 加载数据清单
        self.samples = self._load_manifest()

        if max_samples > 0:
            self.samples = self.samples[:max_samples]

        print(f"[Vision Banana Dataset] {split}: {len(self.samples)} samples, "
              f"tasks={list(self.tasks.keys())}")

    def _load_manifest(self) -> List[Dict]:
        """
        加载数据清单。预期目录结构:

        data_root/
        ├── train/
        │   ├── manifest.jsonl        # 每条: {input, output, instruction, task}
        │   ├── images/               # 或直接放图片
        │   └── labels/
        └── val/
            └── ...

        或简单格式:
        data_root/
        ├── train/
        │   ├── input/               # *_input.jpg
        │   ├── output/              # *_output.jpg
        │   └── metadata.json        # {"task": "segmentation", "instructions": [...]}
        """
        split_dir = self.data_root / self.split

        # 方式 1: manifest.jsonl
        manifest_file = split_dir / "manifest.jsonl"
        if manifest_file.exists():
            samples = []
            with open(manifest_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        item = json.loads(line)
                        item["input_path"] = str(split_dir / item["input"])
                        item["output_path"] = str(split_dir / item["output"])
                        samples.append(item)
            return samples

        # 方式 2: input/ + output/ 目录对
        input_dir = split_dir / "input"
        output_dir = split_dir / "output"
        if input_dir.exists() and output_dir.exists():
            in_files = sorted(input_dir.glob("*"))
            samples = []
            for f_in in in_files:
                if f_in.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    stem = f_in.stem
                    # Find matching output file
                    f_out = None
                    for ext in [".png", ".jpg", ".jpeg"]:
                        candidate = output_dir / f"{stem}{ext}"
                        if candidate.exists():
                            f_out = candidate
                            break
                    if f_out:
                        # Default instruction
                        samples.append({
                            "input_path": str(f_in),
                            "output_path": str(f_out),
                            "instruction": "Generate the visual task output for this image.",
                            "task": "default",
                        })
            return samples

        raise FileNotFoundError(
            f"Dataset not found at {split_dir}. "
            f"Expected manifest.jsonl or input/ + output/ directories."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # 加载图片
        input_img = Image.open(sample["input_path"]).convert("RGB")
        output_img = Image.open(sample["output_path"]).convert("RGB")

        # Resize 到统一尺寸
        input_img = input_img.resize((self.image_size, self.image_size), Image.LANCZOS)
        output_img = output_img.resize((self.image_size, self.image_size), Image.LANCZOS)

        # 数据增强（仅训练）
        if self.augment:
            input_img, output_img = self._apply_augment(input_img, output_img)

        # 构建 instruction prompt
        task_name = sample.get("task", "default")
        custom_instruction = sample.get("instruction", "")
        if custom_instruction:
            instruction = custom_instruction
        elif task_name in self.tasks:
            instruction = self._build_prompt(task_name)
        else:
            instruction = "Generate the visual task output for this image."

        # To tensor [-1, 1]
        input_tensor = self._pil_to_tensor(input_img)
        output_tensor = self._pil_to_tensor(output_img)

        return {
            "input_image": input_tensor,
            "output_image": output_tensor,
            "instruction": instruction,
            "task": task_name,
        }

    def _build_prompt(self, task_name: str) -> str:
        """根据任务构建完整的 prompt"""
        task = self.tasks.get(task_name)
        if task is None:
            return "Generate the visual task output for this image."

        # 生成颜色说明
        color_lines = []
        for label, color in task.output_colors.items():
            color_lines.append(f"- {label}: RGB{color}")
        color_spec = "\n".join(color_lines)

        return task.prompt_template.format(color_spec=color_spec)

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        """PIL Image -> Tensor [-1, 1]"""
        arr = np.array(img, dtype=np.float32) / 127.5 - 1.0  # [0,255] -> [-1,1]
        return torch.from_numpy(arr).permute(2, 0, 1)  # HWC -> CHW

    def _apply_augment(self, input_img: Image.Image, output_img: Image.Image):
        """同步数据增强（input 和 output 做相同变换）"""
        # 随机水平翻转
        if random.random() < 0.5:
            input_img = input_img.transpose(Image.FLIP_LEFT_RIGHT)
            output_img = output_img.transpose(Image.FLIP_LEFT_RIGHT)

        # 随机颜色抖动（仅 input）
        if random.random() < 0.3:
            from torchvision import transforms as T
            input_img = T.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05
            )(input_img)

        return input_img, output_img


# ============================================================
# 简易标注数据生成器
# ============================================================
def create_sample_jsonl(
    image_dir: str,
    output_dir: str,
    save_path: str,
    task: str = "semantic_segmentation",
):
    """
    从成对的 input/output 图片目录生成 manifest.jsonl。

    Usage:
        create_sample_jsonl("./train/input", "./train/output", "./train/manifest.jsonl")
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)

    samples = []
    for img_path in sorted(image_dir.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        # Find matching output
        out_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = output_dir / f"{img_path.stem}{ext}"
            if candidate.exists():
                out_path = candidate
                break

        if out_path:
            samples.append({
                "input": img_path.name,
                "output": out_path.name,
                "instruction": VISION_TASKS.get(task, VISION_TASKS["semantic_segmentation"]).instruction,
                "task": task,
            })

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"[Vision Banana] 生成 {len(samples)} 条数据 -> {save_path}")
    return save_path


# ============================================================
# DataLoader 工厂
# ============================================================
def create_dataloader(
    data_root: str,
    split: str = "train",
    batch_size: int = 1,
    image_size: int = 768,
    task_names: Optional[List[str]] = None,
    num_workers: int = 4,
    max_samples: int = -1,
    augment: bool = True,
) -> DataLoader:
    """快速创建 DataLoader"""
    dataset = VisionInstructionDataset(
        data_root=data_root,
        split=split,
        image_size=image_size,
        task_names=task_names,
        max_samples=max_samples,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    print("=== Vision Banana Dataset 测试 ===")
    print("可用任务:")
    for name, task in VISION_TASKS.items():
        print(f"  [{name}] {task.instruction}")

    # 生成示例 prompt
    print("\n=== 示例 Prompt (Semantic Segmentation) ===")
    task = VISION_TASKS["semantic_segmentation"]
    color_lines = []
    for label, color in task.output_colors.items():
        color_lines.append(f"- {label}: RGB{color}")
    color_spec = "\n".join(color_lines)
    prompt = task.prompt_template.format(color_spec=color_spec)
    print(prompt)
