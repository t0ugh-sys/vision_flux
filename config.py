"""
Vision Banana - 核心配置
把视觉任务转成图像生成任务 + 轻量 Instruction Tuning
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.resolve()

# ============================================================
# 模型路径
# ============================================================
FLUX_MODEL_DIR = PROJECT_ROOT / "flux_models"
FP8_CHECKPOINT = FLUX_MODEL_DIR / "flux1-dev-fp8.safetensors"
HF_MODEL_ID = "black-forest-labs/FLUX.1-dev"

# ============================================================
# 输出目录
# ============================================================
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LORA_DIR = PROJECT_ROOT / "lora_weights"

# ============================================================
# 视觉任务定义
# ============================================================
@dataclass
class VisionTask:
    """一个视觉任务的完整定义"""
    name: str
    instruction: str                          # 自然语言指令
    prompt_template: str                      # 生成 prompt 模板
    output_colors: dict                       # 输出颜色映射
    example_input: Optional[str] = None       # 示例输入图路径
    example_output: Optional[str] = None      # 示例输出图路径


# Vision Banana 核心：把视觉任务转成图像生成任务
VISION_TASKS = {
    "semantic_segmentation": VisionTask(
        name="语义分割",
        instruction="Segment the image into semantic categories.",
        prompt_template="""Generate a clean semantic segmentation map of the input image.
Use these exact colors for each category:
{color_spec}
Only output the colored segmentation map, no extra objects or text. The output should exactly match the input image structure and layout.""",
        output_colors={
            "person / human":       (255, 0, 0),     # Red
            "car / vehicle":        (0, 0, 255),     # Blue
            "road / street":        (128, 128, 128), # Gray
            "building":             (128, 0, 128),   # Purple
            "vegetation / tree":    (0, 128, 0),     # Green
            "sky":                  (135, 206, 235), # Light blue
            "background / other":   (0, 0, 0),       # Black
        },
    ),
    "depth_estimation": VisionTask(
        name="深度估计",
        instruction="Generate a depth map of the input image.",
        prompt_template="""Generate a grayscale depth map of the input image.
- Near objects (close to viewer): BRIGHT white / light gray
- Far objects (distant): DARK gray / black
- The depth map should be smooth, continuous, and exactly match the input image's structure.
Only output the depth map, no extra objects or text.""",
        output_colors={
            "near":  (255, 255, 255),
            "far":   (0, 0, 0),
        },
    ),
    "edge_detection": VisionTask(
        name="边缘检测",
        instruction="Detect edges in the input image.",
        prompt_template="""Generate an edge detection map of the input image.
- Draw thin white lines on black background wherever there is a strong edge or boundary in the input image.
- Capture object boundaries, texture changes, and structural edges.
- The output should exactly match the input image's structure and layout.
Only output the edge map, no extra objects or text.""",
        output_colors={
            "edge":   (255, 255, 255),
            "smooth": (0, 0, 0),
        },
    ),
    "object_detection": VisionTask(
        name="目标检测",
        instruction="Detect objects in the image with bounding boxes.",
        prompt_template="""Generate an object detection visualization of the input image.
- Draw colored bounding boxes around each detected object.
- Use red boxes for people, blue for cars, yellow for animals.
- The boxes should tightly enclose each object.
- Keep the original image visible inside the boxes.
Only output the detection result, no extra text.""",
        output_colors={
            "person":   (255, 0, 0),
            "vehicle":  (0, 0, 255),
            "animal":   (255, 255, 0),
        },
    ),
}

# ============================================================
# 训练配置
# ============================================================
@dataclass
class TrainConfig:
    """LoRA 微调配置"""
    # 模型
    model_id: str = HF_MODEL_ID
    fp8_checkpoint: Optional[Path] = FP8_CHECKPOINT

    # LoRA 参数
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "to_q", "to_k", "to_v", "to_out.0",
        "proj", "proj_out",
        "ff.net.0.proj", "ff.net.2",
    ])

    # 训练超参
    learning_rate: float = 1e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    max_train_steps: int = -1           # -1 = 自动计算

    # 图片参数
    image_size: int = 768               # Flux 推荐 768+
    image_size_vae: int = 768           # VAE latent 尺寸 = image_size // 8

    # 优化器
    adam_weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999

    # 混合精度
    mixed_precision: str = "bf16"

    # 日志
    logging_steps: int = 10
    save_steps: int = 500
    checkpointing_steps: int = 500

    # 数据
    dataset_path: Optional[str] = None   # 自定义数据集路径
    num_workers: int = 4

    # 输出
    output_dir: Path = LORA_DIR


@dataclass
class InferenceConfig:
    """推理配置"""
    # 模型
    model_id: str = HF_MODEL_ID
    fp8_checkpoint: Optional[Path] = FP8_CHECKPOINT
    lora_weights: Optional[Path] = None  # 微调后的 LoRA 权重

    # 生成参数
    image_size: int = 768
    num_inference_steps: int = 28
    guidance_scale: float = 3.5
    strength: float = 0.75              # img2img 强度 (0.6-0.9)

    # 精度
    torch_dtype: str = "bfloat16"

    # 输出
    output_dir: Path = OUTPUT_DIR
