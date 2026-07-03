"""
Flux FP8 模型加载器 - Vision Banana

显存策略 (24GB VRAM):
1. Transformer: 手动反量化 fp8→bf16 (diffusers from_single_file 不支持 FP8 反量化)
2. 逐组件 CPU→GPU offload：T5 编码 → CLIP → VAE → Transformer 去噪 → 释放
3. 峰值 ~24GB (transformer) + ~2GB (激活) ≈ 完全利用 24GB
"""
import os
import sys
import json
import struct
import torch
from pathlib import Path
from typing import Optional, Dict, Any

# cuDNN 修复（VLLM 等进程被杀后 cuDNN context 损坏）
torch.backends.cudnn.enabled = False

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from diffusers import FluxPipeline, FluxImg2ImgPipeline, FluxTransformer2DModel
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import HF_MODEL_ID, FP8_CHECKPOINT, LORA_DIR, FLUX_MODEL_DIR, TrainConfig, InferenceConfig

LOCAL_DIR = FLUX_MODEL_DIR
LOCAL_VAE_PATH = LOCAL_DIR / "vae"
LOCAL_CLIP_PATH = LOCAL_DIR / "text_encoder"
LOCAL_TOKENIZER_PATH = LOCAL_DIR / "tokenizer"
LOCAL_T5_PATH = LOCAL_DIR / "text_encoder_2"
LOCAL_TOKENIZER_2_PATH = LOCAL_DIR / "tokenizer_2"
LOCAL_SCHEDULER_PATH = LOCAL_DIR / "scheduler"
LOCAL_TRANSFORMER_CONFIG = LOCAL_DIR / "transformer_config.json"


def _load_transformer_fp8_dequantized(fp8_checkpoint: Path) -> FluxTransformer2DModel:
    """
    手动反量化 FP8 checkpoint → bf16，使用 diffusers 官方的 key 映射。

    流程:
    1. safetensors 加载全部张量（含 float8_e4m3fn）
    2. 对每个 FP8 张量反量化: dequant = float8_value.float() * weight_scale
    3. 移除 _scale 键
    4. 通过 convert_flux_transformer_checkpoint_to_diffusers 做 key 映射
    5. 创建空模型并 load_state_dict
    """
    import time
    import safetensors.torch
    from diffusers.loaders.single_file_utils import convert_flux_transformer_checkpoint_to_diffusers

    t0 = time.time()

    # ---- Step 1: 加载 safetensors ----
    print(f"  [fp8→bf16] 加载 safetensors...", flush=True)
    checkpoint = safetensors.torch.load_file(str(fp8_checkpoint))
    print(f"  [fp8→bf16] 已加载 {len(checkpoint)} 个键", flush=True)

    # ---- Step 2: 反量化 FP8 张量 ----
    # 收集 weight_scale
    scales = {}
    for k in list(checkpoint.keys()):
        if k.endswith('weight_scale') and checkpoint[k].numel() == 1:
            scales[k] = checkpoint[k].item()

    fp8_count = 0
    for k in list(checkpoint.keys()):
        if k == '__metadata__':
            continue
        t = checkpoint[k]
        if t.dtype == torch.float8_e4m3fn:
            # 查找 weight_scale
            sk = None
            for candidate in [k + '.weight_scale',
                              k.rsplit('.', 1)[0] + '.weight_scale',
                              '.'.join(k.split('.')[:-1]) + '.weight_scale']:
                if candidate in scales:
                    sk = candidate
                    break
            if sk:
                checkpoint[k] = (t.float() * scales[sk]).to(torch.bfloat16)
                fp8_count += 1
            else:
                checkpoint[k] = t.float().to(torch.bfloat16)

    # 移除 scale 和 input_scale 键（映射函数不需要它们）
    for k in list(checkpoint.keys()):
        if k.endswith('_scale') or k.endswith('input_scale'):
            del checkpoint[k]

    elapsed = time.time() - t0
    print(f"  [fp8→bf16] 反量化 {fp8_count} 个 FP8 张量 ({elapsed:.0f}s)", flush=True)

    # ---- Step 3: key 映射 (double_blocks → transformer_blocks 等) ----
    print(f"  [fp8→bf16] key 映射...", flush=True)
    converted = convert_flux_transformer_checkpoint_to_diffusers(checkpoint)
    print(f"  [fp8→bf16] 映射后 {len(converted)} 个键", flush=True)

    # ---- Step 4: 创建模型并加载 ----
    print(f"  [fp8→bf16] 创建模型并加载权重...", flush=True)
    model = FluxTransformer2DModel.from_config(
        str(LOCAL_TRANSFORMER_CONFIG),
        torch_dtype=torch.bfloat16,
    )
    missing, unexpected = model.load_state_dict(converted, strict=False)
    if missing:
        print(f"    ⚠  Missing keys: {len(missing)}", flush=True)
    if unexpected:
        print(f"    ⚠  Unexpected keys: {len(unexpected)}", flush=True)

    # 验证并统一 dtype (非 FP8 的嵌入层可能是 F32)
    model = model.to(torch.bfloat16)
    bad = sum(1 for p in model.parameters() if p.std() > 1.0)
    good = sum(1 for p in model.parameters() if p.std() <= 1.0)
    float32_params = sum(1 for p in model.parameters() if p.dtype == torch.float32)
    print(f"  [fp8→bf16] 参数检查: {good} good, {bad} suspicious, {float32_params} F32→bf16", flush=True)
    print(f"  [fp8→bf16] 完成 ({time.time()-t0:.0f}s)", flush=True)

    return model


def load_flux_pipeline(
    fp8_checkpoint: Optional[Path] = None,
    enable_cpu_offload: bool = True,
    lora_weights: Optional[Path] = None,
    vae_path: Optional[Path] = None,
    mode: str = "img2img",
):
    """
    加载 Flux Pipeline。支持 txt2img 和 img2img 两种模式。

    Args:
        mode: "txt2img" (文生图) 或 "img2img" (图生图)
    """
    fp8_checkpoint = fp8_checkpoint or FP8_CHECKPOINT

    print("=" * 60)
    print("[Vision Banana] 加载 Flux Pipeline")
    print(f"  策略: fp8→bf16 转换 + 逐组件 CPU offload")
    print(f"  峰值显存: ~24GB (Transformer bf16)")

    # ---- 1. Transformer: fp8 手动反量化 → bf16 → CPU 待命 ----
    if not fp8_checkpoint or not fp8_checkpoint.exists():
        raise FileNotFoundError(f"fp8 checkpoint 不存在: {fp8_checkpoint}")
    fsize = fp8_checkpoint.stat().st_size
    print(f"  ✓ Transformer: fp8→bf16 手动反量化 ({fsize/1e9:.1f} GB on disk)")
    transformer = _load_transformer_fp8_dequantized(fp8_checkpoint)
    # 保持在 CPU（offload 会在 forward 时自动搬到 GPU）
    transformer = transformer.to("cpu")

    # ---- 2-4. VAE + Text Encoders + Scheduler ----
    vae = _load_vae(LOCAL_VAE_PATH, vae_path)
    text_encoder, tokenizer, text_encoder_2, tokenizer_2 = _load_text_encoders()
    scheduler = _load_scheduler()

    # ---- 5. 组装 Pipeline ----
    pipe_cls = FluxPipeline if mode == "txt2img" else FluxImg2ImgPipeline
    print(f"  模式: {'txt2img (文生图)' if mode == 'txt2img' else 'img2img (图生图)'}")
    pipe = pipe_cls(
        transformer=transformer, vae=vae,
        text_encoder=text_encoder, tokenizer=tokenizer,
        text_encoder_2=text_encoder_2, tokenizer_2=tokenizer_2,
        scheduler=scheduler,
    )

    # ---- 6. LoRA ----
    if lora_weights and lora_weights.exists():
        print(f"  ✓ LoRA: {lora_weights}")
        pipe.load_lora_weights(str(lora_weights))

    # ---- 7. CPU offload ----
    if enable_cpu_offload:
        # 确保所有组件先在 CPU 上
        torch.cuda.empty_cache()
        import gc; gc.collect()
        for component_name in ['vae', 'text_encoder', 'text_encoder_2', 'transformer']:
            comp = getattr(pipe, component_name, None)
            if comp is not None:
                comp.to("cpu")
        torch.cuda.empty_cache()
        # sequential: 逐子模块 offload，峰值显存更低 (~1-2GB per submodule)
        # 适合 24GB VRAM 跑 24GB 模型
        pipe.enable_sequential_cpu_offload()
        print("  ✓ Sequential CPU offload 已启用 (逐子模块)")
    else:
        for component_name in ['vae', 'text_encoder', 'text_encoder_2', 'transformer']:
            comp = getattr(pipe, component_name, None)
            if comp is not None:
                comp.to("cpu")
        torch.cuda.empty_cache()
        import gc; gc.collect()
        print("  ✓ 组件保持在 CPU (手动管理)")

    print("=" * 60)
    return pipe


def load_flux_for_training(config: Optional[TrainConfig] = None, vae_path: Optional[Path] = None):
    """训练模式：全部组件加载到 CPU，由训练循环手动管理 GPU 移动"""
    if config is None:
        config = TrainConfig()

    print("=" * 60)
    print("[Vision Banana] 加载训练组件 (CPU)")

    transformer = _load_transformer_fp8_dequantized(
        config.fp8_checkpoint or FP8_CHECKPOINT
    )

    vae = AutoencoderKL.from_pretrained(str(vae_path or LOCAL_VAE_PATH), torch_dtype=torch.bfloat16).to("cpu")
    vae.requires_grad_(False)
    text_encoder = CLIPTextModel.from_pretrained(str(LOCAL_CLIP_PATH), torch_dtype=torch.bfloat16).to("cpu")
    text_encoder.requires_grad_(False)
    text_encoder_2 = T5EncoderModel.from_pretrained(str(LOCAL_T5_PATH), torch_dtype=torch.bfloat16).to("cpu")
    text_encoder_2.requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(str(LOCAL_TOKENIZER_PATH))
    tokenizer_2 = T5TokenizerFast.from_pretrained(str(LOCAL_TOKENIZER_2_PATH))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(LOCAL_SCHEDULER_PATH))
    torch.cuda.empty_cache()

    return {
        "transformer": transformer, "vae": vae,
        "text_encoder": text_encoder, "text_encoder_2": text_encoder_2,
        "tokenizer": tokenizer, "tokenizer_2": tokenizer_2,
        "scheduler": scheduler,
    }


def _load_vae(*paths):
    for p in paths:
        if p and p.exists():
            print(f"  ✓ VAE: {p}")
            return AutoencoderKL.from_pretrained(str(p), torch_dtype=torch.bfloat16)
    raise FileNotFoundError(f"VAE not found at {paths}")


def _load_text_encoders():
    print(f"  ✓ CLIP: {LOCAL_CLIP_PATH}")
    te = CLIPTextModel.from_pretrained(str(LOCAL_CLIP_PATH), torch_dtype=torch.bfloat16)
    tok = CLIPTokenizer.from_pretrained(str(LOCAL_TOKENIZER_PATH))
    print(f"  ✓ T5: {LOCAL_T5_PATH}")
    te2 = T5EncoderModel.from_pretrained(str(LOCAL_T5_PATH), torch_dtype=torch.bfloat16)
    tok2 = T5TokenizerFast.from_pretrained(str(LOCAL_TOKENIZER_2_PATH))
    return te, tok, te2, tok2


def _load_scheduler():
    print(f"  ✓ Scheduler: {LOCAL_SCHEDULER_PATH}")
    return FlowMatchEulerDiscreteScheduler.from_pretrained(str(LOCAL_SCHEDULER_PATH))


def check_components() -> Dict[str, bool]:
    return {
        "Transformer (fp8)": FP8_CHECKPOINT.exists(),
        "VAE": LOCAL_VAE_PATH.exists(),
        "CLIP Text Encoder": LOCAL_CLIP_PATH.exists(),
        "Tokenizer (CLIP)": LOCAL_TOKENIZER_PATH.exists(),
        "T5 Text Encoder": LOCAL_T5_PATH.exists(),
        "Tokenizer (T5)": LOCAL_TOKENIZER_2_PATH.exists(),
        "Scheduler": LOCAL_SCHEDULER_PATH.exists(),
    }


if __name__ == "__main__":
    print("[Vision Banana] 组件检查:")
    for name, ready in check_components().items():
        status = "✓" if ready else "✗ MISSING"
        extra = ""
        if name == "Transformer (fp8)" and ready:
            extra = f" ({FP8_CHECKPOINT.stat().st_size/1e9:.1f} GB)"
        print(f"  [{status}] {name}{extra}")

    if all(check_components().values()):
        print("\n所有组件就绪！")
    else:
        print("\n缺少组件，请先下载。")
