"""Generate a cat image with manual GPU memory management"""
import os, sys
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
sys.path.insert(0, '/HDD1/workspace/vision_banana')
import torch
import gc
torch.backends.cudnn.enabled = False
from models.flux_loader import load_flux_pipeline

print("[1/3] Loading pipeline (all CPU)...", flush=True)
pipe = load_flux_pipeline(mode='txt2img', enable_cpu_offload=True)
# enable_model_cpu_offload auto-manages GPU/CPU movement

prompt = 'a photorealistic orange tabby cat sitting on a windowsill, natural sunlight streaming through window, sharp focus, ultra detailed fur texture, 8k, professional photography, shallow depth of field, warm lighting'
height, width = 768, 768

print(f"[2/3] Generating at {height}x{width}...", flush=True)
with torch.no_grad():
    result = pipe(
        prompt=prompt,
        guidance_scale=3.5,
        num_inference_steps=20,
        height=height, width=width,
        output_type="pil",
    ).images[0]

result.save('/HDD1/workspace/vision_banana/outputs/final_cat.png')
print(f"[3/3] DONE: saved final_cat.png ({result.size})", flush=True)
