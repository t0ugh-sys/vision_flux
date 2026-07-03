"""Debug: manually load fp8 checkpoint with proper dequantization"""
import os, sys, torch, struct, json, time
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
sys.path.insert(0, '.')
torch.backends.cudnn.enabled = False
from diffusers import FluxTransformer2DModel

t0 = time.time()
print(f"[{t0:.1f}] Creating empty model...", flush=True)
model = FluxTransformer2DModel.from_config(
    'flux_models/transformer_config.json',
    torch_dtype=torch.bfloat16,
)
print(f"[{time.time():.1f}] Created, {sum(p.numel() for p in model.parameters())/1e9:.1f}B", flush=True)

# Read and dequantize safetensors
path = 'flux_models/flux1-dev-fp8.safetensors'
print(f"[{time.time():.1f}] Reading safetensors...", flush=True)
with open(path, 'rb') as f:
    hl = struct.unpack('<Q', f.read(8))[0]
    h = json.loads(f.read(hl))
    ds = 8 + hl
    state_dict = {}
    # Only process weight/bias tensors, NOT scale/metadata
    keys = [k for k in h if k != '__metadata__'
            and isinstance(h[k], dict) and 'data_offsets' in h[k]
            and not k.endswith('_scale')  # skip scale factors
            and not k.endswith('input_scale')]

    # Group: find scale for each weight
    scales = {}
    for k in h:
        if k.endswith('weight_scale') or k.endswith('input_scale'):
            scales[k] = h[k]

    for i, k in enumerate(keys):
        v = h[k]
        off = v['data_offsets']
        n = off[1] - off[0]
        f.seek(ds + off[0])
        raw = f.read(n)
        dtype_str = v['dtype']
        shape = v['shape']

        if dtype_str == 'F8_E4M3':
            fp8 = torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn)
            # 确保 reshape 前检查大小
            expected = 1
            for s in shape: expected *= s
            if fp8.numel() != expected:
                fp8 = fp8[:expected]
            fp8 = fp8.reshape(shape)

            # 找对应的 weight_scale
            sk = None
            for candidate in [k + '.weight_scale', k.rsplit('.', 1)[0] + '.weight_scale',
                             '.'.join(k.split('.')[:-1]) + '.weight_scale']:
                if candidate in scales:
                    sk = candidate
                    break

            if sk:
                so = scales[sk]['data_offsets']
                f.seek(ds + so[0])
                scale = struct.unpack('<f', f.read(4))[0]
                t = (fp8.float() * scale).to(torch.bfloat16)
            else:
                t = fp8.float().to(torch.bfloat16)
        elif dtype_str == 'F32':
            raw_t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            expected = 1
            for s in shape: expected *= s
            if raw_t.numel() != expected:
                raw_t = raw_t[:expected]
            t = raw_t.reshape(shape).to(torch.bfloat16)
        else:
            dtype_map = {'f32': torch.float32, 'bf16': torch.bfloat16, 'f16': torch.float16, 'f64': torch.float64}
            pt_dtype = dtype_map.get(dtype_str.lower(), torch.float32)
            raw_t = torch.frombuffer(bytearray(raw), dtype=pt_dtype)
            expected = 1
            for s in shape: expected *= s
            if raw_t.numel() != expected:
                raw_t = raw_t[:expected]
            t = raw_t.reshape(shape).to(torch.bfloat16)

        state_dict[k] = t
        if (i + 1) % 200 == 0:
            sz = sum(p.numel() * p.element_size() for p in state_dict.values()) / 1e9
            print(f"  [{time.time():.1f}] {i+1}/{len(keys)} ({sz:.1f}GB)", flush=True)

print(f"[{time.time():.1f}] Loaded {len(state_dict)} tensors", flush=True)

# 载入模型
print(f"[{time.time():.1f}] Loading state dict...", flush=True)
missing, unexpected = model.load_state_dict(state_dict)
if missing:
    print(f"Missing: {len(missing)}", flush=True)
if unexpected:
    print(f"Unexpected: {len(unexpected)}", flush=True)
print(f"[{time.time():.1f}] Model loaded successfully!", flush=True)

# Verify
p = next(model.parameters())
print(f"Sample weight: mean={p.mean():.4f}, std={p.std():.4f}", flush=True)
print(f"Total: {sum(p.numel() for p in model.parameters())/1e9:.1f}B", flush=True)
print(f"[{time.time():.1f}] DONE ({time.time()-t0:.0f}s)", flush=True)
