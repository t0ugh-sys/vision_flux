#!/usr/bin/env python3
"""
Vision Banana - LoRA Instruction Tuning (24GB VRAM)

策略: 预编码数据集 + sequential CPU offload
- VAE/T5 仅编码用，编完释放
- Transformer 用 accelerate cpu_offload 逐子模块在 CPU/GPU 间移动

Usage:
    python train/train_lora.py --data_root ./data --tasks edge_detection
"""
import os, sys, math, gc
from pathlib import Path
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast
from peft import LoraConfig, get_peft_model
from tqdm import tqdm, trange

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TrainConfig, VISION_TASKS, PROJECT_ROOT, LORA_DIR, FP8_CHECKPOINT
from models.flux_loader import load_flux_for_training
from data.dataset import VisionInstructionDataset


def setup_lora(transformer, config):
    target_modules = [
        "to_q", "to_k", "to_v", "to_out.0",
        "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        "net.0.proj", "net.2",
        "norm1.linear", "norm1_context.linear",
        "proj_mlp", "proj_out",
    ]
    actual = {t for n, _ in transformer.named_modules() for t in target_modules if n.endswith(t)}
    valid = [t for t in target_modules if t in actual]
    print(f"[LoRA] targets ({len(valid)}): {valid}")
    cfg = LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha,
                     lora_dropout=0.0, target_modules=valid, bias="none")
    transformer = get_peft_model(transformer, cfg)
    n_train = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in transformer.parameters())
    print(f"[LoRA] trainable: {n_train/1e6:.1f}M / {n_total/1e9:.1f}B ({100*n_train/n_total:.2f}%)")
    return transformer


def train(args):
    config = TrainConfig(lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                         learning_rate=args.learning_rate, batch_size=args.batch_size,
                         gradient_accumulation_steps=args.gradient_accumulation_steps,
                         num_epochs=args.num_epochs, max_train_steps=args.max_steps,
                         image_size=args.image_size, dataset_path=args.data_root,
                         output_dir=Path(args.output_dir) if args.output_dir else LORA_DIR)
    task_names = args.tasks.split(",") if args.tasks else None
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    print(f"[Vision Banana] LoRA rank={args.lora_rank} img={args.image_size} tasks={task_names}")

    # ---- 1. Load all components to CPU ----
    comp = load_flux_for_training(config)
    transformer, vae = comp["transformer"], comp["vae"]
    text_encoder, text_encoder_2 = comp["text_encoder"], comp["text_encoder_2"]
    tokenizer, tokenizer_2 = comp["tokenizer"], comp["tokenizer_2"]

    # ---- 2. LoRA on CPU ----
    transformer = setup_lora(transformer, config)
    transformer.train()

    # ---- 3. Dataset ----
    ds = VisionInstructionDataset(data_root=config.dataset_path or str(PROJECT_ROOT/"data"),
                                   split="train", image_size=config.image_size,
                                   task_names=task_names, max_samples=args.max_samples, augment=False)
    dl = DataLoader(ds, batch_size=config.batch_size, shuffle=False,
                    num_workers=config.num_workers, pin_memory=True)

    # ---- 4. Pre-encode (VAE+T5 on GPU, transformer stays on CPU) ----
    print(f"\n[Pre-encode] {len(dl)} batches...")
    all_in, all_out, all_pe, all_pp = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(dl, desc="Encoding"):
            img_in, img_out, instr = batch["input_image"], batch["output_image"], batch["instruction"]

            # VAE
            vae.to(device)
            in_l = vae.encode(img_in.to(device, dtype=dtype)).latent_dist.sample()
            in_l = (in_l - vae.config.shift_factor) * vae.config.scaling_factor
            out_l = vae.encode(img_out.to(device, dtype=dtype)).latent_dist.sample()
            out_l = (out_l - vae.config.shift_factor) * vae.config.scaling_factor
            vae.to("cpu")

            # Pack: [B,16,H,W] -> [B,(H/2)*(W/2),64]
            b, c, h, w = in_l.shape
            pack = lambda x: x.view(b,c,h//2,2,w//2,2).permute(0,2,4,1,3,5).reshape(b,(h//2)*(w//2),c*4)
            in_p, out_p = pack(in_l), pack(out_l)

            # T5 + CLIP
            text_encoder_2.to(device); text_encoder.to(device)
            t5_tok = tokenizer_2(instr, padding="max_length", max_length=512,
                                 truncation=True, return_tensors="pt").to(device)
            pe = text_encoder_2(input_ids=t5_tok.input_ids, attention_mask=t5_tok.attention_mask).last_hidden_state
            del t5_tok
            clip_tok = tokenizer(instr, padding="max_length", max_length=77,
                                 truncation=True, return_tensors="pt").to(device)
            pp = text_encoder(**clip_tok).pooler_output
            del clip_tok
            text_encoder_2.to("cpu"); text_encoder.to("cpu")
            torch.cuda.empty_cache()

            all_in.append(in_p.cpu()); all_out.append(out_p.cpu())
            all_pe.append(pe.cpu()); all_pp.append(pp.cpu())

    del vae, text_encoder, text_encoder_2
    torch.cuda.empty_cache(); gc.collect()

    # ---- 5. Transformer to GPU + cpu_offload ----
    from accelerate import cpu_offload
    transformer = transformer.to(device)
    alloc_before = torch.cuda.memory_allocated() / 1e9
    cpu_offload(transformer, execution_device=device, offload_buffers=True)
    gc.collect(); torch.cuda.empty_cache()
    alloc_after = torch.cuda.memory_allocated() / 1e9
    print(f"  ✓ GPU: {alloc_before:.1f}→{alloc_after:.1f} GB")

    # ---- 6. Optimizer ----
    trainable = [p for p in transformer.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=config.learning_rate,
                            betas=(config.adam_beta1, config.adam_beta2),
                            weight_decay=config.adam_weight_decay)

    # ---- 7. Training loop ----
    cached = list(zip(all_in, all_out, all_pe, all_pp))
    n_up = len(cached) * config.num_epochs // config.gradient_accumulation_steps
    max_steps = min(config.max_train_steps, n_up) if config.max_train_steps > 0 else n_up
    g_step, tot_loss = 0, 0.0
    pbar = tqdm(range(max_steps), desc="Training")
    print(f"[Training] {max_steps} steps"); opt.zero_grad()

    for epoch in range(config.num_epochs):
        if g_step >= max_steps: break
        for idx, (in_p, out_p, pe, pp) in enumerate(cached):
            if g_step >= max_steps: break
            in_p, out_p = in_p.to(device), out_p.to(device)
            pe, pp = pe.to(device), pp.to(device)
            b, seq = in_p.shape[0], in_p.shape[1]

            # Flow matching
            t = torch.rand(b, device=device)
            noise = (1-t[:,None,None])*in_p + t[:,None,None]*out_p
            target = out_p - in_p

            # IDs
            lh = int(seq**0.5)
            iids = torch.zeros(lh,lh,3,device=device,dtype=dtype)
            iids[...,1]=torch.arange(lh,device=device,dtype=dtype)[:,None]
            iids[...,2]=torch.arange(lh,device=device,dtype=dtype)[None,:]
            iids = iids.reshape(-1,3)
            tids = torch.zeros(pe.shape[1],3,device=device,dtype=dtype)
            tids[:,1]=torch.arange(pe.shape[1],device=device,dtype=dtype)

            with autocast("cuda", dtype=dtype):
                pred = transformer(hidden_states=noise, timestep=t,
                                   guidance=torch.full((b,),3.5,device=device,dtype=dtype),
                                   pooled_projections=pp, encoder_hidden_states=pe,
                                   txt_ids=tids, img_ids=iids, return_dict=False)[0]
                loss = F.mse_loss(pred.float(), target.float())

            loss = loss / config.gradient_accumulation_steps
            loss.backward()
            tot_loss += loss.item()

            if (idx+1) % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step(); opt.zero_grad()
                g_step += 1; pbar.update(1)
                pbar.set_postfix({"loss": f"{tot_loss/config.gradient_accumulation_steps:.4f}"})
                tot_loss = 0.0
                if g_step % config.save_steps == 0:
                    sd = output_dir / f"ckpt-{g_step}"; sd.mkdir(parents=True, exist_ok=True)
                    transformer.save_pretrained(str(sd/"lora_adapter"))
                    torch.save({"transformer_state_dict":transformer.state_dict(),
                                "optimizer_state_dict":opt.state_dict(),
                                "global_step":g_step}, str(sd/"training_state.pt"))
                    print(f"  ✓ Saved: {sd}")

    # ---- 8. Save final ----
    sd = output_dir / "final"; sd.mkdir(parents=True, exist_ok=True)
    transformer.save_pretrained(str(sd/"lora_adapter"))
    torch.save({"transformer_state_dict":transformer.state_dict(),
                "optimizer_state_dict":opt.state_dict(),
                "global_step":g_step}, str(sd/"training_state.pt"))
    print(f"\n[Vision Banana] Done! → {sd}")
    return output_dir


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--tasks", default=None)
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--image_size", type=int, default=768)
    p.add_argument("--output_dir", default=None)
    args = p.parse_args()
    train(args)
