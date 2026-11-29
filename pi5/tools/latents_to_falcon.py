#!/usr/bin/env python3
"""Host-only: BF16 latent ternary-training checkpoint (onebitllms fine-tune of Falcon-E, e.g.
anthonylee991/falcon-coder-3b) -> a Falcon-E style packed checkpoint that pack_model.py --quant falcon reads.
Same rule as ~/bitnet/BitNet-tl1/work/falcon-coder/ternarize_latents.py (per matrix s = mean|W|,
code = clip(round(W / s), -1, 1)), written straight to the Falcon-E U8 layout (field i of byte (r, c)
is output row i*(out/4)+r, field = code + 1, weight_scale = 1/s) so no 6 GB bf16 ternary copy is needed.
Embedding, head and norms are copied unchanged. Prints the zero fraction (BitNet-style models: about
35-42%; the Falcon-Coder TQ uploads with 90-93% were garbage).
  latents_to_falcon.py SRC_HF_DIR DST_DIR
"""
import json, os, shutil, sys
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith((".json", ".jinja", ".txt")) and f != "model.safetensors.index.json":
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    idx = os.path.join(src, "model.safetensors.index.json")
    wm = json.load(open(idx))["weight_map"] if os.path.exists(idx) else None
    files = sorted(set(wm.values())) if wm else ["model.safetensors"]
    out, zeros = {}, []
    for fn in files:
        with safe_open(os.path.join(src, fn), framework="pt") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if name.endswith(".weight") and any(f".{p}." in name for p in LINEAR):
                    w = t.float()
                    s = w.abs().mean().clamp(min=1e-5)
                    q = (w / s).round().clamp(-1, 1).to(torch.int64)
                    zeros.append((q == 0).float().mean().item())
                    n = q.shape[0] // 4
                    assert q.shape[0] % 4 == 0
                    packed = torch.zeros(n, q.shape[1], dtype=torch.int64)
                    for i in range(4):
                        packed |= (q[i * n:(i + 1) * n] + 1) << (2 * i)
                    out[name] = packed.to(torch.uint8).contiguous()
                    out[name.replace(".weight", ".weight_scale")] = (1.0 / s).reshape(1).to(torch.float32)
                else:
                    out[name] = t.contiguous()
    save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    print(f"tensors {len(out)}, ternarized {len(zeros)}, zero fraction mean {sum(zeros) / len(zeros) * 100:.1f}% "
          f"(min {min(zeros) * 100:.1f}%, max {max(zeros) * 100:.1f}%)")


if __name__ == "__main__":
    main()
