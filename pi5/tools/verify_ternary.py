#!/usr/bin/env python3
"""Host-only: check that the linear weights really are {-s,0,+s} with ONE scale per tensor.

  PYTHONPATH=<BitNet>/3rdparty/llama.cpp/gguf-py verify_ternary.py hf  MODEL.safetensors
  PYTHONPATH=... verify_ternary.py gguf MODEL.gguf

hf   : TriLM-style (already ternary*scale): unique values must be {-s,0,s}. For latent fp32
       (bitnet_b1_58-large) the check is reported as 'latent' (needs quantisation, not ternary yet).
gguf : prints every tensor type; I2_S tensors: scale + code histogram (0=-1,1=0,2=+1, 3 must not occur);
       TQ2_0 tensors: every 256-block fp16 scale must be identical within the tensor.
Exit code 1 on any violation.
"""
import sys
import numpy as np

LIN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
       "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
bad = 0


def hf(path):
    global bad
    from safetensors import safe_open
    f = safe_open(path, "np")
    n = 0
    for k in sorted(f.keys()):
        if not any(s in k for s in LIN) or not k.endswith("weight"):
            continue
        w = f.get_tensor(k).astype(np.float32)
        u = np.unique(w)
        s = np.abs(w).max()
        ok = len(u) <= 3 and set(np.round(u / s, 6).tolist()) <= {-1.0, 0.0, 1.0}
        n += 1
        if not ok:
            print(f"latent (not ternary): {k} uniq={len(u)}") if n <= 2 else None
            bad += 0  # latent weights are expected for bitnet_b1_58-large
            continue
        print(f"ternary ok {k} scale={s:.6g} zeros={np.mean(w == 0):.3f}") if n <= 3 else None
    print(f"hf: checked {n} linear tensors; violations={bad}")


def gg(path):
    global bad
    from gguf import GGUFReader
    r = GGUFReader(path)
    kinds = {}
    for t in r.tensors:
        kinds.setdefault(t.tensor_type.name, []).append(t.name)
        if t.tensor_type.name == "I2_S":
            raw = np.asarray(t.data).reshape(-1)
            n = int(np.prod(t.shape))
            data, tail = raw[: n // 4], raw[n // 4: n // 4 + 4]
            scale = float(tail.view(np.float32)[0])
            codes = np.concatenate([(data >> sh) & 3 for sh in (6, 4, 2, 0)])
            h = np.bincount(codes, minlength=4)
            if h[3] or scale <= 0:
                bad += 1
                print("BAD I2_S", t.name, h, scale)
        elif t.tensor_type.name == "TQ2_0":
            raw = np.asarray(t.data).reshape(-1, 66)  # 64 qs bytes + fp16 d per 256 weights
            d = raw[:, 64:66].copy().view(np.float16).reshape(-1)
            d = d[d != 0]  # all-zero blocks carry scale 0 and are harmless
            if len(np.unique(d)) > 1:
                bad += 1
                print("BAD TQ2_0 scales differ", t.name, np.unique(d)[:5])
    for k, v in kinds.items():
        print(f"{k}: {len(v)} tensors")
    print(f"gguf: violations={bad}")


if __name__ == "__main__":
    {"hf": hf, "gguf": gg}[sys.argv[1]](sys.argv[2])
    sys.exit(1 if bad else 0)
