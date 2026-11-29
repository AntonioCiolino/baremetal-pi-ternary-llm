#!/usr/bin/env python3
"""Host-only: inspect tiiuae/Falcon-E-1B-Instruct and prove that the packed BitNet checkpoint
(main revision) equals ternary codes x scale of the bf16 revision.
  inspect_falcon.py [PACKED_DIR [BF16_DIR]]
Layout (transformers/integrations/bitnet.py): weight U8 [out/4, in]; code i of byte b in
row r is ((b >> 2i) & 3) - 1 and belongs to output row i*(out/4) + r. weight_scale is a
bf16 [1] per tensor and the layer computes y = (q_int8 @ codes.T) / (act_scale * weight_scale),
so the dequantised weight is codes / weight_scale. Activations: per-token absmax,
scale = 127 / max(|x|, 1e-5), round half-even, clamp [-128, 127]. No norm inside BitLinear
(use_rms_norm false in this config), no inner_attn_ln / ffn_layernorm keys."""
import sys
import torch
from safetensors import safe_open
D = "/Volumes/FastDisk/ai/bitnet-baremetal/hf/"
def unpack(p):
    n = p.shape[0]
    out = torch.zeros((4 * n, p.shape[1]), dtype=torch.int8)
    for i in range(4):
        out[i * n:(i + 1) * n] = (((p >> (2 * i)) & 3).to(torch.int8)) - 1
    return out
def main():
    pd = sys.argv[1] if len(sys.argv) > 1 else D + "Falcon-E-1B-Instruct"
    bd = sys.argv[2] if len(sys.argv) > 2 else D + "Falcon-E-1B-Instruct-bf16"
    f = safe_open(pd + "/model.safetensors", "pt")
    g = safe_open(bd + "/model.safetensors", "pt")
    keys = list(f.keys())
    u8 = bf = 0
    for k in keys:
        s = f.get_slice(k)
        n = 1
        for d in s.get_shape(): n *= d
        if s.get_dtype() == "U8": u8 += n
        else: bf += n
    print(f"packed checkpoint: {len(keys)} tensors, U8 bytes {u8}, BF16 elements {bf}")
    for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
        s = f.get_slice(k); print(" ", k, s.get_dtype(), s.get_shape())
    sub = [k for k in keys if "inner_attn_ln" in k or "ffn_layernorm" in k or "sub_norm" in k]
    print("sub-norm keys:", sub or "none")
    print("bf16 revision tensors:", len(list(g.keys())))
    worst, nt, scales = 0.0, 0, []
    for k in keys:
        if not k.endswith(".weight") or f.get_slice(k).get_dtype() != "U8": continue
        codes = unpack(f.get_tensor(k))
        assert int(codes.min()) >= -1 and int(codes.max()) <= 1, k
        ws = f.get_tensor(k + "_scale")
        assert ws.numel() == 1, k
        w = g.get_tensor(k).float()
        assert w.shape == codes.shape, (k, w.shape, codes.shape)
        deq = codes.float() / ws.float()
        dev = (deq - w).abs().max().item()
        rel = dev / w.abs().max().item()
        # bf16 weight = round_bf16(code / scale): deviation must be within one bf16 ulp (2^-8 rel)
        assert torch.equal(deq.bfloat16(), g.get_tensor(k)) or rel < 2 ** -7, (k, dev)
        worst = max(worst, dev); nt += 1; scales.append(float(ws))
        if nt % 40 == 0: print(" ..", nt, "tensors checked", flush=True)
    print(f"checked {nt} ternary tensors: codes in {{-1,0,1}}, per-tensor scale, "
          f"max |codes/ws - bf16 revision| = {worst:.6g}; ws range {min(scales):.4f} .. {max(scales):.4f}")
    print("OK")
main()
