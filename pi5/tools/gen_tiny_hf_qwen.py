#!/usr/bin/env python3
"""Host-only: write a tiny synthetic Qwen2 / Qwen3 HF checkpoint (config.json, model.safetensors,
tokenizer.json) for the pack_model.py test in tests/run-modeltests.sh.
  gen_tiny_hf_qwen.py OUTDIR qwen2|qwen3 [--seed N]
Qwen2: hidden 64, ffn 128, 4 heads of 16, 2 kv heads, 2 layers, q/k/v biases, untied head.
Qwen3: 6 heads of head_dim 16 (q dim 96 != hidden 64), 2 kv heads, q/k norms, tied.
Vocabulary 300 rows: 256 byte tokens, 24 merges (ids 256..279), <|endoftext|> 280, <|im_start|> 281,
<|im_end|> 282 (eos), <|fim_prefix|> 283, <|fim_middle|> 284, <|fim_suffix|> 285, rest filler (the
embedding is larger than the tokenizer, as for the real Qwen models)."""
import argparse, json, os, sys
import numpy as np
from safetensors.numpy import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf
from gen_tiny_model import BPE_MERGES
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("arch", choices=("qwen2", "qwen3"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    q3 = a.arch == "qwen3"
    L, H, F, NH, NKV, HD, V = 2, 64, 128, 6 if q3 else 4, 2, 16, 300
    cfg = {"architectures": ["Qwen3ForCausalLM" if q3 else "Qwen2ForCausalLM"], "hidden_act": "silu",
           "hidden_size": H, "intermediate_size": F, "max_position_embeddings": 256,
           "num_attention_heads": NH, "num_hidden_layers": L, "num_key_value_heads": NKV,
           "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": q3,
           "vocab_size": V, "bos_token_id": 280, "eos_token_id": 282, "rope_scaling": None}
    if q3:
        cfg.update(head_dim=HD, attention_bias=False)
    json.dump(cfg, open(f"{a.out}/config.json", "w"))
    def r(*shape, s=0.05):
        return (s * rng.standard_normal(shape)).astype(np.float32)
    def nrm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    t = {"model.embed_tokens.weight": r(V, H, s=0.5), "model.norm.weight": nrm(H)}
    if not q3:
        t["lm_head.weight"] = r(V, H, s=0.5)
    for l in range(L):
        p = f"model.layers.{l}."
        t[p + "input_layernorm.weight"] = nrm(H)
        t[p + "post_attention_layernorm.weight"] = nrm(H)
        t[p + "self_attn.q_proj.weight"] = r(NH * HD, H)
        t[p + "self_attn.k_proj.weight"] = r(NKV * HD, H)
        t[p + "self_attn.v_proj.weight"] = r(NKV * HD, H)
        t[p + "self_attn.o_proj.weight"] = r(H, NH * HD)
        if q3:
            t[p + "self_attn.q_norm.weight"] = nrm(HD)
            t[p + "self_attn.k_norm.weight"] = nrm(HD)
        else:
            t[p + "self_attn.q_proj.bias"] = r(NH * HD, s=0.5)
            t[p + "self_attn.k_proj.bias"] = r(NKV * HD, s=0.5)
            t[p + "self_attn.v_proj.bias"] = r(NKV * HD, s=0.5)
        t[p + "mlp.gate_proj.weight"] = r(F, H)
        t[p + "mlp.up_proj.weight"] = r(F, H)
        t[p + "mlp.down_proj.weight"] = r(H, F)
    save_file(t, f"{a.out}/model.safetensors")
    cm = mf.gpt2_byte_chars()
    vocab = {cm[b]: b for b in range(256)}
    merges = []
    for m in BPE_MERGES:
        left, right = m.split(" ")
        vocab.setdefault(left + right, len(vocab))
        merges.append([left, right])
    assert len(vocab) <= 280
    added = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]
    special = [True, True, True, False, False, False]
    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": merges},
          "added_tokens": [{"id": 280 + i, "content": c, "special": s} for i, (c, s) in enumerate(zip(added, special))]}
    json.dump(tj, open(f"{a.out}/tokenizer.json", "w"))
if __name__ == "__main__":
    main()
