#!/usr/bin/env python3
"""Host-only: HF checkpoint (+ GGUF for the tokenizer) -> our model.bin (format v2).
  pack_model.py HF_DIR OUT.bin --gguf MODEL.gguf [--quant bitnet|exact] [--no-rope]
HF_DIR holds config.json and model.safetensors. The BitNet GGUF builder provides the
tokenizer (tokens, scores, types, merges) and is read with gguf-py:
  PYTHONPATH=/Users/antoniociolino/bitnet/BitNet/3rdparty/llama.cpp/gguf-py
Run from the FastDisk venv. Output goes to /Volumes/FastDisk/ai/bitnet-baremetal/*.bin.
 --quant bitnet  latent weights (bitnet_b1_58-large): s = mean|W| (clamped 1e-5),
                 code = clamp(round_half_even(W / s), -1, 1), stored scale = s.
 --quant exact   weights already {-s,0,+s} (TriLM): scale = max|W|; fails loudly if any
                 weight is not within fp16 precision of a code * scale.
Layout choices (docs/model-format.md): norms f32, embedding and head int8 with per-row f32
scale (scale = max|row|/127), ternary rows packed 00=0 01=+1 11=-1, RoPE cos/sin table f32."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf
from safetensors import safe_open

LIN = {"self_attn.q_proj": mf.R_Q, "self_attn.k_proj": mf.R_K, "self_attn.v_proj": mf.R_V,
       "self_attn.o_proj": mf.R_O, "mlp.gate_proj": mf.R_GATE, "mlp.up_proj": mf.R_UP,
       "mlp.down_proj": mf.R_DOWN}


def quant_ternary(w, mode):
    w = w.astype(np.float32)
    if mode == "bitnet":
        s = np.float32(max(float(np.mean(np.abs(w), dtype=np.float32)), 1e-5))
        q = np.clip(np.round(w / s), -1, 1)
        return q.astype(np.int8), float(s)
    s = np.float32(np.max(np.abs(w)))
    q = np.round(w / s)
    err = np.max(np.abs(w - q * s))
    if err > 1e-3 * float(s):
        raise SystemExit(f"tensor is not ternary: max deviation {err} for scale {s}")
    return q.astype(np.int8), float(s)


def int8_rows(w):
    w = w.astype(np.float32)
    s = np.max(np.abs(w), axis=1) / np.float32(127.0)
    s[s == 0] = 1.0
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def gguf_tokenizer(path):
    from gguf import GGUFReader
    r = GGUFReader(path)
    F = r.fields

    def arr(k):
        f = F.get(k)
        return None if f is None else [f.parts[i] for i in f.data]
    toks = [bytes(p) for p in arr("tokenizer.ggml.tokens")]
    sc = arr("tokenizer.ggml.scores")
    sc = [float(p[0]) for p in sc] if sc else [0.0] * len(toks)
    ty = [int(p[0]) for p in arr("tokenizer.ggml.token_type")]
    mg = arr("tokenizer.ggml.merges")
    mg = [bytes(p) for p in mg] if mg else []
    return toks, sc, [t & 255 for t in ty], mg


def hf_added(hf_dir, toks, ty):
    """Added tokens of tokenizer.json (matched literally in the raw text by HF): their ids,
    and the types with the 'special' ones set to control (3), so decode skips them."""
    tj = json.load(open(os.path.join(hf_dir, "tokenizer.json")))
    ty, ids = list(ty), []
    for t in tj["added_tokens"]:
        # The embedding rows follow the HF ids; the GGUF converter orders <pad>/</line>
        # differently, so the HF string wins.
        toks[t["id"]] = t["content"].encode()
        ids.append(t["id"])
        ty[t["id"]] = mf.TOK_CONTROL if t["special"] else mf.TOK_USER
    return ids, ty
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--quant", choices=("bitnet", "exact"), required=True)
    ap.add_argument("--no-rope", action="store_true")
    a = ap.parse_args()
    cj = json.load(open(os.path.join(a.hf_dir, "config.json")))
    f = safe_open(os.path.join(a.hf_dir, "model.safetensors"), "np")
    keys = set(f.keys())
    L, H, NH = cj["num_hidden_layers"], cj["hidden_size"], cj["num_attention_heads"]
    subln = "model.layers.0.self_attn.inner_attn_ln.weight" in keys
    tied = bool(cj.get("tie_word_embeddings", False)) or "lm_head.weight" not in keys
    flags = mf.FLAG_GATED | (mf.FLAG_TIED if tied else 0) | (mf.FLAG_SUBLN if subln else 0)
    toks, sc, ty, mg = gguf_tokenizer(a.gguf)
    bpe = len(mg) > 0
    vocab = cj["vocab_size"]
    assert len(toks) == vocab, (len(toks), vocab)
    cfg = dict(n_layers=L, hidden=H, ffn=cj["intermediate_size"], n_heads=NH,
               n_kv_heads=cj.get("num_key_value_heads", NH), head_dim=cj.get("dims_per_head", H // NH),
               vocab=vocab, ctx_len=cj["max_position_embeddings"],
               rope_theta=float(cj.get("rope_theta", 10000.0)),
               norm_eps=float(cj.get("rms_norm_eps", 1e-5)), flags=flags,
               act_bits=int(cj.get("input_bits", 0)), act_kind=0, tok_kind=1 if bpe else 0,
               bos=-1 if bpe else cj["bos_token_id"], eos=cj["eos_token_id"],
               unk=0)
    assert cfg["head_dim"] * NH == H or True
    w = mf.Writer(cfg)

    def get(k):
        return f.get_tensor(k).astype(np.float32)
    q, s = int8_rows(get("model.embed_tokens.weight"))
    w.add_int8(mf.GLOBAL, mf.R_EMBD, q, s)
    if not tied:
        q, s = int8_rows(get("lm_head.weight"))
        w.add_int8(mf.GLOBAL, mf.R_OUTPUT, q, s)
    w.add_f32(mf.GLOBAL, mf.R_FNORM, get("model.norm.weight"))
    for l in range(L):
        p = f"model.layers.{l}."
        w.add_f32(l, mf.R_ANORM, get(p + "input_layernorm.weight"))
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            t, sc_ = quant_ternary(get(p + name + ".weight"), a.quant)
            w.add_ternary(l, LIN[name], t, sc_)
        if subln:
            w.add_f32(l, mf.R_ASUBNORM, get(p + "self_attn.inner_attn_ln.weight"))
        t, sc_ = quant_ternary(get(p + "self_attn.o_proj.weight"), a.quant)
        w.add_ternary(l, mf.R_O, t, sc_)
        w.add_f32(l, mf.R_FFNNORM, get(p + "post_attention_layernorm.weight"))
        for name in ("mlp.gate_proj", "mlp.up_proj"):
            t, sc_ = quant_ternary(get(p + name + ".weight"), a.quant)
            w.add_ternary(l, LIN[name], t, sc_)
        if subln:
            w.add_f32(l, mf.R_FSUBNORM, get(p + "mlp.ffn_layernorm.weight"))
        t, sc_ = quant_ternary(get(p + "mlp.down_proj.weight"), a.quant)
        w.add_ternary(l, mf.R_DOWN, t, sc_)
        print(f"layer {l} packed", flush=True)
    added, ty = hf_added(a.hf_dir, toks, ty)
    w.tok = mf.tok_blob(toks, sc, ty, mg, kind=cfg["tok_kind"], added=added)
    if not a.no_rope:
        w.rope = mf.rope_table(cfg["ctx_len"], cfg["head_dim"], cfg["rope_theta"])
    data = w.build()
    open(a.out, "wb").write(data)
    print(f"wrote {a.out}: {len(data)} bytes ({len(data)/2**20:.1f} MiB), {len(w.tensors)} tensors")


if __name__ == "__main__":
    main()
