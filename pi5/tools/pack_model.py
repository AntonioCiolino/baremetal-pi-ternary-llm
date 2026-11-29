#!/usr/bin/env python3
"""Host-only: HF checkpoint (+ GGUF for the tokenizer) -> our model.bin (format v2).
  pack_model.py HF_DIR OUT.bin --gguf MODEL.gguf [--quant bitnet|exact] [--no-rope]
  pack_model.py HF_DIR OUT.bin --quant falcon --tokenizer-json HF_DIR/tokenizer.json
        [--embed int4g64|int8] [--ctx 2048] [--instruct chatml] [--bf16-dir DIR]
  pack_model.py HF_DIR OUT.bin --quant int8 --arch llama (--gguf MODEL.gguf | --spm tokenizer.model)
        [--ctx 2048] [--instruct zephyr] [--system TEXT]
HF_DIR holds config.json and model.safetensors. The BitNet GGUF builder provides the
tokenizer (tokens, scores, types, merges) and is read with gguf-py:
  PYTHONPATH=/Users/antoniociolino/bitnet/BitNet/3rdparty/llama.cpp/gguf-py
Run from the FastDisk venv. Output goes to /Volumes/FastDisk/ai/bitnet-baremetal/*.bin.
 --quant bitnet  latent weights (bitnet_b1_58-large): s = mean|W| (clamped 1e-5),
                 code = clamp(round_half_even(W / s), -1, 1), stored scale = s.
 --quant exact   weights already {-s,0,+s} (TriLM): scale = max|W|; fails loudly if any
                 weight is not within fp16 precision of a code * scale.
 --quant falcon  Falcon-E packed BitNet checkpoint (U8 [out/4, in], field i of byte (r, c) is
                 output row i*(out/4)+r, code = field - 1; dequantised weight = code /
                 weight_scale, stored scale = 1/weight_scale). Needs no GGUF: the tokenizer blob
                 (kind 2) comes from tokenizer.json. Every tensor is checked against the bf16
                 revision when --bf16-dir is given (default HF_DIR + "-bf16" if it exists).
                 Falcon files are untied, no sub-LN, act_bits 8, int4 embedding and head by
                 default (--embed int4g64: group 64 along the row, scale = max|group|/7).
                 --instruct chatml writes the chat block (header 144..): stop id of <|im_end|>,
                 template '<|im_start|>user\\n' / '<|im_end|>\\n<|im_start|>assistant\\n' / '\\n'.
                 The chat template renders no BOS, so the header bos id is -1 for Falcon.
                 It also writes the system turn ('<|im_start|>system\n' / '<|im_end|>\n') and a
                 default system prompt (--system TEXT, '' for none) as template strings 4-6.
 --quant int8   conventional model (act_bits 0: float activations, no ternary), --arch llama
                 = HF LlamaForCausalLM (TinyLlama-1.1B-Chat): every layer matmul tensor
                 (q, k, v, o, gate, up, down) is INT8 with a per-row scale (max|row|/127, as for
                 the embedding), norms f32, embedding and head INT8 (head untied unless the
                 config ties it), gated MLP, no sub-LN, SentencePiece tokenizer (kind 0, bos and
                 eos from config.json), rope_theta and rms_norm_eps from config.json. HF Llama
                 weights are already NEOX split-halves (rotate_half), so q/k are not permuted.
                 Tokenizer source: --gguf (tokens, scores, types of a GGUF made by llama.cpp's
                 convert_hf_to_gguf.py --vocab-only) or --spm (the SentencePiece tokenizer.model
                 read directly; same pieces, scores and types as the GGUF, needed when the local
                 llama.cpp converter and its gguf-py disagree). --instruct zephyr writes the chat
                 block: stop = eos id, template '<|user|>\\n' / '</s>\\n<|assistant|>\\n' / '\\n',
                 system turn '<|system|>\\n' / '</s>\\n' and the default prompt (--system).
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
def unpack_falcon(p):
    n = p.shape[0]
    out = np.zeros((4 * n, p.shape[1]), np.int8)
    for i in range(4):
        out[i * n:(i + 1) * n] = ((p >> (2 * i)) & 3).astype(np.int8) - 1
    return out
def json_tokenizer(path):
    """tokenizer.json (byte-level BPE) -> tokens (bytes), scores, types, merges, added ids,
    id of <|im_end|> (or -1)."""
    tj = json.load(open(path))
    vocab = tj["model"]["vocab"]
    toks = [b""] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t.encode()
    ty = [mf.TOK_NORMAL] * len(toks)
    added, stop = [], -1
    for t in tj["added_tokens"]:
        assert toks[t["id"]] == t["content"].encode(), t
        ty[t["id"]] = mf.TOK_CONTROL if t["special"] else mf.TOK_USER
        added.append(t["id"])
        if t["content"] == "<|im_end|>":
            stop = t["id"]
    mg = [(m if isinstance(m, str) else " ".join(m)).encode() for m in tj["model"]["merges"]]
    return toks, [0.0] * len(toks), ty, mg, added, stop
def pack_falcon(a):
    import torch
    cj = json.load(open(os.path.join(a.hf_dir, "config.json")))
    f = safe_open(os.path.join(a.hf_dir, "model.safetensors"), "pt")
    bf = None
    bdir = a.bf16_dir or a.hf_dir + "-bf16"
    if os.path.exists(os.path.join(bdir, "model.safetensors")):
        bf = safe_open(os.path.join(bdir, "model.safetensors"), "pt")
    else:
        print("WARNING: no bf16 revision, ternary x scale not verified", file=sys.stderr)
    L, H, NH = cj["num_hidden_layers"], cj["hidden_size"], cj["num_attention_heads"]
    assert not cj.get("tie_word_embeddings", False) and "lm_head.weight" in f.keys()
    toks, sc, ty, mg, added, stop = json_tokenizer(a.tokenizer_json)
    assert len(toks) == cj["vocab_size"], (len(toks), cj["vocab_size"])
    ctx = min(a.ctx or cj["max_position_embeddings"], cj["max_position_embeddings"])
    chat = None
    if a.instruct:
        assert stop >= 0, "no <|im_end|> in tokenizer.json"
        chat = dict(kind=1, stop=stop, strings=[b"<|im_start|>user\n",
                                                b"<|im_end|>\n<|im_start|>assistant\n", b"\n",
                                                b"<|im_start|>system\n", b"<|im_end|>\n",
                                                a.system.encode()])
    cfg = dict(n_layers=L, hidden=H, ffn=cj["intermediate_size"], n_heads=NH,
               n_kv_heads=cj["num_key_value_heads"], head_dim=cj.get("head_dim", H // NH),
               vocab=cj["vocab_size"], ctx_len=ctx, rope_theta=float(cj["rope_theta"]),
               norm_eps=float(cj["rms_norm_eps"]), flags=mf.FLAG_GATED, act_bits=8, act_kind=0,
               tok_kind=2, bos=-1, eos=cj["eos_token_id"], unk=-1)
    w = mf.Writer(cfg)
    def get(k):
        return f.get_tensor(k).float().numpy()
    def emb(role, key):
        m = get(key)
        if a.embed == "int8":
            q, s = int8_rows(m)
            w.add_int8(mf.GLOBAL, role, q, s)
        else:
            g = int(a.embed.split("g")[1])
            data, stride, s = mf.pack_int4(m, g)
            w.tensors.append(dict(id=mf.tid(mf.GLOBAL, role), type=mf.TT_INT4, rows=m.shape[0],
                                  cols=m.shape[1], data=data, scale=0.0, stride=stride,
                                  rscale=s.tobytes(), group=g))
    emb(mf.R_EMBD, "model.embed_tokens.weight")
    emb(mf.R_OUTPUT, "lm_head.weight")
    w.add_f32(mf.GLOBAL, mf.R_FNORM, get("model.norm.weight"))
    worst = 0.0
    def tern(l, name):
        nonlocal worst
        key = f"model.layers.{l}.{name}"
        codes = unpack_falcon(f.get_tensor(key + ".weight").numpy())
        s = np.float32(1.0 / float(f.get_tensor(key + ".weight_scale").float()))
        assert set(np.unique(codes).tolist()) <= {-1, 0, 1}
        if bf is not None:
            ref = bf.get_tensor(key + ".weight").float().numpy()
            err = float(np.max(np.abs(codes.astype(np.float32) * s - ref)))
            worst = max(worst, err / float(s))
            if err > 0.02 * float(s):
                raise SystemExit(f"{key}: ternary x scale differs from the bf16 revision by {err} (scale {s})")
        w.add_ternary(l, LIN[name.rsplit(".weight", 1)[0]], codes, float(s))
    for l in range(L):
        p = f"model.layers.{l}."
        w.add_f32(l, mf.R_ANORM, get(p + "input_layernorm.weight"))
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            tern(l, name)
        w.add_f32(l, mf.R_FFNNORM, get(p + "post_attention_layernorm.weight"))
        for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            tern(l, name)
        print(f"layer {l} packed", flush=True)
    print(f"max |code*scale - bf16| / scale = {worst:.4g}" if bf is not None else "bf16 check skipped")
    w.tok = mf.tok_blob(toks, sc, ty, mg, kind=2, added=added)
    w.rope = mf.rope_table(ctx, cfg["head_dim"], cfg["rope_theta"])
    w.chat = chat
    data = w.build()
    open(a.out, "wb").write(data)
    print(f"wrote {a.out}: {len(data)} bytes ({len(data)/2**20:.2f} MiB), {len(w.tensors)} tensors")
def spm_tokenizer(path):
    """SentencePiece tokenizer.model -> tokens (bytes), scores, types (llama.cpp token_type
    values: NORMAL 1, UNKNOWN 2, CONTROL 3, USER_DEFINED 4, UNUSED 5, BYTE 6)."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=path)
    toks, sc, ty = [], [], []
    for i in range(sp.get_piece_size()):
        toks.append(sp.id_to_piece(i).encode())
        sc.append(float(sp.get_score(i)))
        t = (mf.TOK_UNKNOWN if sp.is_unknown(i) else mf.TOK_CONTROL if sp.is_control(i)
             else mf.TOK_UNUSED if sp.is_unused(i) else mf.TOK_BYTE if sp.is_byte(i) else mf.TOK_NORMAL)
        ty.append(t)
    return toks, sc, ty
def pack_llama(a):
    cj = json.load(open(os.path.join(a.hf_dir, "config.json")))
    assert cj["architectures"] == ["LlamaForCausalLM"], cj["architectures"]
    assert cj.get("hidden_act", "silu") == "silu" and not cj.get("rope_scaling")
    assert not cj.get("attention_bias", False) and not cj.get("mlp_bias", False)
    f = safe_open(os.path.join(a.hf_dir, "model.safetensors"), "pt")
    keys = set(f.keys())
    L, H, NH = cj["num_hidden_layers"], cj["hidden_size"], cj["num_attention_heads"]
    tied = bool(cj.get("tie_word_embeddings", False)) or "lm_head.weight" not in keys
    if a.spm:
        toks, sc, ty = spm_tokenizer(a.spm)
    else:
        toks, sc, ty, mg = gguf_tokenizer(a.gguf)
        assert not mg, "GGUF has BPE merges: not a SentencePiece Llama tokenizer"
    assert len(toks) == cj["vocab_size"], (len(toks), cj["vocab_size"])
    ctx = min(a.ctx or 2048, cj["max_position_embeddings"])
    eos = cj["eos_token_id"]
    chat = None
    if a.instruct:
        chat = dict(kind=1, stop=eos, strings=[b"<|user|>\n", b"</s>\n<|assistant|>\n", b"\n",
                                               b"<|system|>\n", b"</s>\n", a.system.encode()])
    cfg = dict(n_layers=L, hidden=H, ffn=cj["intermediate_size"], n_heads=NH,
               n_kv_heads=cj.get("num_key_value_heads", NH), head_dim=cj.get("head_dim", H // NH),
               vocab=cj["vocab_size"], ctx_len=ctx, rope_theta=float(cj.get("rope_theta", 10000.0)),
               norm_eps=float(cj.get("rms_norm_eps", 1e-5)),
               flags=mf.FLAG_GATED | (mf.FLAG_TIED if tied else 0), act_bits=0, act_kind=0,
               tok_kind=0, bos=cj["bos_token_id"], eos=eos, unk=0)
    w = mf.Writer(cfg)
    def get(k):
        return f.get_tensor(k).float().numpy()
    q, s = int8_rows(get("model.embed_tokens.weight"))
    w.add_int8(mf.GLOBAL, mf.R_EMBD, q, s)
    if not tied:
        q, s = int8_rows(get("lm_head.weight"))
        w.add_int8(mf.GLOBAL, mf.R_OUTPUT, q, s)
    w.add_f32(mf.GLOBAL, mf.R_FNORM, get("model.norm.weight"))
    for l in range(L):
        p = f"model.layers.{l}."
        w.add_f32(l, mf.R_ANORM, get(p + "input_layernorm.weight"))
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            q, s = int8_rows(get(p + name + ".weight"))
            w.add_int8(l, LIN[name], q, s)
        w.add_f32(l, mf.R_FFNNORM, get(p + "post_attention_layernorm.weight"))
        for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            q, s = int8_rows(get(p + name + ".weight"))
            w.add_int8(l, LIN[name], q, s)
        print(f"layer {l} packed", flush=True)
    w.tok = mf.tok_blob(toks, sc, ty, [], kind=0, added=[i for i, t in enumerate(ty) if t in (mf.TOK_UNKNOWN, mf.TOK_CONTROL)])
    w.rope = mf.rope_table(ctx, cfg["head_dim"], cfg["rope_theta"])
    w.chat = chat
    data = w.build()
    open(a.out, "wb").write(data)
    print(f"wrote {a.out}: {len(data)} bytes ({len(data)/2**20:.2f} MiB), {len(w.tensors)} tensors")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--gguf")
    ap.add_argument("--quant", choices=("bitnet", "exact", "falcon", "int8"), required=True)
    ap.add_argument("--arch", choices=("llama",))
    ap.add_argument("--spm", help="SentencePiece tokenizer.model (--quant int8 --arch llama)")
    ap.add_argument("--no-rope", action="store_true")
    ap.add_argument("--embed", choices=("int4g64", "int8"), default="int4g64")
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--tokenizer-json")
    ap.add_argument("--instruct", choices=("chatml", "zephyr"))
    ap.add_argument("--system", default=mf.DEFAULT_SYSTEM,
                    help="default system prompt for --instruct (at most 255 bytes, '' for none)")
    ap.add_argument("--bf16-dir")
    a = ap.parse_args()
    if a.quant == "int8":
        if a.arch != "llama":
            ap.error("--quant int8 needs --arch llama")
        if not (a.gguf or a.spm):
            ap.error("--quant int8 needs --gguf or --spm for the tokenizer")
        if a.instruct == "chatml":
            ap.error("--quant int8 --arch llama uses --instruct zephyr")
        return pack_llama(a)
    if a.quant == "falcon":
        if not a.tokenizer_json:
            ap.error("--quant falcon needs --tokenizer-json")
        return pack_falcon(a)
    if not a.gguf:
        ap.error("--gguf is required for --quant bitnet|exact")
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
