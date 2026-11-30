#!/usr/bin/env python3
"""Host-only: write small random models in the v2 format (not committed, tests generate them
into build/).
  gen_tiny_model.py OUT.bin [--variant base|gqa|untied|nosubln] [--seed N]
  gen_tiny_model.py --all DIR      writes tiny-<variant>.bin for every variant
base: 2 layers, hidden 64, ffn 128, 4 heads (MHA), head_dim 16, vocab 300, ctx 128, tied,
sub-LN, gated, int8 activations. gqa: n_kv_heads 2. untied: separate int8 head.
nosubln: no sub-LN norms, float activations (act_bits 0, like TriLM).
odd: other dimensions for the engine tests: 3 layers, hidden 80 (5 blocks of 16, not a
multiple of 64), ffn 176 (11 blocks), 3 heads of head_dim 48 sharing 1 kv head (GQA 3:1),
vocab 300, ctx 64, untied, sub-LN, int8 activations.
oddf: the odd dimensions with float activations, tied, no sub-LN, ungated MLP.
smallctx: base with ctx 24 (chat reset test).
falcon: gqa dimensions (untied head left tied, no sub-LN) with tokenizer kind 2 (Falcon pre-tokeniser,
byte-level BPE, added tokens <|im_start|> <|im_end|> <|end|>); used by the tokenizer tests.
instruct: the falcon variant (but untied int8 head, so the reply is not just the last token) as an instruct model (H_CHAT 1, stop id <|im_end|> = V-2, eos 2,
template '<|im_start|>user\\n' / '<|im_end|>\\n<|im_start|>assistant\\n' / '\\n'); instructsmall: ctx 48
(instruct chat reset test).
llama: conventional model like TinyLlama: 2 layers, hidden 64, ffn 128, GQA 4/2, head_dim 16,
vocab 300, ctx 128, untied, no sub-LN, gated, float activations (act_bits 0), INT8 layer tensors
with per-row scales (stride = cols rounded up to 64), INT8 embedding/head, SentencePiece with
bos 1. llamaodd: the odd dimensions (hidden 80, ffn 176, 3 heads of 48, 1 kv head: cols % 16 == 0
but not % 64) with INT8 layers. llamainst: llama as a zephyr-style instruct model (H_CHAT 1,
stop id = eos 2, template '<|user|>\\n' / '</s>\\n<|assistant|>\\n' / '\\n', system turn
'<|system|>\\n' / '</s>\\n').
qwen2: Qwen2-like: 2 layers, hidden 64, ffn 128, GQA 4/2, head_dim 16, vocab 300, ctx 128, untied, no
sub-LN, gated, float activations, INT8 layer tensors, q/k/v biases (FLAG_QKVBIAS), tokenizer kind 3
(Qwen pre-tokeniser, added tokens <|im_start|> <|im_end|> <|fim_prefix|>), no bos, eos 2.
qwen3: Qwen3-like: 6 heads of head_dim 16 (q dim 96 != hidden 64), 2 kv heads, tied, per-head q/k RMSNorm
(FLAG_QKNORM), no biases, otherwise as qwen2.
qwen2i4 / llamai4 (FLAG_QACT, FEAT-002): INT4 group-64 layer tensors with int8 group-64 quantised
activations, float activations otherwise (act_bits 0). qwen2i4: Qwen2-like (q/k/v biases, tokenizer kind 3),
hidden 128, ffn 192, 4 heads of 32, 2 kv heads, untied INT4 head with group 64 (the sdot head path).
llamai4: hidden 64, ffn 128, tied INT4 embedding/head with group 32 (the float head path), no sub-LN.
fim (FEAT-004): qwen2 (vocab 320) plus chat kind 2 (FIM-capable base model): template strings <|fim_prefix|>,
<|fim_suffix|>, <|fim_middle|>, six added tokens at the end of the vocabulary (fim_prefix V-6, fim_suffix V-5,
fim_middle V-4, then <|endoftext|> V-3 = H_STOP, <|im_start|> V-2, <|im_end|> V-1), H_STOPMIN1 = V-2 (ids >= V-3
end a completion), name "coder".
i4bad: FLAG_QACT with hidden 80 (not a multiple of 64): the engine must reject it (ENGINE FAIL 1).
bigctx: base with ctx 16384 (engine ctx clamp test: loaded just below RAM_END the int8 KV cache
for 16384 tokens does not fit in the heap)."""
import argparse, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf

VARIANTS = ("base", "gqa", "gqa4", "untied", "nosubln", "odd", "oddf", "smallctx", "bigctx", "int4", "int4odd", "falcon", "instruct", "instructsmall",
            "llama", "llamaodd", "llamainst", "qwen2", "qwen3", "qwen2i4", "llamai4", "i4bad", "fim")


SP_PIECES = ["\u2581", "\u2581t", "\u2581th", "\u2581the", "th", "the", "he", "\u2581a", "a", "t", "h",
             "e", "\u2581s", "s", "\u2581in", "in", "ing", "i", "n", "g", "\u2581i", "\u2581is", "is",
             "\u2581o", "o", "\u2581of", "of", "f", "\u2581w", "w", "r", "l", "d", "\u2581world",
             "\u2581wor", "orl", "ld", "or", "rl", "\u2581h", "\u2581he"]
BPE_MERGES = ["\u0120 t", "h e", "\u0120t he", "i n", "in g", "\u0120 a", "a n", "an d", "\u0120a nd",
              "\u0120 w", "o r", "l d", "w or", "\u0120 th", "\u0120th e", "\u0120 s", "\u0120 i",
              "\u0120i n", "\u0120in g", "\u0120 o", "\u0120o f", "\u0120 of", "e r", "t h", "\u0120 h"]
# kind 2: the kind-1 merges plus merges across digits, punctuation and spaces, which the Falcon
# pre-tokeniser must never apply (digits are single pieces, punctuation runs are separate pieces).
FALCON_MERGES = BPE_MERGES + ["1 2", "12 3", "3 4", ". .", ".. .", ", \u0120", "\u0120 \u0120", "\u010a \u010a",
                              "t .", "e ,", "\u0120 1", "! !", "- -", "' s", "s ."]
def tiny_vocab(V, kind, fim=False):
    """Synthetic tokenizer blob. kind 0 (SentencePiece): <unk> <s> </s>, 256 <0xNN> byte
    tokens, SP_PIECES with descending scores, filler pieces; no merges. kind 1 (byte-level
    BPE): 256 GPT-2 byte characters, one token per merge, filler, then the added tokens
    '  ' and '   ' (type user-defined) and a control token."""
    if kind == 0:
        toks = [b"<unk>", b"<s>", b"</s>"] + [b"<0x%02X>" % i for i in range(256)]
        ty = [mf.TOK_UNKNOWN, mf.TOK_CONTROL, mf.TOK_CONTROL] + [mf.TOK_BYTE] * 256
        sc = [0.0] * 259
        for i, pc in enumerate(SP_PIECES):
            toks.append(pc.encode())
            ty.append(mf.TOK_NORMAL)
            sc.append(-float(i) - 1.0)
        while len(toks) < V:
            toks.append(b"zz%d" % len(toks))
            ty.append(mf.TOK_NORMAL)
            sc.append(-100.0)
        return mf.tok_blob(toks, sc, ty, [], kind=0, added=[0, 1, 2])
    cm = mf.gpt2_byte_chars()
    toks = [cm[b].encode() for b in range(256)]
    merges = [m.encode() for m in (FALCON_MERGES if kind in (2, 3) else BPE_MERGES)]
    for m in merges:
        toks.append(m.replace(b" ", b""))
    ty = [mf.TOK_NORMAL] * len(toks)
    while len(toks) < V - (6 if fim else 3):
        toks.append(b"zz%d" % len(toks))
        ty.append(mf.TOK_NORMAL)
    if fim:
        toks += [b"<|fim_prefix|>", b"<|fim_suffix|>", b"<|fim_middle|>", b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>"]
        ty += [mf.TOK_USER] * 3 + [mf.TOK_CONTROL] * 3
        return mf.tok_blob(toks, [0.0] * V, ty, merges, kind=kind, added=list(range(V - 6, V)))
    if kind == 3:
        toks += [b"<|im_start|>", b"<|im_end|>", b"<|fim_prefix|>"]
        ty += [mf.TOK_CONTROL, mf.TOK_CONTROL, mf.TOK_USER]   # as Qwen: fim tokens are not special
    elif kind == 2:
        toks += [b"<|im_start|>", b"<|im_end|>", b"<|end|>"]
        ty += [mf.TOK_CONTROL] * 3
    else:
        toks += [b"  ", b"   ", b"<|end|>"]
        ty += [mf.TOK_USER, mf.TOK_USER, mf.TOK_CONTROL]
    return mf.tok_blob(toks, [0.0] * V, ty, merges, kind=kind, added=[V - 3, V - 2, V - 1])
def make(variant="base", seed=1):
    rng = np.random.default_rng(seed)
    conv = variant in ("llama", "llamaodd", "llamainst")
    qw = variant in ("qwen2", "qwen3", "qwen2i4", "fim")
    i4l = variant in ("qwen2i4", "llamai4", "i4bad")
    if variant in ("odd", "oddf", "llamaodd"):
        L, H, F, NH, NKV, HD, V, CTX = 3, 80, 176, 3, 1, 48, 300, 64
    elif variant == "qwen2i4":
        L, H, F, NH, NKV, HD, V, CTX = 2, 128, 192, 4, 2, 32, 300, 128
    elif variant == "llamai4":
        L, H, F, NH, NKV, HD, V, CTX = 2, 64, 128, 4, 2, 16, 300, 128
    elif variant == "i4bad":
        L, H, F, NH, NKV, HD, V, CTX = 1, 80, 192, 2, 1, 40, 300, 128
    elif variant == "qwen3":     # q dim 96 != hidden 64
        L, H, F, NH, NKV, HD, V, CTX = 2, 64, 128, 6, 2, 16, 300, 128
    elif variant == "int4":      # untied GQA, INT4 embedding and head, group 16 (4 groups)
        L, H, F, NH, NKV, HD, V, CTX = 2, 64, 128, 4, 2, 16, 300, 128
    elif variant == "gqa4":      # 16 heads on 2 kv heads (8:1): attn4 runs 4 heads of one kv head together
        L, H, F, NH, NKV, HD, V, CTX = 2, 128, 128, 16, 2, 16, 300, 128
    elif variant == "int4odd":   # tied INT4 embedding/head, hidden 96 group 32 (3 groups), HD 24
        L, H, F, NH, NKV, HD, V, CTX = 2, 96, 144, 4, 2, 24, 300, 128
    else:
        L, H, F, NH, HD, V, CTX = 2, 64, 128, 4, 16, 320 if variant == "fim" else 300, 128
        NKV = 2 if variant in ("gqa", "falcon", "instruct", "instructsmall", "llama", "llamainst", "qwen2", "fim") else 4
        if variant == "smallctx":
            CTX = 24
        if variant == "instructsmall":
            CTX = 48
        if variant == "bigctx":
            CTX = 16384
    flags = 0 if variant == "oddf" else mf.FLAG_GATED
    if variant in ("qwen2", "qwen2i4", "fim"):
        flags |= mf.FLAG_QKVBIAS
    if i4l:
        flags |= mf.FLAG_QACT
    if variant == "qwen3":
        flags |= mf.FLAG_QKNORM
    if variant not in ("untied", "odd", "int4", "instruct", "instructsmall", "qwen2", "qwen2i4", "fim") and not conv:
        flags |= mf.FLAG_TIED
    inst = variant in ("instruct", "instructsmall")
    if variant not in ("nosubln", "oddf", "int4", "int4odd", "falcon") and not inst and not conv and not qw and not i4l:
        flags |= mf.FLAG_SUBLN
    fp = variant in ("nosubln", "oddf", "falcon") or inst or conv or qw or i4l
    cfg = dict(n_layers=L, hidden=H, ffn=F, n_heads=NH, n_kv_heads=NKV, head_dim=HD, vocab=V,
               ctx_len=CTX, rope_theta=10000.0, norm_eps=1e-5, flags=flags,
               act_bits=0 if fp else 8, act_kind=0,
               tok_kind=3 if qw else 2 if variant == "falcon" or inst else 0 if conv else 1 if fp else 0,
               bos=-1 if fp and not conv else 1, eos=2, unk=0)
    if variant == "fim":
        cfg["stop_min1"] = V - 2
        cfg["name"] = "coder"
    w = mf.Writer(cfg)
    if variant == "fim":
        w.chat = dict(kind=2, stop=V - 3, strings=[b"<|fim_prefix|>", b"<|fim_suffix|>", b"<|fim_middle|>"])
    if inst:
        w.chat = dict(kind=1, stop=V - 2,
                      strings=[b"<|im_start|>user\n", b"<|im_end|>\n<|im_start|>assistant\n", b"\n",
                               b"<|im_start|>system\n", b"<|im_end|>\n", b"be brief."])

    if variant == "llamainst":
        w.chat = dict(kind=1, stop=2,
                      strings=[b"<|user|>\n", b"</s>\n<|assistant|>\n", b"\n",
                               b"<|system|>\n", b"</s>\n", b"be brief."])
    def tern(r, c):
        return rng.choice([-1, 0, 1], size=(r, c), p=[0.33, 0.34, 0.33]).astype(np.int8)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    def int8(r, c):
        return (rng.integers(-127, 128, size=(r, c)).astype(np.int8),
                (0.01 + 0.01 * rng.random(r)).astype(np.float32))
    def int4(r, c, g):
        return (rng.integers(-7, 8, size=(r, c)).astype(np.int8),
                (0.01 + 0.01 * rng.random((r, (c + g - 1) // g))).astype(np.float32))
    def mat(l, role, r, c):
        if i4l:
            q, sc = int4(r, c, 64)
            w.add_int4(l, role, q, sc, 64)
        elif conv or qw:
            q = rng.integers(-127, 128, size=(r, c)).astype(np.int8)
            w.add_int8(l, role, q, (0.001 + 0.002 * rng.random(r)).astype(np.float32))
        else:
            w.add_ternary(l, role, tern(r, c), 0.02 + 0.01 * rng.random())
    if variant in ("int4", "int4odd") or i4l:
        g = {"int4": 16, "int4odd": 32, "qwen2i4": 64, "llamai4": 32, "i4bad": 16}[variant]
        q, s = int4(V, H, g)
        w.add_int4(mf.GLOBAL, mf.R_EMBD, q, s, g)
        if not flags & mf.FLAG_TIED:
            q, s = int4(V, H, g)
            w.add_int4(mf.GLOBAL, mf.R_OUTPUT, q, s, g)
    else:
        q, s = int8(V, H)
        w.add_int8(mf.GLOBAL, mf.R_EMBD, q, s)
        if not flags & mf.FLAG_TIED:
            q, s = int8(V, H)
            w.add_int8(mf.GLOBAL, mf.R_OUTPUT, q, s)
    w.add_f32(mf.GLOBAL, mf.R_FNORM, norm(H))
    qd, kvd = NH * HD, NKV * HD
    for l in range(L):
        w.add_f32(l, mf.R_ANORM, norm(H))
        mat(l, mf.R_Q, qd, H)
        mat(l, mf.R_K, kvd, H)
        mat(l, mf.R_V, kvd, H)
        if flags & mf.FLAG_QKVBIAS:
            w.add_f32(l, mf.R_QBIAS, 0.5 * rng.standard_normal(qd))
            w.add_f32(l, mf.R_KBIAS, 0.5 * rng.standard_normal(kvd))
            w.add_f32(l, mf.R_VBIAS, 0.5 * rng.standard_normal(kvd))
        if flags & mf.FLAG_QKNORM:
            w.add_f32(l, mf.R_QNORM, norm(HD))
            w.add_f32(l, mf.R_KNORM, norm(HD))
        if flags & mf.FLAG_SUBLN:
            w.add_f32(l, mf.R_ASUBNORM, norm(qd))
        mat(l, mf.R_O, H, qd)
        w.add_f32(l, mf.R_FFNNORM, norm(H))
        if flags & mf.FLAG_GATED:
            mat(l, mf.R_GATE, F, H)
        mat(l, mf.R_UP, F, H)
        if flags & mf.FLAG_SUBLN:
            w.add_f32(l, mf.R_FSUBNORM, norm(F))
        mat(l, mf.R_DOWN, H, F)
    w.tok = tiny_vocab(V, cfg["tok_kind"], variant == "fim")
    w.rope = mf.rope_table(CTX, HD, 10000.0)
    return w.build()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--variant", default="base", choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all")
    ap.add_argument("--pad-mib", type=int, default=0,
                    help="zero tail up to N MiB inside H_TOTAL (a multiple of 64), so the file splits into 2 MiB pieces")
    a = ap.parse_args()
    def padded(b):
        if not a.pad_mib:
            return b
        n = a.pad_mib << 20
        if len(b) > n:
            sys.exit("gen_tiny_model.py: model is %d bytes, larger than --pad-mib %d" % (len(b), a.pad_mib))
        b = bytearray(b) + bytes(n - len(b))
        struct.pack_into("<Q", b, 16, len(b))       # H_TOTAL
        return bytes(b)
    if a.all:
        os.makedirs(a.all, exist_ok=True)
        for v in VARIANTS:
            open(f"{a.all}/tiny-{v}.bin", "wb").write(padded(make(v, a.seed)))
    else:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "wb").write(padded(make(a.variant, a.seed)))
