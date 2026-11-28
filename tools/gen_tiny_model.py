#!/usr/bin/env python3
"""Host-only: write small random models in the v2 format (not committed, tests generate them
into build/).
  gen_tiny_model.py OUT.bin [--variant base|gqa|untied|nosubln] [--seed N]
  gen_tiny_model.py --all DIR      writes tiny-<variant>.bin for every variant
base: 2 layers, hidden 64, ffn 128, 4 heads (MHA), head_dim 16, vocab 300, ctx 128, tied,
sub-LN, gated, int8 activations. gqa: n_kv_heads 2. untied: separate int8 head.
nosubln: no sub-LN norms, float activations (act_bits 0, like TriLM)."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf

VARIANTS = ("base", "gqa", "untied", "nosubln")


def make(variant="base", seed=1):
    rng = np.random.default_rng(seed)
    L, H, F, NH, HD, V, CTX = 2, 64, 128, 4, 16, 300, 128
    NKV = 2 if variant == "gqa" else 4
    flags = mf.FLAG_GATED
    if variant != "untied":
        flags |= mf.FLAG_TIED
    if variant != "nosubln":
        flags |= mf.FLAG_SUBLN
    cfg = dict(n_layers=L, hidden=H, ffn=F, n_heads=NH, n_kv_heads=NKV, head_dim=HD, vocab=V,
               ctx_len=CTX, rope_theta=10000.0, norm_eps=1e-5, flags=flags,
               act_bits=0 if variant == "nosubln" else 8, act_kind=0,
               tok_kind=1 if variant == "nosubln" else 0, bos=1, eos=2, unk=0)
    w = mf.Writer(cfg)

    def tern(r, c):
        return rng.choice([-1, 0, 1], size=(r, c), p=[0.33, 0.34, 0.33]).astype(np.int8)

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    def int8(r, c):
        return (rng.integers(-127, 128, size=(r, c)).astype(np.int8),
                (0.01 + 0.01 * rng.random(r)).astype(np.float32))
    q, s = int8(V, H)
    w.add_int8(mf.GLOBAL, mf.R_EMBD, q, s)
    if not flags & mf.FLAG_TIED:
        q, s = int8(V, H)
        w.add_int8(mf.GLOBAL, mf.R_OUTPUT, q, s)
    w.add_f32(mf.GLOBAL, mf.R_FNORM, norm(H))
    qd, kvd = NH * HD, NKV * HD
    for l in range(L):
        w.add_f32(l, mf.R_ANORM, norm(H))
        w.add_ternary(l, mf.R_Q, tern(qd, H), 0.02 + 0.01 * rng.random())
        w.add_ternary(l, mf.R_K, tern(kvd, H), 0.02 + 0.01 * rng.random())
        w.add_ternary(l, mf.R_V, tern(kvd, H), 0.02 + 0.01 * rng.random())
        if flags & mf.FLAG_SUBLN:
            w.add_f32(l, mf.R_ASUBNORM, norm(qd))
        w.add_ternary(l, mf.R_O, tern(H, qd), 0.02 + 0.01 * rng.random())
        w.add_f32(l, mf.R_FFNNORM, norm(H))
        w.add_ternary(l, mf.R_GATE, tern(F, H), 0.02 + 0.01 * rng.random())
        w.add_ternary(l, mf.R_UP, tern(F, H), 0.02 + 0.01 * rng.random())
        if flags & mf.FLAG_SUBLN:
            w.add_f32(l, mf.R_FSUBNORM, norm(F))
        w.add_ternary(l, mf.R_DOWN, tern(H, F), 0.02 + 0.01 * rng.random())
    toks = [bytes([i]) for i in range(256)] + [b"tok%d" % i for i in range(V - 256)]
    merges = [b"t o", b"to k"]
    w.tok = mf.tok_blob(toks, [0.0] * V, [1] * V, merges)
    w.rope = mf.rope_table(CTX, HD, 10000.0)
    return w.build()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--variant", default="base", choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all")
    a = ap.parse_args()
    if a.all:
        os.makedirs(a.all, exist_ok=True)
        for v in VARIANTS:
            open(f"{a.all}/tiny-{v}.bin", "wb").write(make(v, a.seed))
    else:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "wb").write(make(a.variant, a.seed))
