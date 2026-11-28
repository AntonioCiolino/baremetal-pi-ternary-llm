#!/usr/bin/env python3
"""Host-only numpy fp32 reference of the engine math, reading our v2 model file.
  ref_engine.py MODEL.bin --tokens 1 2 3 [--n 8]
Prints the last-position logits summary and the greedy continuation. Rules (docs/model-notes.md):
 - RMSNorm: w * x * rsqrt(mean(x^2) + eps), fp32.
 - act_bits 8: per-token absmax, s = 127/amax (1 if amax == 0), xq = clip(round_half_away(x*s),
   -128, 127) (llama.cpp quantize_row_i8_s / FCVTAS); out = int32(Wq . xq) * (scale / s).
   act_bits 0: float activations, out = scale * (Wq . x).
 - sub-LN norms before o_proj and down_proj when flag bit1; gated MLP silu(gate)*up (bit2).
 - RoPE NEOX split halves from the file's cos/sin table (or computed if absent).
 - int8 embedding/head: row * per-row f32 scale. Tied head reuses the embedding.
 - Attention scores / sqrt(head_dim), softmax in fp32, GQA by head grouping."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf


class Model:
    def __init__(self, buf):
        self.buf = buf
        self.cfg, self.t = mf.read_model(buf)
        c = self.cfg
        if c["rope_size"]:
            r = np.frombuffer(buf, np.float32, c["rope_size"] // 4, c["rope_off"])
            half = c["ctx_len"] * (c["head_dim"] // 2)
            self.cos = r[:half].reshape(c["ctx_len"], -1)
            self.sin = r[half:].reshape(c["ctx_len"], -1)
        else:
            r = np.frombuffer(mf.rope_table(c["ctx_len"], c["head_dim"], c["rope_theta"]), np.float32)
            half = c["ctx_len"] * (c["head_dim"] // 2)
            self.cos, self.sin = r[:half].reshape(c["ctx_len"], -1), r[half:].reshape(c["ctx_len"], -1)
        self.cache = {}

    def f32(self, layer, role):
        e = self.t[(layer, role)]
        return np.frombuffer(self.buf, np.float32, e["cols"], e["off"])

    def i8rows(self, layer, role):
        e = self.t[(layer, role)]
        q = np.frombuffer(self.buf, np.int8, e["rows"] * e["stride"], e["off"]).reshape(e["rows"], e["stride"])
        s = np.frombuffer(self.buf, np.float32, e["rows"], e["roff"])
        return q[:, :e["cols"]], s

    def tern(self, layer, role):
        k = (layer, role)
        if k not in self.cache:
            e = self.t[k]
            w = mf.unpack_ternary(self.buf[e["off"]:e["off"] + e["rows"] * e["stride"]],
                                  e["rows"], e["cols"], e["stride"])
            self.cache[k] = (w.astype(np.int32), np.float32(e["scale"]))
        return self.cache[k]


def rms(x, w, eps):
    ms = np.float32(np.mean(x * x, dtype=np.float32))
    return (w * (x * np.float32(1.0 / np.sqrt(ms + np.float32(eps))))).astype(np.float32)


def rha(x):  # round half away from zero
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def bitlinear(m, layer, role, x):
    w, scale = m.tern(layer, role)
    if m.cfg["act_bits"] == 8:
        amax = np.float32(np.max(np.abs(x)))
        s = np.float32(127.0) / amax if amax > 0 else np.float32(1.0)
        xq = np.clip(rha(x * s), -128, 127).astype(np.int32)
        return (w @ xq).astype(np.float32) * (scale / s)
    return (w.astype(np.float32) @ x) * scale


def silu(x):
    return x / (np.float32(1.0) + np.exp(-x))


def forward(m, tokens, n_gen):
    c = m.cfg
    L, HD, NH, NKV = c["n_layers"], c["head_dim"], c["n_heads"], c["n_kv_heads"]
    grp = NH // NKV
    eps = c["norm_eps"]
    eq, es = m.i8rows(mf.GLOBAL, mf.R_EMBD)
    hq, hs = (eq, es) if c["flags"] & mf.FLAG_TIED else m.i8rows(mf.GLOBAL, mf.R_OUTPUT)
    fnorm = m.f32(mf.GLOBAL, mf.R_FNORM)
    K = [[] for _ in range(L)]
    V = [[] for _ in range(L)]
    out, logits = [], None
    seq = list(tokens)
    pos = 0
    while True:
        tok = seq[pos]
        x = eq[tok].astype(np.float32) * es[tok]
        for l in range(L):
            n = rms(x, m.f32(l, mf.R_ANORM), eps)
            q = bitlinear(m, l, mf.R_Q, n).reshape(NH, HD)
            k = bitlinear(m, l, mf.R_K, n).reshape(NKV, HD)
            v = bitlinear(m, l, mf.R_V, n).reshape(NKV, HD)
            cs, sn = m.cos[pos], m.sin[pos]
            h2 = HD // 2

            def rope(a):
                a1, a2 = a[:, :h2], a[:, h2:]
                return np.concatenate([a1 * cs - a2 * sn, a2 * cs + a1 * sn], 1).astype(np.float32)
            q, k = rope(q), rope(k)
            K[l].append(k)
            V[l].append(v)
            Ks, Vs = np.stack(K[l]), np.stack(V[l])  # (T, NKV, HD)
            att = np.zeros((NH, HD), np.float32)
            for h in range(NH):
                sc = (Ks[:, h // grp] @ q[h]) / np.float32(np.sqrt(HD))
                sc = np.exp(sc - sc.max())
                att[h] = (sc / sc.sum()) @ Vs[:, h // grp]
            a = att.reshape(-1)
            if c["flags"] & mf.FLAG_SUBLN:
                a = rms(a, m.f32(l, mf.R_ASUBNORM), eps)
            x = x + bitlinear(m, l, mf.R_O, a)
            n = rms(x, m.f32(l, mf.R_FFNNORM), eps)
            up = bitlinear(m, l, mf.R_UP, n)
            if c["flags"] & mf.FLAG_GATED:
                up = silu(bitlinear(m, l, mf.R_GATE, n)) * up
            else:
                up = silu(up)
            if c["flags"] & mf.FLAG_SUBLN:
                up = rms(up, m.f32(l, mf.R_FSUBNORM), eps)
            x = x + bitlinear(m, l, mf.R_DOWN, up)
        pos += 1
        if pos < len(seq):
            continue
        logits = (hq.astype(np.float32) @ rms(x, fnorm, eps)) * hs
        if len(out) >= n_gen:
            return logits, out
        nxt = int(np.argmax(logits))
        out.append(nxt)
        seq.append(nxt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    m = Model(open(a.model, "rb").read())
    logits, out = forward(m, a.tokens, a.n)
    top = np.argsort(-logits)[:5]
    print("logits(after last generated token) top5:", [(int(i), float(f"{logits[i]:.6g}")) for i in top])
    print("greedy:", out)
