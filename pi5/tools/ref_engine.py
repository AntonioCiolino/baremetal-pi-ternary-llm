#!/usr/bin/env python3
"""Host-only numpy fp32 reference of the engine math, reading our v2 model file.
  ref_engine.py MODEL.bin --tokens 1 2 3 [--n 8]
Prints the last-position logits summary and the greedy continuation. Rules (docs/model-notes.md):
 - RMSNorm: w * x * rsqrt(mean(x^2) + eps), fp32.
 - act_bits 8: per-token absmax, s = 127/amax (1 if amax == 0), xq = clip(round_half_away(x*s),
   -128, 127) (llama.cpp quantize_row_i8_s / FCVTAS); out = int32(Wq . xq) * (scale / s).
   act_bits 0: float activations, out = scale * (Wq . x).
 - sub-LN norms before o_proj and down_proj when flag bit1; gated MLP silu(gate)*up (bit2).
 - flag bit3 (Qwen2): f32 biases added to the q/k/v projections; bit4 (Qwen3): per-head RMSNorm
   of q and k (weight length head_dim, same eps) before RoPE.
 - RoPE NEOX split halves from the file's cos/sin table (or computed if absent).
 - INT8 layer tensors (act_bits 0, conventional models): out = row_scale * (w_int8 . x), float
   activations, no activation quantisation.
 - FLAG_QACT (4-bit layers, act_bits 0): INT4 group-64 weights x int8 group-64 quantised activations,
   quant_g64 / i4_dot_g64 below (the integer sdot lane sums and the fixed float accumulation order of
   src/dotprod.S); the INT4 head uses it too when its group is 64.
 - int8 embedding/head: row * per-row f32 scale. Tied head reuses the embedding.
   int4 embedding/head (TT_INT4): row = nibble code * f32 scale of its group (group along the row).
 - Attention scores / sqrt(head_dim), softmax in fp32, GQA by head grouping.
 - KV cache (kv_bits 8, the engine's format): K after RoPE and V quantised per token and
   per kv head, s = 127/max(absmax, 1e-5), round half away, clamp; score =
   (q . k_int8) / s_k / sqrt(head_dim), out = sum_t (p_t / s_v) * v_int8 (src/engine.S).
   kv_bits 0 keeps them in fp32."""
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

    def i4rows(self, layer, role):
        """INT4 tensor -> (codes int8 (rows, cols), scales f32 (rows, ngroups), group)."""
        e = self.t[(layer, role)]
        ng = (e["cols"] + e["group"] - 1) // e["group"]
        q = mf.unpack_int4(self.buf[e["off"]:e["off"] + e["rows"] * e["stride"]], e["rows"], e["cols"], e["stride"])
        s = np.frombuffer(self.buf, np.float32, e["rows"] * ng, e["roff"]).reshape(e["rows"], ng)
        return q, s, e["group"]
    def i4row(self, layer, role, i):
        """One dequantised row (f32)."""
        q, s, g = self._i4(layer, role)
        return (q[i].astype(np.float32) * np.repeat(s[i], g)[:q.shape[1]]).astype(np.float32)
    def _i4(self, layer, role):
        k = ("i4", layer, role)
        if os.environ.get("REF_I4_NOCACHE"):    # large models: unpack per use, the cache would be 1 byte per weight
            return self.i4rows(layer, role)
        if k not in self.cache:
            self.cache[k] = self.i4rows(layer, role)
        return self.cache[k]
    def head_matrix(self, layer, role):
        """Dequantised f32 (rows, cols) matrix for an INT4 tensor (cached)."""
        k = ("i4m", layer, role)
        if k not in self.cache:
            q, s, g = self._i4(layer, role)
            self.cache[k] = (q.astype(np.float32) * np.repeat(s, g, axis=1)[:, :q.shape[1]]).astype(np.float32)
        return self.cache[k]
    def i8mat(self, layer, role):
        """INT8 layer tensor (act_bits 0 models): (int8 codes as f32 (rows, cols), row scales)."""
        k = ("i8m", layer, role)
        if k not in self.cache:
            q, sc = self.i8rows(layer, role)
            self.cache[k] = (q.astype(np.float32), sc)
        return self.cache[k]
    def tern(self, layer, role):
        k = (layer, role)
        if k not in self.cache:
            e = self.t[k]
            w = mf.unpack_ternary(self.buf[e["off"]:e["off"] + e["rows"] * e["stride"]],
                                  e["rows"], e["cols"], e["stride"])
            self.cache[k] = (w, np.float32(e["scale"]))  # int8 codes
        return self.cache[k]


def rms(x, w, eps):
    ms = np.float32(np.mean(x * x, dtype=np.float32))
    return (w * (x * np.float32(1.0 / np.sqrt(ms + np.float32(eps))))).astype(np.float32)


def rha(x):  # round half away from zero
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def quant_g64(x):
    """FLAG_QACT activation quantiser (src/dotprod.S quantize_act_g64): per group of 64,
    amax = max(max|x|, 1e-20), inv = 127/amax, q = clip(rint(x * inv), -128, 127) (round half even),
    scale = amax/127. Returns (q int32 (ng, 64), scales f32 (ng,))."""
    x = np.asarray(x, np.float32)
    g = x.reshape(-1, 64)
    amax = np.maximum(np.max(np.abs(g), 1), np.float32(1e-20)).astype(np.float32)
    inv = (np.float32(127.0) / amax).astype(np.float32)
    y = (g * inv[:, None]).astype(np.float32)
    q = np.clip(np.rint(y), -128, 127).astype(np.int32)
    return q, (amax / np.float32(127.0)).astype(np.float32)
def i4_dot_g64(codes, wsc, q, asc, rows_per=2048):
    """Rows of INT4 codes (R, ng*64, int8) with group scales wsc (R, ng) against a quantised vector
    (q (ng, 64), asc (ng,)), in the exact order of i4_dot_g64: lane j of an int32x4 sums, over the two
    32-element chunks of a group, 8 consecutive elements; per group acc[j] += f32(lane) * f32(as * ws)
    (separate multiply and add); result (acc0 + acc1) + (acc2 + acc3). Returns f32 (R,)."""
    R, ng = wsc.shape
    out = np.empty(R, np.float32)
    Q = q.reshape(1, ng, 2, 4, 8)
    for r0 in range(0, R, rows_per):
        r1 = min(R, r0 + rows_per)
        W = codes[r0:r1].reshape(r1 - r0, ng, 2, 4, 8).astype(np.int32)
        isum = (W * Q).sum(axis=(2, 4), dtype=np.int32)             # (r, ng, 4)
        t = (asc[None, :] * wsc[r0:r1]).astype(np.float32)          # (r, ng)
        acc = np.zeros((r1 - r0, 4), np.float32)
        for g in range(ng):
            p = (isum[:, g, :].astype(np.float32) * t[:, g, None]).astype(np.float32)
            acc = (acc + p).astype(np.float32)
        out[r0:r1] = ((acc[:, 0] + acc[:, 1]).astype(np.float32) + (acc[:, 2] + acc[:, 3]).astype(np.float32)).astype(np.float32)
    return out
def bitlinear(m, layer, role, x):
    if m.t[(layer, role)]["type"] == mf.TT_INT4:
        assert m.cfg["flags"] & mf.FLAG_QACT and m.cfg["act_bits"] == 0, "INT4 layer tensors need FLAG_QACT"
        codes, wsc, g = m._i4(layer, role)
        assert g == 64 and codes.shape[1] % 64 == 0
        q, asc = quant_g64(x)
        return i4_dot_g64(codes, wsc, q, asc)
    if m.t[(layer, role)]["type"] == mf.TT_INT8:
        assert m.cfg["act_bits"] == 0, "INT8 layer tensors need float activations"
        q, rs = m.i8mat(layer, role)
        return ((q @ x) * rs).astype(np.float32)  # engine: rscale[r] * sum_i w[r,i] * x[i]
    w, scale = m.tern(layer, role)
    if m.cfg["act_bits"] == 8:
        amax = np.float32(np.max(np.abs(x)))
        s = np.float32(127.0) / amax if amax > 0 else np.float32(1.0)
        xq = np.clip(rha(x * s), -128, 127).astype(np.float32)
        # float32 sums of int8 products are exact below 2^24 (|sum| <= 9216 * 128 here)
        return (w.astype(np.float32) @ xq).astype(np.float32) * (scale / s)
    return (w.astype(np.float32) @ x) * scale


def silu(x):
    return x / (np.float32(1.0) + np.exp(-x))


def kv_quant(a):
    """a (NKV, HD) -> int8 codes as float32, scale (NKV,) as the engine's quantize_act."""
    amax = np.maximum(np.max(np.abs(a), 1), np.float32(1e-5)).astype(np.float32)
    s = (np.float32(127.0) / amax).astype(np.float32)
    q = np.clip(rha((a * s[:, None]).astype(np.float32)), -128, 127).astype(np.float32)
    return q, s
class Session:
    """Incremental forward pass: step(token) appends one position to the KV caches and returns
    the final hidden state; logits(x) applies the final norm and the head. forward() below is
    the whole-sequence wrapper with the original signature."""
    def __init__(self, m, kv_bits=8, hook=None):
        self.m, self.kv_bits, self.hook = m, kv_bits, hook
        c = m.cfg
        self.K = [[] for _ in range(c["n_layers"])]
        self.V = [[] for _ in range(c["n_layers"])]
        self.pos = 0
        self.i4 = {r: m.t[(mf.GLOBAL, r)]["type"] == mf.TT_INT4
                   for r in (mf.R_EMBD, mf.R_OUTPUT) if (mf.GLOBAL, r) in m.t}
    def embed(self, tok):
        m = self.m
        if self.i4[mf.R_EMBD]:
            return m.i4row(mf.GLOBAL, mf.R_EMBD, tok)
        eq, es = m.i8rows(mf.GLOBAL, mf.R_EMBD)
        return eq[tok].astype(np.float32) * es[tok]
    def step(self, tok):
        m, c, kv_bits, K, V = self.m, self.m.cfg, self.kv_bits, self.K, self.V
        L, HD, NH, NKV = c["n_layers"], c["head_dim"], c["n_heads"], c["n_kv_heads"]
        grp = NH // NKV
        eps = c["norm_eps"]
        pos = self.pos
        x = self.embed(tok)
        for l in range(L):
            n = rms(x, m.f32(l, mf.R_ANORM), eps)
            q = bitlinear(m, l, mf.R_Q, n).reshape(NH, HD)
            k = bitlinear(m, l, mf.R_K, n).reshape(NKV, HD)
            v = bitlinear(m, l, mf.R_V, n).reshape(NKV, HD)
            if c["flags"] & mf.FLAG_QKVBIAS:   # Qwen2: float add after the projection
                q = (q + m.f32(l, mf.R_QBIAS).reshape(NH, HD)).astype(np.float32)
                k = (k + m.f32(l, mf.R_KBIAS).reshape(NKV, HD)).astype(np.float32)
                v = (v + m.f32(l, mf.R_VBIAS).reshape(NKV, HD)).astype(np.float32)
            if c["flags"] & mf.FLAG_QKNORM:    # Qwen3: per-head RMSNorm before RoPE
                qw, kw = m.f32(l, mf.R_QNORM), m.f32(l, mf.R_KNORM)
                q = np.stack([rms(h_, qw, eps) for h_ in q])
                k = np.stack([rms(h_, kw, eps) for h_ in k])
            cs, sn = m.cos[pos], m.sin[pos]
            h2 = HD // 2
            def rope(a):
                a1, a2 = a[:, :h2], a[:, h2:]
                return np.concatenate([a1 * cs - a2 * sn, a2 * cs + a1 * sn], 1).astype(np.float32)
            q, k = rope(q), rope(k)
            sq = np.float32(np.sqrt(HD))
            att = np.zeros((NH, HD), np.float32)
            if kv_bits == 8:
                K[l].append(kv_quant(k))
                V[l].append(kv_quant(v))
                Kq = np.stack([e[0] for e in K[l]]); Ksc = np.stack([e[1] for e in K[l]])
                Vq = np.stack([e[0] for e in V[l]]); Vsc = np.stack([e[1] for e in V[l]])
                for h in range(NH):
                    g = h // grp
                    sc = ((Kq[:, g] @ q[h]) / Ksc[:, g] / sq).astype(np.float32)
                    sc = np.exp(sc - sc.max())
                    p = (sc / sc.sum()).astype(np.float32)
                    att[h] = (p / Vsc[:, g]) @ Vq[:, g]
            else:
                K[l].append(k)
                V[l].append(v)
                Ks, Vs = np.stack(K[l]), np.stack(V[l])  # (T, NKV, HD)
                for h in range(NH):
                    sc = (Ks[:, h // grp] @ q[h]) / sq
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
            if self.hook:
                self.hook(l, pos, x)
        self.pos += 1
        return x
    def logits(self, x):
        m, c = self.m, self.m.cfg
        h = rms(x, m.f32(mf.GLOBAL, mf.R_FNORM), c["norm_eps"])
        role = mf.R_EMBD if c["flags"] & mf.FLAG_TIED else mf.R_OUTPUT
        if m.t[(mf.GLOBAL, role)]["type"] == mf.TT_INT4:
            if c["flags"] & mf.FLAG_QACT:       # engine E_HQ: group 64 head and hidden % 64 == 0
                codes, wsc, g = m._i4(mf.GLOBAL, role)
                if g == 64 and codes.shape[1] % 64 == 0:
                    q, asc = quant_g64(h)
                    return i4_dot_g64(codes, wsc, q, asc)
            return (m.head_matrix(mf.GLOBAL, role) @ h).astype(np.float32)
        hq, hs = m.i8rows(mf.GLOBAL, role)
        return (hq.astype(np.float32) @ h) * hs
    def feed(self, tokens):
        """Feed tokens, return the logits after the last one."""
        for t in tokens:
            x = self.step(t)
        return self.logits(x)
def forward(m, tokens, n_gen, kv_bits=8, hook=None):
    ss = Session(m, kv_bits, hook)
    logits = ss.feed(tokens)
    out = []
    while len(out) < n_gen:
        nxt = int(np.argmax(logits))
        out.append(nxt)
        logits = ss.feed([nxt])
    return logits, out
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--kvq", type=int, default=8, choices=(0, 8), help="KV cache bits (8 = engine)")
    a = ap.parse_args()
    m = Model(open(a.model, "rb").read())
    logits, out = forward(m, a.tokens, a.n, a.kvq)
    top = np.argsort(-logits)[:5]
    print("logits(after last generated token) top5:", [(int(i), float(f"{logits[i]:.6g}")) for i in top])
    print("greedy:", out)
