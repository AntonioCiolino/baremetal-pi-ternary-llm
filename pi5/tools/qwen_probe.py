#!/usr/bin/env python3
"""Host quality probe for the 4-bit packing (FEAT-005, plan Decision 10).

Compares the checkpoint's own weights (bf16 -> fp32) with the same weights after the packer's
INT4 group-64 round trip (tools/modelfile.pack_int4: scale = max|group|/7, round half even) on
a set of code prompts. Activations stay float in both runs, so the difference is the weight
quantisation only (the kernel's int8 activation step is a separate, smaller effect, checked
exactly by ref_engine.py). The model is streamed one layer at a time, so a 7B model fits in
16 GB of RAM.

  python tools/qwen_probe.py HF_DIR [--layers int4g64] [--embed int4g64] [--out REPORT.txt]

Reports per prompt and overall: top-1 agreement of the next-token prediction over all
positions, agreement at the last position, ref top-1 inside the quantised top-5, and the mean
KL(ref || quant) in nats.
"""
import argparse, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf
from pack_model import Shards
from tokenizers import Tokenizer

PROMPTS = [
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "import numpy as np\n\ndef softmax(x):\n    e = np.exp(x - np.max(x))\n    return",
    "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n        self.items.",
    "#include <stdio.h>\n\nint main(void) {\n    int i;\n    for (i = 0; i < 10; i++) {\n        printf(",
    "function debounce(fn, delay) {\n  let timer = null;\n  return function (...args) {\n    clearTimeout(timer);\n    timer =",
    "SELECT name, COUNT(*) AS n\nFROM orders\nWHERE created_at > '2024-01-01'\nGROUP BY",
    "fn main() {\n    let v: Vec<i32> = (1..=10).collect();\n    let s: i32 = v.iter().",
    "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfor i := 0; i < 3; i++ {\n\t\tfmt.",
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right =",
    "import os\nimport sys\n\ndef read_lines(path):\n    with open(path) as f:\n        return [line.rstrip() for line in",
    "public class Main {\n    public static void main(String[] args) {\n        System.out.",
    "<!DOCTYPE html>\n<html>\n<head>\n  <title>Test</title>\n</head>\n<body>\n  <div id=\"app\"></div>\n  <script",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return",
    "const express = require('express');\nconst app = express();\n\napp.get('/', (req, res) => {\n  res.",
    "from dataclasses import dataclass\n\n@dataclass\nclass Point:\n    x: float\n    y: float\n\n    def dist(self, other):\n        return",
    "#!/bin/bash\nfor f in *.txt; do\n  echo \"$f\"\n  wc -l",
    "struct Node {\n    int val;\n    struct Node *next;\n};\n\nvoid push(struct Node **head, int val) {\n    struct Node *n = malloc(",
    "def binary_search(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if a[mid] == x:\n            return mid\n        elif a[mid] < x:\n            lo =",
    "import torch\nimport torch.nn as nn\n\nclass MLP(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.fc = nn.Linear(d, d)\n\n    def forward(self, x):\n        return",
    "CREATE TABLE users (\n    id INTEGER PRIMARY KEY,\n    email TEXT NOT NULL,\n    created_at TIMESTAMP DEFAULT",
]


def deq(m, group):
    """The packer's INT4 round trip as float32 (rows, cols)."""
    out = np.empty_like(m, dtype=np.float32)
    for r0 in range(0, m.shape[0], 4096):
        c = m[r0:r0 + 4096]
        data, stride, sc = mf.pack_int4(c, group)
        q = mf.unpack_int4(data, c.shape[0], c.shape[1], stride).astype(np.float32)
        out[r0:r0 + 4096] = q * np.repeat(sc, group, axis=1)[:, :c.shape[1]]
    return out


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_cs(T, hd, theta):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    e = torch.cat([f, f], -1)
    return e.cos(), e.sin()


def rot(x, c, s):
    h = x.shape[-1] // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], -1) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--layers", default="int4g64", choices=("int4g64", "int8"))
    ap.add_argument("--embed", default="int4g64")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=len(PROMPTS))
    a = ap.parse_args()
    cj = json.load(open(os.path.join(a.hf_dir, "config.json")))
    qwen3 = cj["architectures"] == ["Qwen3ForCausalLM"]
    L, H, NH, NKV = cj["num_hidden_layers"], cj["hidden_size"], cj["num_attention_heads"], cj["num_key_value_heads"]
    HD = cj.get("head_dim", H // NH)
    eps, theta = cj["rms_norm_eps"], cj["rope_theta"]
    f = Shards(a.hf_dir)
    tied = bool(cj.get("tie_word_embeddings", False)) or "lm_head.weight" not in set(f.keys())
    tok = Tokenizer.from_file(os.path.join(a.hf_dir, "tokenizer.json"))
    ids = [torch.tensor(tok.encode(p).ids) for p in PROMPTS[:a.n]]
    print("prompts", len(ids), "tokens", sum(len(i) for i in ids), flush=True)
    g_e = int(a.embed.split("g")[1])
    torch.set_grad_enabled(False)

    def layer_q(m):
        return deq(m, 64) if a.layers == "int4g64" else (np.round(m / (np.abs(m).max(1, keepdims=True) / 127)).clip(-127, 127)
                                                         * (np.abs(m).max(1, keepdims=True) / 127)).astype(np.float32)

    emb = f.get("model.embed_tokens.weight")
    embq = deq(emb, g_e)
    hr = [torch.from_numpy(emb[i.numpy()]) for i in ids]
    hq = [torch.from_numpy(embq[i.numpy()]) for i in ids]
    del emb, embq
    cs = [rope_cs(len(i), HD, theta) for i in ids]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x))

    def block(h, W, cs_):
        t = h.shape[0]
        x = rms(h, W["an"], eps)
        q = x @ W["q"].T
        k = x @ W["k"].T
        v = x @ W["v"].T
        if "qb" in W:
            q, k, v = q + W["qb"], k + W["kb"], v + W["vb"]
        q = q.view(t, NH, HD)
        k = k.view(t, NKV, HD)
        v = v.view(t, NKV, HD)
        if qwen3:
            q, k = rms(q, W["qn"], eps), rms(k, W["kn"], eps)
        c, s = cs_[0][:, None, :], cs_[1][:, None, :]
        q, k = rot(q, c, s), rot(k, c, s)
        k = k.repeat_interleave(NH // NKV, 1)
        v = v.repeat_interleave(NH // NKV, 1)
        att = torch.einsum("qhd,khd->hqk", q, k) / HD ** 0.5
        att = att.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf")).softmax(-1)
        o = torch.einsum("hqk,khd->qhd", att, v).reshape(t, NH * HD)
        h = h + o @ W["o"].T
        x = rms(h, W["fn"], eps)
        return h + ((x @ W["gate"].T).sigmoid() * (x @ W["gate"].T) * (x @ W["up"].T)) @ W["down"].T

    for l in range(L):
        p = f"model.layers.{l}."
        W, WQ = {}, {}
        for n, key in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                       ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"),
                       ("down", "mlp.down_proj")):
            m = f.get(p + key + ".weight")
            W[n] = T(m)
            WQ[n] = T(layer_q(m))
        for D in (W, WQ):
            D["an"] = T(f.get(p + "input_layernorm.weight"))
            D["fn"] = T(f.get(p + "post_attention_layernorm.weight"))
            if qwen3:
                D["qn"], D["kn"] = T(f.get(p + "self_attn.q_norm.weight")), T(f.get(p + "self_attn.k_norm.weight"))
            else:
                D["qb"], D["kb"], D["vb"] = (T(f.get(p + f"self_attn.{n}_proj.bias")) for n in "qkv")
        for i in range(len(ids)):
            hr[i] = block(hr[i], W, cs[i])
            hq[i] = block(hq[i], WQ, cs[i])
        print("layer", l, flush=True)
        del W, WQ
    nw = T(f.get("model.norm.weight"))
    xr = torch.cat([rms(h, nw, eps) for h in hr])
    xq = torch.cat([rms(h, nw, eps) for h in hq])
    head = f.get("model.embed_tokens.weight" if tied else "lm_head.weight")
    lr = torch.empty(xr.shape[0], head.shape[0])
    lq = torch.empty_like(lr)
    for r0 in range(0, head.shape[0], 8192):
        c = head[r0:r0 + 8192]
        lr[:, r0:r0 + 8192] = xr @ T(c).T
        lq[:, r0:r0 + 8192] = xq @ T(deq(c, g_e)).T
    lpr, lpq = lr.log_softmax(-1), lq.log_softmax(-1)
    kl = (lpr.exp() * (lpr - lpq)).sum(-1)
    top_r, top_q = lr.argmax(-1), lq.argmax(-1)
    in5 = (lq.topk(5, -1).indices == top_r[:, None]).any(-1)
    lines = [f"model {os.path.basename(a.hf_dir.rstrip('/'))} layers={a.layers} embed={a.embed} group 64 absmax/7 RTN",
             f"{'prompt':>6} {'tokens':>6} {'top1':>7} {'last':>5} {'KL':>9}"]
    o = 0
    last_ok = 0
    for i, t in enumerate(ids):
        n = len(t)
        ag = (top_r[o:o + n] == top_q[o:o + n]).float().mean().item()
        lok = bool(top_r[o + n - 1] == top_q[o + n - 1])
        last_ok += lok
        lines.append(f"{i:>6} {n:>6} {ag * 100:6.1f}% {'yes' if lok else 'NO':>5} {kl[o:o + n].mean().item():9.5f}")
        o += n
    lines.append(f"overall positions {len(top_r)}: top-1 agreement {(top_r == top_q).float().mean().item() * 100:.2f}%, "
                 f"ref top-1 in quantised top-5 {in5.float().mean().item() * 100:.2f}%, "
                 f"last-position agreement {last_ok}/{len(ids)}, mean KL {kl.mean().item():.5f} nats")
    print("\n".join(lines))
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
