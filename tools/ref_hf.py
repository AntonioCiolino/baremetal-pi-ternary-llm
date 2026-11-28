#!/usr/bin/env python3
"""Host-only fp32 reference for the two target models (never runs on the Pi).

Reads the HF safetensors directly and implements the forward pass by hand from
the formulas in docs/model-notes.md. Modes: greedy (default), --dump, --ppl.

  ref_hf.py --model DIR greedy --prompts tools/ref_prompts.txt -n 16
  ref_hf.py --model DIR dump   --prompt "The capital of France is" --out f.npz
  ref_hf.py --model DIR ppl    --text wiki.test.raw --ctx 512 --chunks 50

Kinds (auto-detected): 'bitnet' (bitnet_b1_58-large: sub-LN, int8 act quant,
ternary weights re-quantised from latent fp32 with mean|w|) and 'trilm'
(Llama, fp16 act, weights already ternary * per-tensor scale).
"""
import argparse, json, math, os
import numpy as np
import torch
from safetensors import safe_open

torch.set_grad_enabled(False)


def rms(x, w, eps):
    x = x.float()
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def act_quant(x, bits=8):
    """Per-token absmax int8. llama.cpp quantize_row_i8_s: scale=127/amax,
    roundf (half away from zero), clamp [-128,127]. Returns (q float, scale)."""
    qp = 2 ** (bits - 1) - 1
    amax = x.abs().amax(-1, keepdim=True)
    s = torch.where(amax > 0, qp / amax, torch.ones_like(amax))
    y = x * s
    q = torch.sign(y) * torch.floor(y.abs() + 0.5)
    return q.clamp(-qp - 1, qp), s


def kv_quant(x, bits):
    """Simulate a quantised KV cache: per token and per head absmax, round half away
    from zero, then dequantise. x [T, heads, hd]. bits=0 leaves x unchanged."""
    if not bits:
        return x
    qp = 2 ** (bits - 1) - 1
    amax = x.abs().amax(-1, keepdim=True)
    s = torch.where(amax > 0, qp / amax, torch.ones_like(amax))
    y = x * s
    q = (torch.sign(y) * torch.floor(y.abs() + 0.5)).clamp(-qp - 1, qp)
    return q / s
class Model:
    kvq = 0   # KV cache bits for the experiment (--kvq); 0 = unquantised
    def __init__(self, d):
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        c = self.cfg
        self.f = safe_open(os.path.join(d, "model.safetensors"), "pt")
        self.kind = "bitnet" if "model.layers.0.self_attn.inner_attn_ln.weight" in self.f.keys() else "trilm"
        self.L = c["num_hidden_layers"]
        self.H = c["hidden_size"]
        self.nh = c["num_attention_heads"]
        self.nkv = c["num_key_value_heads"]
        self.hd = self.H // self.nh
        self.eps = c["rms_norm_eps"]
        self.theta = c["rope_theta"]
        self.tied = c.get("tie_word_embeddings", False)
        self.abits = c.get("input_bits", 8)
        self.cache = {}
        self.emb = self.t("model.embed_tokens.weight")
        self.head = self.emb if self.tied else self.t("lm_head.weight")
        self.nrm = self.t("model.norm.weight")
        inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2).float() / self.hd))
        self.inv = inv

    def t(self, k):
        return self.f.get_tensor(k).float()

    def lin(self, name, x):
        """BitLinear / ternary linear. x [T, in] float."""
        if name not in self.cache:
            w = self.t(name)
            if self.kind == "bitnet":
                s = w.abs().mean().clamp(min=1e-5)
                w = (w / s).round().clamp(-1, 1)  # torch round: half-even; ties vanishingly rare
            else:
                s = w.abs().max()
                w = (w / s).round()
            self.cache[name] = (w.contiguous(), s)
        w, s = self.cache[name]
        if self.kind == "bitnet":
            q, a = act_quant(x, self.abits)
            return (q @ w.t()) / a * s   # int-valued dot, then rescale (== HF quant_input @ quant_weight.T)
        return (x @ w.t()) * s

    def rope(self, x, pos):
        # NEOX / rotate_half variant: pairs (i, i+hd/2)
        f = pos[:, None].float() * self.inv[None, :]
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
        h = x.shape[-1] // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], -1)
        return x * cos + rot * sin

    def forward(self, ids, trace=None):
        T = len(ids)
        pos = torch.arange(T)
        x = self.emb[torch.tensor(ids)]
        tr = (lambda n, v, il=0: trace.__setitem__(f"{n}-{il}", v.clone().numpy())) if trace is not None else (lambda *a: None)
        for il in range(self.L):
            p = f"model.layers.{il}."
            h = rms(x, self.t(p + "input_layernorm.weight"), self.eps)
            if il == 0: tr("attn_norm", h)
            q = self.lin(p + "self_attn.q_proj.weight", h).view(T, self.nh, self.hd)
            k = self.lin(p + "self_attn.k_proj.weight", h).view(T, self.nkv, self.hd)
            v = self.lin(p + "self_attn.v_proj.weight", h).view(T, self.nkv, self.hd)
            q, k = self.rope(q, pos), self.rope(k, pos)
            if il == 0: tr("Qcur", q); tr("Kcur", k); tr("Vcur", v)
            k, v = kv_quant(k, self.kvq), kv_quant(v, self.kvq)
            rep = self.nh // self.nkv
            kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            sc = torch.einsum("thd,shd->hts", q, kk) / math.sqrt(self.hd)
            sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
            o = torch.einsum("hts,shd->thd", sc.softmax(-1), vv).reshape(T, self.H)
            if self.kind == "bitnet":
                o = rms(o, self.t(p + "self_attn.inner_attn_ln.weight"), self.eps)
                if il == 0: tr("attn_sub_norm", o)
            o = self.lin(p + "self_attn.o_proj.weight", o)
            if il == 0: tr("attn_out", o)
            x = x + o
            if il == 0: tr("ffn_inp", x)
            h = rms(x, self.t(p + "post_attention_layernorm.weight"), self.eps)
            if il == 0: tr("ffn_norm", h)
            g = self.lin(p + "mlp.gate_proj.weight", h)
            u = self.lin(p + "mlp.up_proj.weight", h)
            m = torch.nn.functional.silu(g) * u
            if il == 0: tr("ffn_sub_out", m)
            if self.kind == "bitnet":
                m = rms(m, self.t(p + "mlp.ffn_layernorm.weight"), self.eps)
                if il == 0: tr("ffn_sub_norm", m)
            m = self.lin(p + "mlp.down_proj.weight", m)
            if il == 0: tr("ffn_down", m)
            x = x + m
            if il == 0: tr("l_out", x)
        x = rms(x, self.nrm, self.eps)
        tr("result_norm", x, -1)
        return x @ self.head.t()


def load_tok(d):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(d)


def encode(tok, text):
    ids = tok(text)["input_ids"]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("mode", choices=["greedy", "dump", "ppl"])
    ap.add_argument("--prompts")
    ap.add_argument("--prompt")
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--text")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=50)
    ap.add_argument("--kvq", type=int, default=0, help="simulate an N-bit KV cache (0 = off)")
    a = ap.parse_args()
    Model.kvq = a.kvq
    m, tok = Model(a.model), load_tok(a.model)
    print(f"# kind={m.kind} L={m.L} H={m.H} heads={m.nh}/{m.nkv} hd={m.hd} eps={m.eps} theta={m.theta} tied={m.tied}")
    if a.mode == "greedy":
        for line in open(a.prompts).read().splitlines():
            if not line: continue
            ids = encode(tok, line)
            n0 = len(ids)
            for _ in range(a.n):
                ids.append(int(m.forward(ids)[-1].argmax()))
            print(json.dumps({"prompt": line, "prompt_ids": ids[:n0], "gen_ids": ids[n0:],
                              "gen_text": tok.decode(ids[n0:])}))
    elif a.mode == "dump":
        ids = encode(tok, a.prompt)
        tr = {}
        lg = m.forward(ids, tr)
        tr["logits"] = lg.numpy()
        tr["ids"] = np.array(ids)
        np.savez(a.out, **tr)
        print("ids", ids, "argmax", int(lg[-1].argmax()), "keys", sorted(tr))
    else:
        ids = tok(open(a.text).read())["input_ids"]
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        nll, cnt = 0.0, 0
        stride = a.ctx
        for c in range(a.chunks):
            seg = ids[c * stride:(c + 1) * stride]
            if len(seg) < stride: break
            tgt = torch.tensor(seg)
            inp = ([bos[0]] + seg[1:]) if bos else seg   # llama-perplexity: BOS replaces first token
            lg = m.forward(inp).log_softmax(-1)
            h = stride // 2   # score the second half of each window, as llama-perplexity does
            nll -= lg[h - 1:-1].gather(1, tgt[h:, None]).sum().item()
            cnt += stride - h
            print(f"chunk {c+1} ppl {math.exp(nll / cnt):.4f}", flush=True)
        print(f"PPL {math.exp(nll / cnt):.4f} over {cnt} tokens")


if __name__ == "__main__":
    main()
