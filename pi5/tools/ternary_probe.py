#!/usr/bin/env python3
"""Host-only probe: does a Hugging Face checkpoint still answer after BitNet-style ternarisation?
Loads the model with transformers and answers a few chat questions three ways:
  fp       weights as shipped
  tern     every transformer Linear (not embedding / lm_head) replaced by sign(round(W/s)) * s,
           s = mean|W| per matrix (BitNet b1.58 absmean rule)
  tern+a8  as tern, plus per-token absmax int8 quantisation of each Linear's input (what the
           bare-metal engine does)
Also reports the zero fraction after ternarisation (BitNet-trained models: about 35-42%).

  python tools/ternary_probe.py MODEL_DIR [--modes fp,tern,tern+a8] [-n 40]
"""
import argparse, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QS = ["What is the capital of France?", "Name the three primary colors.", "What is 2 + 2?",
      "Who wrote Romeo and Juliet?", "Say hello in French.", "How many legs does a spider have?"]

def ternarise(model):
    zeros, total = 0, 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            w = mod.weight.data.float()
            s = w.abs().mean().clamp(min=1e-5)
            q = (w / s).round().clamp(-1, 1)
            zeros += (q == 0).sum().item(); total += q.numel()
            mod.weight.data = (q * s).to(mod.weight.dtype)
    return zeros / total

def act_quant_hooks(model):
    def hook(mod, args):
        x = args[0]
        amax = x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
        s = 127.0 / amax
        return ((x * s).round().clamp(-128, 127) / s,)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            mod.register_forward_pre_hook(hook)

@torch.no_grad()
def ask(model, tok, q, n):
    msgs = [{"role": "user", "content": q}]
    try:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(p, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.1)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().replace("\n", " ")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--modes", default="fp,tern,tern+a8")
    ap.add_argument("-n", type=int, default=40)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    for mode in a.modes.split(","):
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
        if mode.startswith("tern"):
            z = ternarise(model)
            print(f"\n== {mode} (zero fraction after ternarisation {z:.1%})")
            if mode == "tern+a8":
                act_quant_hooks(model)
        else:
            print(f"\n== {mode}")
        for q in QS:
            print(f"  {q} => {ask(model, tok, q, a.n)[:200]}", flush=True)
        del model

if __name__ == "__main__":
    sys.exit(main())
