#!/usr/bin/env python3
"""Host-only independent check: transformers (float32, CPU) on the bf16 revision of
Falcon-E-1B-Instruct vs tools/ref_hf.py (falcon kind, packed checkpoint). Two chat prompts:
last-position logits (top-5 ids, max |diff|) and greedy ids until <|im_end|>/eos (cap 24).
Transformers runs the bf16-revision weights with plain fp32 linears (no activation
quantisation), so it differs from the BitLinear reference by the int8 activation noise."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ref_hf as R
from transformers import AutoModelForCausalLM
D = "/Volumes/FastDisk/ai/bitnet-baremetal/hf/"
tok = R.load_tok(D + "Falcon-E-1B-Instruct")
qs = ["What is the capital of France?", "Name three primary colors."]
ids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False))["input_ids"] for q in qs]
hf = AutoModelForCausalLM.from_pretrained(D + "Falcon-E-1B-Instruct-bf16", torch_dtype=torch.float32).eval()
tf = []
for i in ids:
    with torch.no_grad():
        lg = hf(torch.tensor([i])).logits[0, -1]
        g = hf.generate(torch.tensor([i]), max_new_tokens=24, do_sample=False, eos_token_id=[11, 228])[0][len(i):].tolist()
    tf.append((lg, [t for t in g if t not in (11, 228)]))
del hf
m = R.Model(D + "Falcon-E-1B-Instruct")
for q, i, (lg, g) in zip(qs, ids, tf):
    r = m.forward(i, last=True)[-1]
    rg = list(i)
    for _ in range(24):
        t = int(m.forward(rg, last=True)[-1].argmax())
        if t in (11, 228): break
        rg.append(t)
    rg = rg[len(i):]
    print(q, "| top5 tf", lg.topk(5).indices.tolist(), "ref", r.topk(5).indices.tolist(),
          "| max|dlogit| %.4f (logit range %.1f..%.1f)" % ((lg - r).abs().max().item(), lg.min().item(), lg.max().item()),
          "| greedy equal:", g == rg, g, rg)
