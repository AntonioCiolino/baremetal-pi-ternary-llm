#!/usr/bin/env python3
"""Host-only probe (fast path for model-behaviour questions, see docs/testing-notes.md): how long
are Falcon-E-1B-Instruct's replies under different system prompts? Greedy with repetition
penalty 1.1 as in src/chat.S, bf16 HF checkpoint, chat template, cap --max (default 1024 tokens,
far above the kernel's 256). Prints each reply's token count and whether it ended by itself.
  python tools/falcon_length_probe.py [HF_DIR] [--max N]
"""
import sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, __import__("os").path.dirname(__file__))
import modelfile as mf
args = [a for a in sys.argv[1:]]
cap = 1024
if "--max" in args:
    i = args.index("--max"); cap = int(args[i + 1]); del args[i:i + 2]
d = args[0] if args else "/Volumes/FastDisk/ai/bitnet-baremetal/hf/Falcon-E-1B-Instruct-bf16"
tok = AutoTokenizer.from_pretrained(d)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float16 if dev == "mps" else torch.float32).to(dev).eval()
QUESTIONS = ["Give me three names for a tavern in a fantasy city.",
             "Describe a busy market square in a fantasy port town.",
             "How much wood could a woodchuck chuck if a woodchuck could chuck wood?"]
SYSTEMS = [("default", mf.DEFAULT_SYSTEM),
           ("detailed", "You are a helpful assistant. Give detailed, thorough answers of several "
                        "paragraphs. Remember what the user tells you in this conversation."),
           ("storyteller", "You are a creative assistant for a tabletop role-playing game master. "
                           "Write vivid, detailed descriptions and give several options when asked.")]
for name, system in SYSTEMS:
    print(f"== system: {name}", flush=True)
    for q in QUESTIONS:
        t = time.time()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(dev)
        with torch.no_grad():
            o = m.generate(ids, max_new_tokens=cap, do_sample=False, repetition_penalty=1.1)
        gen = o[0, ids.shape[1]:]
        ended = bool(len(gen)) and int(gen[-1]) in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
        text = tok.decode(gen, skip_special_tokens=True).strip().replace("\n", " / ")
        print(f"  > {q}\n    [{len(gen)} tok, {'ended' if ended else 'HIT CAP'}, {time.time() - t:.0f} s] "
              f"{text[:400]}{'...' if len(text) > 400 else ''}", flush=True)
