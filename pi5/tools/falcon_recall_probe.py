#!/usr/bin/env python3
"""Host-only probe (fast path for model-behaviour questions, see docs/testing-notes.md): does
Falcon-E-1B-Instruct recall facts the user gave earlier, with and without a system prompt?
Generates each assistant turn live (greedy, repetition penalty 1.1 as in src/chat.S) through
the bf16 HF checkpoint with the model's chat template.

  python tools/falcon_recall_probe.py [HF_DIR]
"""
import sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, __import__("os").path.dirname(__file__))
import modelfile as mf

d = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/Volumes/FastDisk/ai/bitnet-baremetal/hf/Falcon-E-1B-Instruct-bf16"
tok = AutoTokenizer.from_pretrained(d)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float16 if dev == "mps" else torch.float32).to(dev).eval()

def reply(msgs):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(dev)
    with torch.no_grad():
        o = m.generate(ids, max_new_tokens=60, do_sample=False, repetition_penalty=1.1)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip().replace("\n", " ")

def run(name, system, lines):
    t = time.time()
    msgs = [{"role": "system", "content": system}] if system else []
    print(f"== {name}")
    for line in lines:
        msgs.append({"role": "user", "content": line})
        r = reply(msgs)
        msgs.append({"role": "assistant", "content": r})
        print(f"  > {line}\n    {r}")
    print(f"  ({time.time() - t:.0f} s)\n", flush=True)

if "--single" in sys.argv:
    run("single turn, fact and question together", None,
        ["My dog is named Sammie. He is an Australian Shepherd and a red merle. What is my dog's name?"])
    run("fact given as notes in the same turn", None,
        ["Notes: The user's dog is named Sammie. Sammie is an Australian Shepherd, red merle.\n"
         "Question: What is the name of the user's dog?"])
    run("two turns, third person", None,
        ["Sammie is a red merle Australian Shepherd.", "What breed is Sammie?"])
    sys.exit(0)
SAMMIE = ["my dog is named Sammie. He is an australian shepard. Say ok when complete.",
          "my dog is a red merle.", "can you tell me the name of my dog?"]
run("no system prompt", None, SAMMIE)
run("default system prompt (packed in Falcon-E-1B-Instruct.bin)", mf.DEFAULT_SYSTEM, SAMMIE)
run("stronger system prompt", "You are the user's assistant. The user is telling you about their own dog. "
    "Answer questions about the dog using only what the user said in this chat.",
    SAMMIE + ["What breed is he?"])
run("plain question, no system prompt", None,
    ["My dog is named Sammie. He is an Australian Shepherd and a red merle.", "What is my dog's name?"])
