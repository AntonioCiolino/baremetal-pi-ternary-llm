#!/usr/bin/env python3
"""Run llama-completion greedy (temp 0) for each prompt; print JSON lines {prompt, gen_text}.
usage: llama_greedy.py MODEL.gguf prompts.txt [n]"""
import json, subprocess, sys
BIN = "/Users/antoniociolino/bitnet/BitNet/build/bin/"
m, pf = sys.argv[1], sys.argv[2]
n = sys.argv[3] if len(sys.argv) > 3 else "16"
for p in open(pf).read().splitlines():
    if not p: continue
    r = subprocess.run([BIN + "llama-completion", "-m", m, "-p", p, "-n", n, "--temp", "0", "-s", "1",
                        "-no-cnv", "-t", "4", "--no-display-prompt"],
                       capture_output=True, text=True)
    print(json.dumps({"prompt": p, "gen_text": r.stdout}))
