#!/usr/bin/env python3
"""Host check of an INT4 embedding/head against the INT8 file (tools/requant_emb4.py): greedy 16 ids
vs the fp32 HF reference (tests/ref/<model>-greedy.txt) and perplexity on a fixed 115-token text,
with tools/ref_engine.py (engine numerics: int8 activations, integer head).
Usage: head4_probe.py REF.txt A.bin [B.bin ...]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_engine as re_, ref_tokenizer as rt
TEXT = ("The history of the river begins in the mountains, where snow melts each spring and feeds a "
        "hundred small streams. Farmers in the valley have used its water for centuries, building "
        "canals and mills along the banks. In the nineteenth century a railway followed the river to "
        "the coast, and the towns along it grew quickly. Today the river is quieter: the mills are "
        "museums, the canals carry boats for tourists, and fish have returned to the clear water. "
        "Scientists measure its flow every day, because the climate is changing and the snow melts "
        "earlier than it did fifty years ago.")
ref, files = sys.argv[1], sys.argv[2:]
cases = [json.loads(l) for l in open(ref) if l.startswith("{")]
for f in files:
    buf = open(f, "rb").read()
    m = re_.Model(buf)
    full = 0
    for c in cases:
        _, out = re_.forward(m, c["prompt_ids"], 16)
        want = c["gen_ids"][:16]
        lead = next((i for i, (x, y) in enumerate(zip(out, want)) if x != y), 16)
        full += lead == 16
        print(f"{os.path.basename(f):32s} {c['prompt']!r:28s} lead {lead:2d}/16", flush=True)
    ids = rt.BlobTok(buf).encode(TEXT)[:160]
    ss = re_.Session(m); nll = 0.0; x = ss.step(ids[0])
    for i in range(1, len(ids)):
        lg = np.array(ss.logits(x), dtype=np.float64); lg -= lg.max()
        nll += -(lg[ids[i]] - np.log(np.exp(lg).sum())); x = ss.step(ids[i])
    print(f"SUMMARY {os.path.basename(f)}: greedy {full}/{len(cases)}, ppl {np.exp(nll / (len(ids) - 1)):.3f} over {len(ids) - 1} tokens", flush=True)
