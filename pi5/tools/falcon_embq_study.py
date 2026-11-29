#!/usr/bin/env python3
"""Host-only study: how much do int8 / int4 (group 32/64/128) embedding and lm_head cost on
Falcon-E-1B-Instruct? For each variant: max |logit error| (teacher-forced on the reference
chat sequences, all generated positions), greedy-id agreement on the 5 chat answers
(48 tokens, stop 228/11) and the 6 raw prompts (16 tokens), and wikitext-2 ppl
(ctx 512, N chunks, second half scored as tools/ref_hf.py ppl). Results to stdout as JSON lines.
  falcon_embq_study.py [--chunks 10] [variants...]   default: fp int8 int4g32 int4g64 int4g128"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ref_hf as R
D = "/Volumes/FastDisk/ai/bitnet-baremetal/"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def main():
    a = sys.argv[1:]
    chunks = 10
    if "--chunks" in a:
        i = a.index("--chunks"); chunks = int(a[i + 1]); del a[i:i + 2]
    variants = a or ["fp", "int8", "int4g32", "int4g64", "int4g128"]
    m = R.Model(D + "hf/Falcon-E-1B-Instruct")
    tok = R.load_tok(D + "hf/Falcon-E-1B-Instruct")
    emb0, head0 = m.emb, m.head
    chat = [l for l in open(HERE + "/tools/ref_chat_prompts.txt").read().splitlines() if l]
    raw = [l for l in open(HERE + "/tools/ref_prompts.txt").read().splitlines() if l]
    cids = [tok(tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                        tokenize=False))["input_ids"] for q in chat]
    rids = [tok(p)["input_ids"] for p in raw]
    # teacher forcing: one forward per reference sequence (fp32 reference ids from tests/ref); a variant
    # "agrees" at an answer position when its argmax equals the reference token there. Free-running
    # generation without a KV cache cost ~25 min per variant, this ~2 min.
    def refs(path):
        return [json.loads(l) for l in open(HERE + "/tests/ref/" + path) if l.startswith("{")]
    cref = refs("Falcon-E-1B-Instruct-chat.txt")
    rref = refs("Falcon-E-1B-Instruct-greedy.txt")
    cseq = [(r["prompt_ids"], r["gen_ids"]) for r in cref]
    rseq = [(r["prompt_ids"], r["gen_ids"]) for r in rref]
    ptext = tok(open(D + "data/wiki.test.raw").read())["input_ids"]
    ref = {}
    def tf(seqs, stopid):
        out = []
        for p, g in seqs:
            full = p + g + ([228] if stopid else [])   # also score the <|im_end|> position
            lg = m.forward(full)[len(p) - 1:-1]
            out.append((lg, g + ([228] if stopid else [])))
        return out
    for v in variants:
        if v == "fp": m.emb, m.head = emb0, head0
        else: m.emb, m.head = R.fake_quant_rows(emb0, v), R.fake_quant_rows(head0, v)
        res = tf(cseq, True) + tf(rseq, False)
        if v == "fp": ref["lg"] = [r[0] for r in res]
        err = max((r[0] - l0).abs().max().item() for r, l0 in zip(res, ref["lg"]))
        agree = [[int(x) for x in (r[0].argmax(-1) == torch.tensor(r[1]))].count(0) for r in res]
        nll = cnt = 0
        for c in range(chunks):
            seg = ptext[c * 512:(c + 1) * 512]
            tgt = torch.tensor(seg)
            inp = seg
            l = m.forward(inp).log_softmax(-1)
            nll -= l[255:-1].gather(1, tgt[256:, None]).sum().item(); cnt += 256
        out = dict(variant=v, max_logit_err=err, mismatched_positions_chat=agree[:5],
                   mismatched_positions_raw=agree[5:], ppl=math.exp(nll / cnt))
        print(json.dumps(out), flush=True)
main()
