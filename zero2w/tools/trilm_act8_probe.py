#!/usr/bin/env python3
"""Host check: would TriLM keep its greedy output with int8 activations (act_bits 8, BitNet's path)?

Loads a packed TriLM file, overrides act_bits in memory (no repacking: the weights are the same),
and runs tools/ref_engine.py greedy on the prompts of tests/ref/<model>-greedy.txt (fp32 Hugging
Face ids). Variants:
  f32        act_bits 0, float head (what the board runs now; expect the documented matches)
  act8       act_bits 8, integer head (engine default for act_bits 8)
  act8-hf32  act_bits 8, float head (would need the head choice split from act_bits)
Prints, per variant and prompt, the number of leading ids equal to the reference and whether all
16 match, then a summary line. Usage:
  trilm_act8_probe.py MODEL.bin tests/ref/MODEL-greedy.txt [--variants f32,act8,act8-hf32] [--n 16]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_engine as re_


def main(a):
    model, ref = a[0], a[1]
    variants = a[a.index("--variants") + 1].split(",") if "--variants" in a else ["f32", "act8", "act8-hf32"]
    n = int(a[a.index("--n") + 1]) if "--n" in a else 16
    cases = [json.loads(l) for l in open(ref) if l.startswith("{")]
    buf = open(model, "rb").read()
    summary = []
    for v in variants:
        m = re_.Model(buf)
        m.cfg["act_bits"] = 0 if v == "f32" else 8
        re_.HEAD_F32 = v in ("f32", "act8-hf32")
        full, lead_sum = 0, 0
        for c in cases:
            t0 = time.time()
            _, out = re_.forward(m, c["prompt_ids"], n)
            want = c["gen_ids"][:n]
            lead = next((i for i, (x, y) in enumerate(zip(out, want)) if x != y), n)
            full += lead == n
            lead_sum += lead
            print(f"{v:10s} {c['prompt']!r:28s} lead {lead:2d}/{n} {'MATCH' if lead == n else 'diff'} ({time.time() - t0:.0f} s)", flush=True)
        summary.append(f"{v}: {full}/{len(cases)} full matches, mean leading ids {lead_sum / len(cases):.1f}/{n}")
        print(summary[-1], flush=True)
    print("SUMMARY " + " | ".join(summary), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
