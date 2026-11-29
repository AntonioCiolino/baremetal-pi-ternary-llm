#!/usr/bin/env python3
"""Host-only driver for tests/run-llmtests.sh: writes engine job files (src/llmjob.S format)
and checks the UART output of the QEMU run.

  llm_test.py job OUT.job SPEC            SPEC: records separated by ';'
        load[:BASE]   seq:TOK,TOK,...:NGEN[:DBG]   unload
  llm_test.py expect OUT.json MODEL[@BASE]... --tokens T,T.. --n N
        reference (tools/ref_engine.py, int8 KV) for each model in job order
  llm_test.py check EXPECT.json UART.txt [--tol 1e-4]
        compare: every greedy token exact; top-5 ids must have reference logits within
        tol * max|ref logits| of the engine value (so a near tie may swap ranks), the top-1
        id must equal the reference argmax; logit sum within tol * sum|ref logits|.
  llm_test.py pf-job OUT.job / pf-check UART.txt   prefill == sequential engine_forward (lengths 1, 7, 8, 9, 17)
  llm_test.py real-job OUT.job REF.txt [--n N] [--prompts K] [--dbg D]
  llm_test.py real-check REF.txt UART.txt [--prompts K] [--n N]
        greedy tokens vs tests/ref/<model>-greedy.txt (gen_ids), per prompt.
  llm_test.py ref-n REF.txt                shortest gen_ids length of a reference file
  llm_test.py multi-job OUT.job REF@ADDR... [--dbg D]   several models resident (chain): load at ADDR, SEQs, unload, per REF
  llm_test.py tok-job OUT.job PROMPTS      load, one TOK record per prompt (tokenizer test), unload
  llm_test.py tok-check REF.txt UART.txt   ids equal the reference lines (tests/ref/tokenizer-*.txt,
        one JSON object {text, ids} per line) and decode(encode(text)) == text, except for
        prompts that contain a special-token literal (those only compare ids)
  llm_test.py slow-job OUT.job PROMPTS REF.txt [--n N] [--prompts K] [--dbg D]
        one job: load, the TOK records of PROMPTS, the greedy SEQ records of REF, unload (one boot
        per real model); check with tok-check and real-check on the same UART file
  llm_test.py l0 UART.txt DUMP.npz      layer-0 x sums vs the ref_hf dump (if present)"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAGIC = b"LLMJOB01"
def write_job(path, recs):
    body = b""
    for r in recs:
        if r[0] == "load":
            body += struct.pack("<IQ", 1, r[1])
        elif r[0] == "seq":
            toks, ngen, dbg = r[1], r[2], r[3]
            body += struct.pack("<IIII", 2, len(toks), ngen, dbg) + struct.pack(f"<{len(toks)}I", *toks)
        elif r[0] == "pf":     # FEAT-002: same fields as seq, prompt fed with engine_prefill
            toks, ngen, dbg = r[1], r[2], r[3]
            body += struct.pack("<IIII", 5, len(toks), ngen, dbg) + struct.pack(f"<{len(toks)}I", *toks)
        elif r[0] == "unload":
            body += struct.pack("<I", 3)
        elif r[0] == "tok":
            t = r[1]
            body += struct.pack("<II", 4, len(t)) + t + b"\0" * (-len(t) % 4)
    data = MAGIC + struct.pack("<II", len(recs), 16 + len(body)) + body
    data += b"\0" * (-len(data) % 16)
    assert len(data) <= 0x4000, "job too large"
    open(path, "wb").write(data)
def parse_spec(spec):
    recs = []
    for item in spec.split(";"):
        f = item.split(":")
        if f[0] == "load":
            recs.append(("load", int(f[1], 0) if len(f) > 1 else 0))
        elif f[0] == "seq":
            recs.append(("seq", [int(t) for t in f[1].split(",")], int(f[2]),
                         int(f[3]) if len(f) > 3 else 0))
        elif f[0] == "pf":
            recs.append(("pf", [int(t) for t in f[1].split(",")], int(f[2]),
                         int(f[3]) if len(f) > 3 else 0))
        elif f[0] == "unload":
            recs.append(("unload",))
    return recs
PF_LENGTHS = (1, 7, 8, 9, 17)
def cmd_pf_job(out, vocab=290):
    """Prefill test job: for each prompt length 1, 7, 8, 9, 17 a SEQ record (engine_forward per token)
    followed by a PREFILL record (one engine_prefill call) on the same tokens, 3 greedy tokens each."""
    recs = [("load", 0)]
    for n in PF_LENGTHS:
        toks = [(i * 37 + 11 * n + 5) % vocab + 1 for i in range(n)]
        recs += [("seq", toks, 3, 0), ("pf", toks, 3, 0)]
    recs.append(("unload",))
    write_job(out, recs)
def cmd_pf_check(uart):
    """prefill == sequential engine_forward, byte for byte: every PREFILL run has the same top-5
    ids and values, logit sum and greedy tokens as the SEQ run before it."""
    runs, status = parse_uart(uart)
    ok = any(s == "LLMJOB END" for s in status) and not any("FAIL" in s for s in status)
    if len(runs) != 2 * len(PF_LENGTHS):
        print(f"FAIL {len(runs)} runs, want {2 * len(PF_LENGTHS)}")
        return 1
    for i, n in enumerate(PF_LENGTHS):
        a, b = runs[2 * i], runs[2 * i + 1]
        if a.get("top5") != b.get("top5") or a.get("sum") != b.get("sum") or a.get("gen") != b.get("gen") or not a.get("gen"):
            print(f"FAIL prefill != sequential for {n} tokens: seq {a.get('top5')} {a.get('sum')} {a.get('gen')}"
                  f" / prefill {b.get('top5')} {b.get('sum')} {b.get('gen')}")
            ok = False
    return 0 if ok else 1
def f32(h):
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]
def parse_uart(path):
    """-> list of runs (one per SEQ): dict(top5=[(id, val)], sum, gen=[ids], ms, fwd), and
    the list of ENGINE/LLM status lines."""
    runs, status = [], []
    for line in open(path, "rb").read().decode("latin-1").splitlines():
        line = line.strip()
        if line.startswith("LLM top5"):
            runs.append(dict(top5=[(int(a), f32(b)) for a, b in (t.split(":") for t in line.split()[2:])]))
        elif line.startswith("LLM sum="):
            runs[-1]["sum"] = f32(line.split("=")[1])
        elif line.startswith("LLM gen"):
            runs[-1]["gen"] = [int(t) for t in line.split()[2:] if t.lstrip("-").isdigit()]
        elif line.startswith("LLM time"):
            kv = dict(t.split("=") for t in line.split()[2:])
            runs[-1]["ms"], runs[-1]["fwd"] = int(kv["ms"]), int(kv["fwd"])
        elif line.startswith(("ENGINE", "LLM load", "LLM unload", "LLM forward", "LLMJOB")):
            status.append(line)
    return runs, status
def cmd_expect(out, models, tokens, n):
    import ref_engine as re_
    res = []
    for spec in models:
        path = spec.split("@")[0]
        m = re_.Model(open(path, "rb").read())
        logits, _ = re_.forward(m, tokens, 0)
        _, gen = re_.forward(m, tokens, n)
        res.append(dict(model=os.path.basename(path), logits=[float(v) for v in logits], gen=gen))
    json.dump(res, open(out, "w"))
def cmd_check(expect, uart, tol):
    exp = json.load(open(expect))
    runs, status = parse_uart(uart)
    ok = True
    def bad(msg):
        nonlocal ok
        ok = False
        print("FAIL " + msg)
    if not any(s == "LLMJOB END" for s in status):
        bad("no LLMJOB END")
    for s in status:
        if "FAIL" in s:
            bad(s)
    if len(runs) != len(exp):
        bad(f"{len(runs)} runs, want {len(exp)}")
    for i, (r, e) in enumerate(zip(runs, exp)):
        name = e["model"]
        ref = np.array(e["logits"], np.float64)
        atol = tol * np.max(np.abs(ref))
        worst = 0.0
        for j, (tid, val) in enumerate(r.get("top5", [])):
            d = abs(ref[tid] - val)
            worst = max(worst, d)
            if d > atol:
                bad(f"{name} top5[{j}] id {tid}: engine {val:.6g} ref {ref[tid]:.6g}")
        if r["top5"][0][0] != int(np.argmax(ref)):
            bad(f"{name} top1 {r['top5'][0][0]} != ref argmax {int(np.argmax(ref))}")
        stol = tol * np.sum(np.abs(ref))
        if abs(r.get("sum", 1e30) - ref.sum()) > stol:
            bad(f"{name} logit sum {r.get('sum')} ref {ref.sum():.6g} (tol {stol:.3g})")
        if r.get("gen") != e["gen"]:
            bad(f"{name} greedy {r.get('gen')} != ref {e['gen']}")
        if ok:
            print(f"PASS {name}: top5 max |err| {worst:.3g} (tol {atol:.3g}), greedy {e['gen']}"
                  f" ({r.get('ms')} ms, {r.get('fwd')} forwards)")
    return 0 if ok else 1
def load_ref(path, k):
    recs = [json.loads(l) for l in open(path) if l.startswith("{")]
    return recs[:k] if k else recs
def cmd_real_job(out, ref, n, k, dbg):
    recs = [("load", 0)]
    for j, r in enumerate(load_ref(ref, k)):
        recs.append(("seq", r["prompt_ids"], n, dbg if j == 0 else 0))
    recs.append(("unload",))
    write_job(out, recs)
def cmd_real_check(ref, uart, k, n):
    runs, status = parse_uart(uart)
    for s in status:
        print(s)
    ok = any(s == "LLMJOB END" for s in status) and not any("FAIL" in s for s in status)
    refs = load_ref(ref, k)
    if len(runs) != len(refs):
        print(f"FAIL {len(runs)} runs, want {len(refs)}")
        ok = False
    for r, e in zip(runs, refs):
        want = e["gen_ids"][:n]
        got = r.get("gen")
        first = next((i for i, (a, b) in enumerate(zip(got or [], want)) if a != b), None)
        tag = "PASS" if got == want else "FAIL"
        if got != want:
            ok = False
        tps = r["fwd"] / (r["ms"] / 1000) if r.get("ms") else 0
        print(f"{tag} {e.get('prompt', e.get('question'))!r}: engine {got} ref {want}"
              + (f" first diff at {first}" if first is not None else "")
              + f" top5 {[(i, round(v, 4)) for i, v in r['top5']]}"
              + f" ({r.get('ms')} ms, {r.get('fwd')} forwards, {tps:.3f} tok/s)")
    return 0 if ok else 1
SPECIALS = ("<s>", "</s>", "<unk>", "<|endoftext|>", "<|end|>", "<|padding|>",
            "<|im_start|>", "<|im_end|>", "<|end_of_text|>")
def cmd_ref_n(ref):
    """Shortest gen_ids list of a reference file (the greedy length every prompt has)."""
    print(min(len(r["gen_ids"]) for r in load_ref(ref, 0)))
def cmd_multi_job(out, specs, dbg):
    """One job for several models resident at once (a chain loaded at MODEL_BASE): for each REF@OFFSET
    (ADDR = absolute address of that model's header, 0 = MODEL_BASE) load, one greedy SEQ per prompt of
    REF with its own length, unload. Check with real-check on the concatenated reference files."""
    recs = []
    for sp in specs:
        ref, off = sp.rsplit("@", 1)
        recs.append(("load", int(off, 0)))
        for j, r in enumerate(load_ref(ref, 0)):
            recs.append(("seq", r["prompt_ids"], len(r["gen_ids"]), dbg if j == 0 else 0))
        recs.append(("unload",))
    write_job(out, recs)
def cmd_tok_job(out, prompts):
    recs = [("load", 0)]
    for line in open(prompts, encoding="utf-8"):
        if line.strip():
            recs.append(("tok", json.loads(line).encode()))
    recs.append(("unload",))
    write_job(out, recs)
def cmd_slow_job(out, prompts, ref, n, k, dbg):
    recs = [("load", 0)]
    for line in open(prompts, encoding="utf-8"):
        if line.strip():
            recs.append(("tok", json.loads(line).encode()))
    for j, r in enumerate(load_ref(ref, k)):
        recs.append(("seq", r["prompt_ids"], n, dbg if j == 0 else 0))
    recs.append(("unload",))
    write_job(out, recs)
def cmd_tok_check(ref, uart):
    refs = [json.loads(l) for l in open(ref, encoding="utf-8") if l.strip()]
    got, status = [], []
    for line in open(uart, "rb").read().decode("latin-1").splitlines():
        line = line.strip()
        if line.startswith("TOK n="):
            head, ids = line.split(" ids:")
            got.append(dict(ids=[int(t) for t in ids.split()], n=int(head.split("=")[1])))
        elif line.startswith("TOK dec "):
            f = line.split()
            got[-1]["dec"] = bytes.fromhex(f[3]) if len(f) > 3 else b""
            if int(f[2]) != len(got[-1]["dec"]):
                got[-1]["dec"] = None
        elif line.startswith("TOK FAIL") or line.startswith(("ENGINE FAIL", "LLM load FAIL")):
            status.append(line)
        elif line == "LLMJOB END":
            status.append(line)
    ok = status == ["LLMJOB END"]
    for s in status:
        if s != "LLMJOB END":
            print("FAIL", s)
    if len(got) != len(refs):
        print(f"FAIL {len(got)} tokenizer results, want {len(refs)}")
        ok = False
    bad = 0
    for g, r in zip(got, refs):
        text = r["text"]
        problems = []
        if g["ids"] != r["ids"]:
            problems.append(f"ids {g['ids']} != ref {r['ids']}")
        if not any(sp in text for sp in SPECIALS) and g.get("dec") != text.encode():
            problems.append(f"decode {g.get('dec')!r} != {text.encode()!r}")
        if problems:
            bad += 1
            print(f"FAIL {text!r}: " + "; ".join(problems))
    n = min(len(got), len(refs))
    print(f"tokenizer: {n - bad}/{len(refs)} prompts match ids and round trip")
    return 0 if ok and not bad and len(got) == len(refs) else 1
def cmd_l0(uart, dump):
    rows = []
    for line in open(uart, "rb").read().decode("latin-1").splitlines():
        if line.startswith("LLM l="):
            f = dict(t.split("=") for t in line.split()[1:])
            rows.append((int(f["l"]), int(f["p"]), f32(f["sum"]), f32(f["ss"])))
    if not os.path.exists(dump):
        print(f"no dump {dump}; engine layer stats only")
        for r in rows:
            print(r)
        return 0
    d = np.load(dump)
    key = next((k for k in d.files if k.startswith("l_out")), None)
    print("dump keys:", d.files)
    if key is None:
        return 0
    ref = d[key].reshape(-1, d[key].shape[-1])
    for l, p, s, ss in rows:
        if l == 0 and p < len(ref):
            rs, rss = float(ref[p].sum()), float((ref[p] ** 2).sum())
            print(f"layer 0 pos {p}: sum engine {s:.5g} ref {rs:.5g} | sumsq engine {ss:.6g} ref {rss:.6g}"
                  f" (rel {abs(ss - rss) / max(rss, 1e-30):.2e})")
    return 0
def cmd_clamp_check(uart, hdr_ctx, per_tok, ram_end):
    """The clamped engine ctx must be below the header ctx, KV size = ctx * per_tok, the heap end
    must not pass RAM_END, and one more token must not have fitted (leftover < one token + slack)."""
    st = [l for l in open(uart, "rb").read().decode("latin-1").splitlines() if l.startswith("ENGINE ok")]
    if not st:
        print("FAIL no ENGINE ok line")
        return 1
    f = dict(t.split("=") for t in st[0].split()[2:])
    ctx, kv, heap, used = int(f["ctx"]), int(f["kv"], 16), int(f["heap"], 16), int(f["used"], 16)
    left = ram_end - (heap + used)
    print(f"clamp: ctx {ctx} of {hdr_ctx}, kv {kv} bytes, heap {heap:#x}, used {used:#x}, left {left}")
    ok = 0 < ctx < hdr_ctx and 0 <= kv - ctx * per_tok < 256 and left >= 0 and left < per_tok + 512
    if not ok:
        print("FAIL clamp numbers")
    return 0 if ok else 1
def cmd_same_output(a, b):
    """1-core vs 4-core identity: the two UART logs must be byte-identical except the 'LLM time'
    lines (wall time). Needs at least one SEQ in each."""
    def lines(p):
        return [l for l in open(p, "rb").read().split(b"\n")
                if not l.startswith(b"LLM time") and not l.startswith(b"SMP cores")]
    la, lb = lines(a), lines(b)
    if not any(l.startswith(b"LLM gen") for l in la):
        print(f"FAIL {a}: no LLM gen line")
        return 1
    if la != lb:
        for i, (x, y) in enumerate(zip(la, lb)):
            if x != y:
                print(f"FAIL line {i}: {x[:100]!r} != {y[:100]!r}")
                break
        else:
            print(f"FAIL {len(la)} vs {len(lb)} lines")
        return 1
    return 0
def cmd_smp_check(uart):
    """Every 'LLM smp rows=a,b,c,d' line has four non-zero per-core counters."""
    rows = [l.split("=")[1].strip() for l in open(uart, "rb").read().decode("latin-1").splitlines()
            if l.startswith("LLM smp rows=")]
    if not rows:
        print("FAIL no 'LLM smp rows=' line")
        return 1
    for r in rows:
        c = [int(x) for x in r.split(",")]
        if len(c) != 4 or min(c) <= 0:
            print(f"FAIL smp rows {r}")
            return 1
    print(f"smp rows {rows[-1]}")
    return 0
if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(name, default, conv=int):
        if name in a:
            i = a.index(name)
            v = conv(a[i + 1])
            del a[i:i + 2]
            return v
        return default
    cmd = a.pop(0)
    if cmd == "job":
        write_job(a[0], parse_spec(a[1]))
    elif cmd == "expect":
        toks = [int(t) for t in opt("--tokens", "1", str).split(",")]
        n = opt("--n", 8)
        cmd_expect(a[0], a[1:], toks, n)
    elif cmd == "check":
        sys.exit(cmd_check(a[0], a[1], opt("--tol", 1e-4, float)))
    elif cmd == "real-job":
        n, k, dbg = opt("--n", 16), opt("--prompts", 0), opt("--dbg", 0)
        cmd_real_job(a[0], a[1], n, k, dbg)
    elif cmd == "real-check":
        k, n = opt("--prompts", 0), opt("--n", 16)
        sys.exit(cmd_real_check(a[0], a[1], k, n))
    elif cmd == "slow-job":
        cmd_slow_job(a[0], a[1], a[2], opt("--n", 16), opt("--prompts", 0), opt("--dbg", 0))
    elif cmd == "ref-n":
        cmd_ref_n(a[0])
    elif cmd == "multi-job":
        dbg = opt("--dbg", 0)
        cmd_multi_job(a[0], a[1:], dbg)
    elif cmd == "tok-job":
        cmd_tok_job(a[0], a[1])
    elif cmd == "tok-check":
        sys.exit(cmd_tok_check(a[0], a[1]))
    elif cmd == "clamp-check":
        sys.exit(cmd_clamp_check(a[0], int(a[1]), int(a[2]), int(a[3], 0)))
    elif cmd == "pf-job":
        cmd_pf_job(a[0])
    elif cmd == "pf-check":
        sys.exit(cmd_pf_check(a[0]))
    elif cmd == "same-output":
        sys.exit(cmd_same_output(a[0], a[1]))
    elif cmd == "smp-check":
        sys.exit(cmd_smp_check(a[0]))
    elif cmd == "l0":
        sys.exit(cmd_l0(a[0], a[1]))
