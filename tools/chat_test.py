#!/usr/bin/env python3
"""Host-only driver for the chat test (tests/run-llmtests.sh, FEAT-006).
  chat_test.py MODEL.bin KERNEL.img --turns "text1|text2|..." [--maxgen N] [--timeout S]
              [--model-addr 0x00800000] [--expect-reset] [--greedy-ref REF.txt]
Runs the kernel (built with -DCHAT_TRACE -DCHAT_MAXGEN=N) under QEMU raspi3b with the model at
the load address and the UART on pipes. Waits for the "> " prompt, types one line per turn,
parses the "CHAT prompt/gen" trace lines and "ctx=P/N" status lines, and compares them with a
host simulation (tools/ref_engine.py greedy over the same token stream, same reset rule: a
token fed at pos == ctx resets the context first). Also checks the printed reply equals the
decoded generated ids, that ctx=0/N is printed at start, and (--expect-reset) that at least
one 'ctx full, reset' occurred."""
import os, re, subprocess, sys, time, threading, queue
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf, ref_engine as re_, ref_tokenizer as rt
def decode_tok(bt, i):
    ty = bt.types[i]
    if ty in (mf.TOK_UNKNOWN, mf.TOK_CONTROL):
        return b""
    s = bt.tokens[i]
    if bt.kind == 0:
        if ty == mf.TOK_BYTE and len(s) == 6 and s.startswith(b"<0x"):
            return bytes([int(s[3:5], 16)])
        return s.replace("\u2581".encode(), b" ")
    if ty == mf.TOK_NORMAL:
        inv = {v: k for k, v in mf.gpt2_byte_chars().items()}
        return bytes(inv[c] for c in s.decode() if c in inv)
    return s
def simulate(path, turns, maxgen):
    buf = open(path, "rb").read()
    m = re_.Model(buf)
    bt = rt.BlobTok(buf)
    ctx = m.cfg["ctx_len"]
    eos = m.cfg["eos"]
    seq, resets, out = [], 0, []
    def feed(t):
        nonlocal seq, resets
        r = False
        if len(seq) >= ctx:
            seq, r = [], True
            resets += 1
        seq.append(t)
        return r
    for text in turns:
        ids = bt.encode(text)
        if seq and bt.bos >= 0 and ids and ids[0] == bt.bos:
            ids = ids[1:]
        for t in ids:
            feed(t)
        gen, reply = [], b""
        while len(gen) < maxgen:
            logits = re_.forward(m, seq, 0)[0]
            t = int(np.argmax(logits))
            if t == eos:
                break
            gen.append(t)
            reply += decode_tok(bt, t)
            feed(t)
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx))
    return out, resets
def main():
    a = sys.argv[1:]
    def opt(n, d, conv=str):
        if n in a:
            i = a.index(n); v = conv(a[i + 1]); del a[i:i + 2]; return v
        return d
    turns = opt("--turns", "hello", str).split("|")
    maxgen = opt("--maxgen", 8, int)
    timeout = opt("--timeout", 120, float)
    addr = opt("--model-addr", "0x00800000", str)
    want_reset = "--expect-reset" in a
    if want_reset:
        a.remove("--expect-reset")
    model, kernel = a[0], a[1]
    exp, nres = simulate(model, turns, maxgen)
    p = subprocess.Popen(["qemu-system-aarch64", "-M", "raspi3b", "-kernel", kernel, "-device",
                          f"loader,file={model},addr={addr},force-raw=on", "-serial", "stdio",
                          "-display", "none", "-monitor", "none"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(c) for c in iter(lambda: p.stdout.read(1), b"")], daemon=True).start()
    got = b""
    def wait_for(tail):
        nonlocal got
        end = time.time() + timeout
        while time.time() < end:
            try:
                got += q.get(timeout=0.2)
            except queue.Empty:
                continue
            if got.endswith(tail):
                return True
        return False
    ok = True
    def bad(msg):
        nonlocal ok
        ok = False
        print("FAIL " + msg)
    try:
        if not wait_for(b"\r\n> "):
            bad("no prompt")
        else:
            for t in turns:
                mark = len(got)
                p.stdin.write(t.encode() + b"\n"); p.stdin.flush()
                if not wait_for(b"\r\n> "):
                    bad(f"no prompt after turn {t!r}")
                    break
    finally:
        p.kill(); p.wait()
    txt = got
    if not re.search(rb"\r\nctx=0/%d\r\n" % exp[0]["ctx"], txt):
        bad(f"no initial ctx=0/{exp[0]['ctx']}")
    parts = txt.split(b"\r\n> ")[1:]            # one chunk per turn (echo, reply, trace, ctx)
    if len(parts) < len(turns):
        bad(f"{len(parts)} turn outputs, want {len(turns)}")
    prev = 0
    for i, (e, part) in enumerate(zip(exp, parts)):
        m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", part)
        m2 = re.search(rb"\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)(?:\r\n|$)", part)
        if not m1 or not m2 or m2.start() < m1.end():
            bad(f"turn {i}: no trace/status lines")
            continue
        pr = [int(x) for x in m1.group(1).split()]
        ge = [int(x) for x in m2.group(1).split()]
        pos, ctx = int(m2.group(2)), int(m2.group(3))
        reply = part[m1.end():m2.start()].replace(b"ctx full, reset\r\n", b"")
        if pr != e["prompt"]: bad(f"turn {i} prompt ids {pr} != ref {e['prompt']}")
        if ge != e["gen"]: bad(f"turn {i} gen ids {ge} != ref {e['gen']}")
        if pos != e["pos"] or ctx != e["ctx"]: bad(f"turn {i} ctx={pos}/{ctx} != ref {e['pos']}/{e['ctx']}")
        if reply != e["reply"]: bad(f"turn {i} reply {reply!r} != decoded ref {e['reply']!r}")
        if ok:
            print(f"PASS chat turn {i}: prompt {len(pr)} tokens, gen {len(ge)} tokens, ctx={pos}/{ctx}")
        prev = pos
    nseen = txt.count(b"ctx full, reset")
    if nseen != nres:
        bad(f"{nseen} resets, ref {nres}")
    if want_reset and nseen == 0:
        bad("expected a reset, none happened")
    if nseen:
        print(f"PASS chat resets: {nseen}")
    return 0 if ok else 1
sys.exit(main())
