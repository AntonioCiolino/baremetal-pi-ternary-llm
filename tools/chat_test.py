#!/usr/bin/env python3
"""Host-only driver for the chat test (tests/run-llmtests.sh, FEAT-006).
  chat_test.py MODEL.bin KERNEL.img --turns "text1|text2|..." [--maxgen N] [--timeout S]
  chat_test.py is-instruct MODEL.bin               (host only, exit 0 for an instruct model)
  chat_test.py stop-matters MODEL.bin --turns ... --maxgen N   (host only, exit 0 if the
              sentence stop changes the reply, 2 if not)
              [--model-addr 0x00800000] [--expect-reset] [--greedy-ref REF.txt]
Runs the kernel (built with -DCHAT_TRACE -DCHAT_MAXGEN=N) under QEMU raspi3b with the model at
the load address and the UART on pipes. Waits for the "> " prompt, types one line per turn,
parses the "CHAT prompt/gen" trace lines and "ctx=P/N" status lines, and compares them with a
host simulation (tools/ref_engine.py greedy over the same token stream, same reset rule: a
token fed at pos == ctx resets the context first). Also checks the printed reply equals the
decoded generated ids, that ctx=0/N is printed at start, and (--expect-reset) that at least
one 'ctx full, reset' occurred.
The simulation follows the reply rules in src/chat.S: repetition penalty 1.1 over the distinct
tokens of the last 64 context tokens, stop after the first sentence (a token starting with a
space after a token ending in . ! ?) or at a newline once text was printed, and "/clear"
turns that empty the context. --nopen / --nostop model kernels built with -DCHAT_NOPEN /
-DCHAT_NOSTOP.
Instruct models (header H_CHAT == 1) follow the other rules in src/chat.S (template, stop at eos or
the stop id, no sentence/newline stop, cap --maxgen-i, kernel -DCHAT_MAXGEN_I); the "CHAT gen"
ids include the stop id. Kernels built with -DCHAT_NOTMPL must not match."""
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
MAXGEN_I = 256                       # --maxgen-i (kernel -DCHAT_MAXGEN_I)
PEN = np.float32(1.1)
HIST = 64
def penalize(logits, seq):
    for t in set(seq[-HIST:]):
        if 0 <= t < len(logits):
            l = np.float32(logits[t])
            logits[t] = l * PEN if l <= 0 else l / PEN
def simulate(path, turns, maxgen, pen=True, stop=True):
    buf = open(path, "rb").read()
    m = re_.Model(buf)
    bt = rt.BlobTok(buf)
    if m.cfg.get("chat_kind"):
        return simulate_instruct(m, bt, turns, MAXGEN_I, pen)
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
        if text == "/clear":
            seq = []
            out.append(dict(clear=True, pos=0, ctx=ctx))
            continue
        ids = bt.encode(text)
        if seq and bt.bos >= 0 and ids and ids[0] == bt.bos:
            ids = ids[1:]
        for t in ids:
            feed(t)
        gen, reply = [], b""
        printed, pend = 0, False
        while len(gen) < maxgen:
            logits = np.array(re_.forward(m, seq, 0)[0], dtype=np.float32)
            if pen:
                penalize(logits, seq)
            t = int(np.argmax(logits))
            if t == eos:
                break
            d = decode_tok(bt, t)
            if stop and d:
                if printed and b"\n" in d:
                    break
                if pend and d[:1] == b" ":
                    break
            gen.append(t)
            reply += d
            if d:
                printed += sum(1 for c in d if c > 0x20)
                pend = d[-1:] in (b".", b"!", b"?")
            feed(t)
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx))
    return out, resets
def simulate_instruct(m, bt, turns, maxgen_i, pen=True):
    """Instruct models (header H_CHAT == 1): turn text = [separator when the context is not empty]
    + prefix + line + suffix from the model's template, BOS only at an empty context, no sentence or
    newline stop, generation ends at eos (not fed) or the stop id (fed, not printed, listed in gen)
    or after maxgen_i tokens. Same repetition penalty and reset rule as the continuation loop."""
    cfg = m.cfg
    ctx, eos, stop = cfg["ctx_len"], cfg["eos"], cfg["stop"]
    prefix, suffix, sep = [x.decode() for x in cfg["tmpl"]]
    seq, resets, out = [], 0, []
    ss = re_.Session(m)
    x = None
    def feed(t):
        nonlocal seq, resets, ss, x
        if len(seq) >= ctx:
            seq, ss = [], re_.Session(m)
            resets += 1
        seq.append(t)
        x = ss.step(t)
    for text in turns:
        if text == "/clear":
            seq, ss = [], re_.Session(m)
            out.append(dict(clear=True, pos=0, ctx=ctx))
            continue
        ids = bt.encode((sep if seq else "") + prefix + text + suffix)
        if seq and bt.bos >= 0 and ids and ids[0] == bt.bos:
            ids = ids[1:]
        for t in ids:
            feed(t)
        gen, reply = [], b""
        while len(gen) < maxgen_i:
            logits = np.array(ss.logits(x), dtype=np.float32)
            if pen:
                penalize(logits, seq)
            t = int(np.argmax(logits))
            if t == eos:
                break
            gen.append(t)
            if t == stop:
                feed(t)
                break
            reply += decode_tok(bt, t)
            feed(t)
        if len(gen) == maxgen_i and (not gen or gen[-1] != stop) and stop >= 0:
            gen.append(stop)                    # cap reached: the stop id is fed too (src/chat.S 75:)
            feed(stop)
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx))
    return out, resets
def is_instruct(path):
    return bool(re_.Model(open(path, "rb").read()).cfg.get("chat_kind"))
def main():
    a = sys.argv[1:]
    def opt(n, d, conv=str):
        if n in a:
            i = a.index(n); v = conv(a[i + 1]); del a[i:i + 2]; return v
        return d
    turns = opt("--turns", "hello", str).split("|")
    maxgen = opt("--maxgen", 8, int)
    global MAXGEN_I
    MAXGEN_I = opt("--maxgen-i", MAXGEN_I, int)
    timeout = opt("--timeout", 120, float)
    addr = opt("--model-addr", "0x00800000", str)
    flags = {}
    for f in ("--expect-reset", "--nopen", "--nostop"):
        flags[f] = f in a
        if flags[f]:
            a.remove(f)
    want_reset = flags["--expect-reset"]
    if a[0] == "is-instruct":                   # host only: exit 0 when the model is an instruct model
        return 0 if is_instruct(a[1]) else 1
    if a[0] == "stop-matters":                  # host only: does the stop rule change the reply?
        e1, _ = simulate(a[1], turns, maxgen)
        e2, _ = simulate(a[1], turns, maxgen, stop=False)
        same = [e.get("gen") for e in e1] == [e.get("gen") for e in e2]
        print("stop rule does not change the reply" if same else "stop rule changes the reply")
        return 2 if same else 0
    model, kernel = a[0], a[1]
    exp, nres = simulate(model, turns, maxgen, pen=not flags["--nopen"], stop=not flags["--nostop"])
    import struct, tempfile                     # CHATCFG1 block: caps read by CHAT_TRACE kernels (src/chat.S)
    cfg = tempfile.NamedTemporaryFile(prefix="chatcfg", suffix=".bin", delete=False)
    cfg.write(b"CHATCFG1" + struct.pack("<II", maxgen, MAXGEN_I)); cfg.close()
    p = subprocess.Popen(["qemu-system-aarch64", "-M", "raspi3b", "-kernel", kernel, "-device",
                          f"loader,file={model},addr={addr},force-raw=on", "-device",
                          f"loader,file={cfg.name},addr=0x1EFF0000,force-raw=on", "-serial", "stdio",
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
        os.unlink(cfg.name)
    txt = got
    if not re.search(rb"\r\nctx=0/%d\r\n" % exp[0]["ctx"], txt):
        bad(f"no initial ctx=0/{exp[0]['ctx']}")
    parts = txt.split(b"\r\n> ")[1:]            # one chunk per turn (echo, reply, trace, ctx)
    if len(parts) < len(turns):
        bad(f"{len(parts)} turn outputs, want {len(turns)}")
    prev = 0
    for i, (e, part) in enumerate(zip(exp, parts)):
        if e.get("clear"):
            if b"context cleared\r\nctx=0/%d" % e["ctx"] not in part:
                bad(f"turn {i}: /clear did not print 'context cleared' and ctx=0/{e['ctx']}")
            elif ok:
                print(f"PASS chat turn {i}: /clear, ctx=0/{e['ctx']}")
            prev = 0
            continue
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
