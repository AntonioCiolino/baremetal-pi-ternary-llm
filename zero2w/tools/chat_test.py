#!/usr/bin/env python3
"""Host-only driver for the chat test (tests/run-llmtests.sh, FEAT-006).
  chat_test.py MODEL.bin KERNEL.img --turns "text1|text2|..." [--maxgen N] [--timeout S]
  chat_test.py is-instruct MODEL.bin               (host only, exit 0 for an instruct model)
  chat_test.py selftest-tie                       (host only: the --tie-margin replay on a synthetic trace)
  --tie-margin M  (real models) replay the kernel's tokens: accept a divergence from the reference
              only when its top-2 logit gap is < M and the kernel token is the runner-up (prints
              NEARTIE lines); default 0 = exact comparison with the simulation.
  --replay    replay the kernel's tokens through the reference even for exact runs; needed when
              the turns use /temp > 0 (each sampled token must be in the reference top-k)
  --expect-same i,j / --expect-varied i,j,...  compare generation turns (sampling tests)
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
LOOP_N = 16                             # src/chat.S loop guard (instruct replies)
def loop_hit(gen):
    """src/chat.S chat_loopchk: the last LOOP_N ids equal LOOP_N ids that start earlier."""
    n = len(gen)
    if n < LOOP_N + 1:
        return False
    tail = gen[n - LOOP_N:]
    return any(gen[j:j + LOOP_N] == tail for j in range(n - LOOP_N))
def penalize(logits, seq):
    for t in set(seq[-HIST:]):
        if 0 <= t < len(logits):
            l = np.float32(logits[t])
            logits[t] = l * PEN if l <= 0 else l / PEN
def is_cmd(t):
    """Console lines the kernel handles itself (no model reply, no CHAT trace)."""
    return (t in ("/clear", "/time", "/system") or t.startswith("/system ")
            or any(t == c or t.startswith(c + " ") for c in ("/temp", "/topk", "/seed"))
            or is_cli(t))
def is_cli(t):
    """Commands handled by helper.S: no ctx= line after them. Only /bench and a /reboot with a bad
    argument are usable in tests (a valid /reboot resets the machine)."""
    return t in ("/bench", "/model") or t.startswith("/reboot ") or t.startswith("/model ")
SAMP_USE = b"usage: /temp [0..2.00] (0 = greedy), /topk [1..64], /seed N"
def parse_num(a):
    """src/chat.S chat_parse_num: -> (value * 100, had a dot) or None"""
    m = re.fullmatch(r"(\d+)(?:\.(\d{0,2}))?", a)
    if not m:
        return None
    return int(m.group(1)) * 100 + int((m.group(2) or "").ljust(2, "0")), m.group(2) is not None
class SysState:
    """System prompt state of src/chat.S: supported when the template blob has a system turn
    (strings 4-6), starts as the model's default prompt, changed by /system lines."""
    def __init__(self, cfg):
        s = cfg.get("sys") if cfg.get("chat_kind") else None
        self.ok = s is not None
        self.sp, self.ss, d = (x.decode() for x in s) if s else ("", "", "")
        self.text = d
        self.timing = False
        self.temp, self.topk = 0, 40        # sampler (src/chat.S chat_samp); temp in hundredths
    def samp_line(self):
        return (b"sampling temp=%d.%02d topk=%d" % (self.temp // 100, self.temp % 100, self.topk)
                + (b" (greedy)" if self.temp == 0 else b""))
    def command(self, t):
        """-> (empties the context, bytes the kernel prints)"""
        if t == "/bench":
            return False, b"bench: done"
        if t.startswith("/reboot "):
            return False, b"usage: /reboot [0..62]"
        if t == "/model":
            return False, b"models: falcon (partition 1, default), bitnet (2), trilm560 (3), trilm830 (5); /model NAME reboots into it"
        if t.startswith("/model "):
            return False, b"unknown model; /model lists them"
        for c in ("/temp", "/topk", "/seed"):
            if t == c or t.startswith(c + " "):
                if t == c:
                    return False, SAMP_USE if c == "/seed" else self.samp_line()
                v = parse_num(t[6:])
                if v is None:
                    return False, SAMP_USE
                n, dot = v
                if c == "/temp":
                    if n > 200:
                        return False, SAMP_USE
                    self.temp = n
                    return False, self.samp_line()
                if dot:
                    return False, SAMP_USE
                if c == "/topk":
                    if not 1 <= n // 100 <= 64:
                        return False, SAMP_USE
                    self.topk = n // 100
                    return False, self.samp_line()
                return False, b"seed set"
        if t == "/clear":
            return True, b"context cleared"
        if t == "/time":
            self.timing = not self.timing
            return False, b"timing on" if self.timing else b"timing off"
        if not self.ok:
            return False, b"system prompt not supported by this model"
        arg = t[8:]
        if not arg:
            return False, b"system: " + (self.text.encode() or b"(none)")
        self.text = "" if arg == "off" else arg
        return True, b"system prompt off, context cleared" if arg == "off" else b"system prompt set, context cleared"
    def head(self):
        """text fed before the first user turn of an empty context"""
        return self.sp + self.text + self.ss if self.ok and self.text else ""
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
    sst = SysState(m.cfg)
    for text in turns:
        if is_cmd(text):
            clr, msg = sst.command(text)
            if clr:
                seq = []
            out.append(dict(cmd=True, expect=msg, clears=clr, pos=0 if clr else len(seq), ctx=ctx))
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
            if loop_hit(gen):
                break                           # loop guard (src/chat.S chat_loopchk)
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx, timing=sst.timing))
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
    sst = SysState(cfg)
    for text in turns:
        if is_cmd(text):
            clr, msg = sst.command(text)
            if clr:
                seq, ss = [], re_.Session(m)
            out.append(dict(cmd=True, expect=msg, clears=clr, pos=0 if clr else len(seq), ctx=ctx))
            continue
        ids = bt.encode((sep if seq else sst.head()) + prefix + text + suffix)
        if seq and bt.bos >= 0 and ids and ids[0] == bt.bos:
            ids = ids[1:]
        for t in ids:
            feed(t)
        gen, reply, looped = [], b"", False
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
            if loop_hit(gen):
                looped = True                   # loop guard: ends like the cap
                break
        if (len(gen) == maxgen_i or looped) and (not gen or gen[-1] != stop) and stop >= 0:
            gen.append(stop)                    # cap reached: the stop id is fed too (src/chat.S 75:)
            feed(stop)
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx, timing=sst.timing))
    return out, resets
class RealEnv:
    """Adapter of a packed model file for follow(): ids, template and an incremental session."""
    def __init__(self, path):
        buf = open(path, "rb").read()
        self.m, self.bt = re_.Model(buf), rt.BlobTok(buf)
        c = self.m.cfg
        self.ctx, self.eos, self.bos = c["ctx_len"], c["eos"], self.bt.bos
        self.cfg = c
        self.instruct = bool(c.get("chat_kind"))
        self.stop = c["stop"] if self.instruct else -1
        self.tmpl = [x.decode() for x in c["tmpl"]] if self.instruct else ["", "", ""]
    def encode(self, text): return self.bt.encode(text)
    def decode(self, t): return decode_tok(self.bt, t)
    def session(self): return re_.Session(self.m)
def follow(env, turns, kernel, maxgen, maxgen_i, margin, pen=True, stop=True):
    """Replay the kernel's own tokens through the reference (src/chat.S reply rules). `kernel` is
    one dict(gen=[ids]) per turn in `turns` that is not /clear. At
    each generated step the kernel token must be the reference argmax, or, when the reference
    top-2 gap is below `margin`, one of the top-2. The reference then continues from the kernel's
    choice. A kernel reply that ends where the rules would not is accepted under the same tie
    rule. Returns (exp list as simulate(), resets, neartie lines, errors)."""
    ctx, eos, stp = env.ctx, env.eos, env.stop
    prefix, suffix, sep = env.tmpl
    seq, resets, out, ties, errs = [], 0, [], [], []
    ss = env.session()
    x = None
    def feed(t):
        nonlocal seq, resets, ss, x
        if len(seq) >= ctx:
            seq, ss = [], env.session()
            resets += 1
        seq.append(t)
        x = ss.step(t)
    cap = maxgen_i if env.instruct else maxgen
    ti = 0
    sst = SysState(env.cfg)
    for turn, text in enumerate(turns):
        if is_cmd(text):
            clr, msg = sst.command(text)
            if clr:
                seq, ss = [], env.session()
            out.append(dict(cmd=True, expect=msg, clears=clr, pos=0 if clr else len(seq), ctx=ctx))
            continue
        kg = kernel[ti]["gen"]; ti += 1
        ids = env.encode((sep if seq else sst.head()) + prefix + text + suffix) if env.instruct else env.encode(text)
        if seq and env.bos >= 0 and ids and ids[0] == env.bos:
            ids = ids[1:]
        for t in ids:
            feed(t)
        gen, reply, i = [], b"", 0
        printed, pend = 0, False
        def ends(t):                        # would token t end the reply (not fed, not in gen)?
            if t == eos:
                return True
            if env.instruct or not stop:
                return False
            d = env.decode(t)
            return bool(d) and ((printed and b"\n" in d) or (pend and d[:1] == b" "))
        while len(gen) < cap:
            lg = np.array(ss.logits(x), dtype=np.float32)
            if pen:
                penalize(lg, seq)
            o = np.argsort(-lg, kind="stable")[:max(2, sst.topk)]
            t1, t2 = int(o[0]), int(o[1])
            gap = float(lg[t1] - lg[t2])
            k = kg[i] if i < len(kg) else None
            topk = [int(v) for v in o[:sst.topk]] if sst.temp else None
            if topk is not None:            # sampling: any of the top-k is a valid choice
                if k is None:
                    if any(ends(t) for t in topk):
                        break
                    errs.append(f"turn {turn} step {len(gen)}: kernel ended the reply, no top-{sst.topk} token ends it")
                    break
                if k not in topk:
                    errs.append(f"turn {turn} step {len(gen)}: sampled token {k} not in the reference top-{sst.topk}")
                    break
                t1 = k                      # continue below as if it were the argmax
            if k is None:                   # the kernel ended the reply here
                if ends(t1):
                    break
                if gap < margin and ends(t2):
                    ties.append(f"NEARTIE turn {turn} step {len(gen)} margin {gap:.4f}")
                    break
                errs.append(f"turn {turn} step {len(gen)}: kernel ended the reply, reference continues with {t1} (gap {gap:.4f})")
                break
            if k != t1:
                if gap < margin and k == t2:
                    ties.append(f"NEARTIE turn {turn} step {len(gen)} margin {gap:.4f}")
                else:
                    errs.append(f"turn {turn} step {len(gen)}: kernel token {k}, reference {t1}/{t2} gap {gap:.4f}")
                    break
            i += 1
            gen.append(k)
            if env.instruct:
                if k == stp:
                    feed(k)
                    break
                reply += env.decode(k)
                feed(k)
                if loop_hit(gen):
                    break                   # loop guard: ends like the cap (stop id below)
                continue
            if k == eos or ends(k):         # the kernel would not have emitted it
                errs.append(f"turn {turn} step {len(gen) - 1}: kernel token {k} should end the reply")
                break
            d = env.decode(k)
            reply += d
            if d:
                printed += sum(1 for c in d if c > 0x20)
                pend = d[-1:] in (b".", b"!", b"?")
            feed(k)
            if loop_hit(gen):
                break                       # loop guard ends a continuation reply
        if len(gen) >= cap or (env.instruct and gen and gen[-1] != stp and loop_hit(gen)):
            if env.instruct and stp >= 0 and (not gen or gen[-1] != stp):
                if i < len(kg) and kg[i] == stp:
                    i += 1
                    gen.append(stp)
                    feed(stp)
                else:
                    errs.append(f"turn {turn}: cap reached, the stop id was not fed")
        if i != len(kg):
            errs.append(f"turn {turn}: kernel gen has {len(kg)} tokens, replay consumed {i}")
        out.append(dict(prompt=ids, gen=gen, reply=reply, pos=len(seq), ctx=ctx, timing=sst.timing))
        if errs:
            break
    return out, resets, ties, errs
def selftest_tie():
    """Host-only: synthetic 6-token model whose logits depend on the last token. After token 1 the
    reference prefers 2 over 3 by 0.04; the 'kernel' picks 3. Margin 0.1 accepts, margin 0 rejects."""
    table = {0: [0, 9, 1, 0, 0, 0], 1: [0, 0, 5.00, 4.96, 0, 0], 2: [0, 0, 0, 0, 9, 0], 3: [0, 0, 0, 0, 9, 0],
             4: [9, 0, 0, 0, 0, 0]}
    class S:
        def step(self, t): return t
        def logits(self, x): return table[x]
    class E:
        ctx, eos, bos, instruct, stop, tmpl, cfg = 64, 5, -1, False, -1, ["", "", ""], {}
        def encode(self, text): return [0]
        def decode(self, t): return b"x"
        def session(self): return S()
    kern = [dict(gen=[1, 3, 4])]        # reference argmax would be 1, 2, 4
    res = {}
    for m in (0.1, 0.0):
        _, _, ties, errs = follow(E(), ["a"], kern, 3, 3, m)
        res[m] = (len(ties), len(errs))
    print("selftest-tie: margin 0.1 ->", res[0.1], "margin 0 ->", res[0.0], "(neartie, errors)")
    ok = res[0.1] == (1, 0) and res[0.0][1] >= 1
    print("PASS selftest-tie" if ok else "FAIL selftest-tie")
    return 0 if ok else 1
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
    margin = opt("--tie-margin", 0.0, float)   # > 0: replay the kernel's tokens, accept near ties (real models)
    timeout = opt("--timeout", 120, float)
    addr = opt("--model-addr", "0x00800000", str)
    flags = {}
    same = opt("--expect-same", "", str)      # "i,j": generation turns i and j must be identical
    varied = opt("--expect-varied", "", str)  # "i,j,...": not all identical (sampling varies)
    for f in ("--expect-reset", "--nopen", "--nostop", "--replay"):
        flags[f] = f in a
        if flags[f]:
            a.remove(f)
    want_reset = flags["--expect-reset"]
    if a[0] == "is-instruct":                   # host only: exit 0 when the model is an instruct model
        return 0 if is_instruct(a[1]) else 1
    if a[0] == "selftest-tie":
        return selftest_tie()
    if a[0] == "stop-matters":                  # host only: does the stop rule change the reply?
        e1, _ = simulate(a[1], turns, maxgen)
        e2, _ = simulate(a[1], turns, maxgen, stop=False)
        same = [e.get("gen") for e in e1] == [e.get("gen") for e in e2]
        print("stop rule does not change the reply" if same else "stop rule changes the reply")
        return 2 if same else 0
    model, kernel = a[0], a[1]
    if margin <= 0 and not flags["--replay"]:
        exp, nres = simulate(model, turns, maxgen, pen=not flags["--nopen"], stop=not flags["--nostop"])
    else:
        exp = nres = None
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
    if exp is None:                             # --tie-margin: replay the kernel's tokens
        kern = [dict(gen=[int(x) for x in g.split()]) for g in re.findall(rb"\r\nCHAT gen:([ 0-9]*)\r\n", txt)]
        if len(kern) != sum(1 for t in turns if not is_cmd(t)):
            bad(f"{len(kern)} gen traces, want {sum(1 for t in turns if not is_cmd(t))}")
            return 1
        exp, nres, ties, errs = follow(RealEnv(model), turns, kern, maxgen, MAXGEN_I, margin,
                                       pen=not flags["--nopen"], stop=not flags["--nostop"])
        for t in ties:
            print(t)
        for e in errs:
            bad(e)
        if errs:
            return 1
    if not re.search(rb"\r\nctx=0/%d\r\n" % exp[0]["ctx"], txt):
        bad(f"no initial ctx=0/{exp[0]['ctx']}")
    parts = txt.split(b"\r\n> ")[1:]            # one chunk per turn (echo, reply, trace, ctx)
    if len(parts) < len(turns):
        bad(f"{len(parts)} turn outputs, want {len(turns)}")
    prev = 0
    for i, (e, part) in enumerate(zip(exp, parts)):
        if e.get("cmd"):
            want = e["expect"] + (b"" if is_cli(turns[i]) else b"\r\nctx=%d/%d" % (e["pos"], e["ctx"]))
            if want not in part:
                bad(f"turn {i}: {turns[i]!r} printed {part[-160:]!r}, want {want!r}")
            elif ok:
                print(f"PASS chat turn {i}: {turns[i][:30]}, ctx={e['pos']}/{e['ctx']}")
            prev = e["pos"]
            continue
        m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", part)
        m2 = re.search(rb"\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)(?:\r\n|$)", part)
        if not m1 or not m2 or m2.start() < m1.end():
            bad(f"turn {i}: no trace/status lines")
            continue
        pr = [int(x) for x in m1.group(1).split()]
        ge = [int(x) for x in m2.group(1).split()]
        pos, ctx = int(m2.group(2)), int(m2.group(3))
        reply = part[m1.end():m2.start()].replace(b"ctx full, reset\r\n", b"").replace(b"\r\n", b"\n")  # kernel sends model LF as CRLF
        if pr != e["prompt"]: bad(f"turn {i} prompt ids {pr} != ref {e['prompt']}")
        if ge != e["gen"]: bad(f"turn {i} gen ids {ge} != ref {e['gen']}")
        if pos != e["pos"] or ctx != e["ctx"]: bad(f"turn {i} ctx={pos}/{ctx} != ref {e['pos']}/{e['ctx']}")
        if reply != e["reply"]: bad(f"turn {i} reply {reply!r} != decoded ref {e['reply']!r}")
        tl = re.search(rb"ctx=\d+/\d+\r\ntime: prompt (\d+) tok \d+ ms, reply (\d+) tok \d+ ms, \d+\.\d tok/s", part)
        if e.get("timing"):
            if not tl or int(tl.group(1)) != len(pr) or int(tl.group(2)) != len(ge):
                bad(f"turn {i}: no or wrong timing line (want prompt {len(pr)} tok, reply {len(ge)} tok)")
            if not re.search(rb"tok/s\r\nprof: forward \d+ ms = ternary \d+ \+ attention \d+ \+ head \d+ \+ rest \d+, outside forward \d+ ms", part):
                bad(f"turn {i}: no profile line after the timing line")
        elif b"time: prompt" in part:
            bad(f"turn {i}: timing line printed while /time is off")
        if ok:
            print(f"PASS chat turn {i}: prompt {len(pr)} tokens, gen {len(ge)} tokens, ctx={pos}/{ctx}"
                  + (" (timing line ok)" if e.get("timing") else ""))
        prev = pos
    gens = [[int(x) for x in g.split()] for g in re.findall(rb"\r\nCHAT gen:([ 0-9]*)\r\n", txt)]
    if same:
        i, j = (int(v) for v in same.split(","))
        if gens[i] != gens[j]:
            bad(f"gen {i} {gens[i]} != gen {j} {gens[j]} (same seed and context)")
        else:
            print(f"PASS chat same seed repeats: gen {i} == gen {j}")
    if varied:
        ix = [int(v) for v in varied.split(",")]
        if len({tuple(gens[v]) for v in ix}) < 2:
            bad(f"gens {ix} all identical: sampling did not vary")
        else:
            print(f"PASS chat sampling varies: {len({tuple(gens[v]) for v in ix})} distinct of {len(ix)}")
    nseen = txt.count(b"ctx full, reset")
    if nseen != nres:
        bad(f"{nseen} resets, ref {nres}")
    if want_reset and nseen == 0:
        bad("expected a reset, none happened")
    if nseen:
        print(f"PASS chat resets: {nseen}")
    return 0 if ok else 1
sys.exit(main())
