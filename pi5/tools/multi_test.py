#!/usr/bin/env python3
"""Host-only driver for the multi-model test (tests/run-llmtests.sh group multi, FEAT-003).
  multi_test.py KERNEL --models a.bin,b.bin[,c.bin] --script "line|line|..." [--names n1,n2,..]
                [--maxgen N] [--maxgen-i N] [--bad-second] [--timeout S]
Chains the model files back to back (each zero padded to a 2 MiB multiple, names written to header
192; an empty name leaves the file's own), loads the chain at MODEL_BASE in QEMU (UART on pipes,
kernel built with -DNO_SELFTEST -DCHAT_TRACE) and types the script. Script lines are chat lines or
console commands; "/model ..." lines go to the slot logic, every other line goes to the model that is
active at that point. The expected output of each model is the single-model host simulation
(tools/chat_test.py simulate) over only that model's own lines, so a conversation must be identical
whether or not other models were used in between: prompt ids, generated ids, ctx=P/N and reply text
of every turn, the "/model" listing (name, (active), saved ctx=P/N of every slot) and the
"model: NAME" lines after a switch. --bad-second corrupts the second header (version 0): the boot
must print "MODEL invalid at slot 1" and only the first model exists."""
import os, re, subprocess, sys, tempfile, threading, queue, time, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_test as ct
import ref_engine as re_
MB2 = 1 << 21
USAGE = b"usage: /model [N|NAME]"
def padded(buf):
    return buf + bytes(-len(buf) % MB2)
def named(buf, name):
    if not name:
        return buf
    b = bytearray(buf)
    b[192:224] = name.encode().ljust(32, b"\0")
    return bytes(b)
def main():
    a = sys.argv[1:]
    def opt(n, d, conv=str):
        if n in a:
            i = a.index(n); v = conv(a[i + 1]); del a[i:i + 2]; return v
        return d
    paths = opt("--models", "", str).split(",")
    names = opt("--names", "", str).split(",") if "--names" in a else [""] * len(paths)
    script = opt("--script", "", str).split("|")
    maxgen = opt("--maxgen", 8, int)
    ct.MAXGEN_I = opt("--maxgen-i", 12, int)
    timeout = opt("--timeout", 120, float)
    bad = "--bad-second" in a
    if bad:
        a.remove("--bad-second")
    kernel = a[0]
    import mmap     # mapped, not read: the real 7B + 4B chain is 6.4 GB
    fhs = [open(p, "rb") for p in paths]
    bufs = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in fhs]
    nm = [n or (re_.Model(b).cfg.get("name") or f"model{i}") for i, (n, b) in enumerate(zip(names, bufs))]
    # Each model is loaded at its 2 MiB-aligned place in the chain. Unchanged files are loaded from where they
    # are (tools/qemu_load.py cuts files over 1 GiB into pieces); a renamed or corrupted one goes through a temp copy.
    import qemu_load
    base = int(os.environ.get("TERN_MODEL_BASE", "0x00800000"), 0)
    devs, temps, off = [], [], 0
    for i, (b, n) in enumerate(zip(bufs, names)):
        src = paths[i]
        if n or (bad and i == 1):
            b = named(b, n)
            if bad and i == 1:
                b = b[:8] + struct.pack("<I", 0) + b[12:]          # version 0: model_check rejects it
            t = tempfile.NamedTemporaryFile(prefix="chain", suffix=".bin", delete=False)
            t.write(b); t.close()
            temps.append(t.name)
            src = t.name
        devs += qemu_load.loader_args(src, base + off)
        off += len(b) + (-len(b) % MB2)
    if bad:
        nm = nm[:1]
        paths = paths[:1]
    nmod = len(nm)
    ctxs = [re_.Model(b).cfg["ctx_len"] for b in bufs[:nmod]]
    # pass 1: which model gets which line
    act = 0
    plan, turns = [], [[] for _ in range(nmod)]
    for ln in script:
        if ln == "/model" or ln.startswith("/model "):
            arg = ln[7:]
            tgt = None
            if arg.isdigit() and int(arg) < nmod:
                tgt = int(arg)
            elif arg in nm:
                tgt = nm.index(arg)
            plan.append(("model", arg, tgt))
            if tgt is not None:
                act = tgt
        else:
            plan.append(("line", act, len(turns[act])))
            turns[act].append(ln)
    exps = []
    for m in range(nmod):
        e, nres = ct.simulate(paths[m], turns[m], maxgen) if turns[m] else ([], 0)
        exps.append(e)
    cfg = tempfile.NamedTemporaryFile(prefix="chatcfg", suffix=".bin", delete=False)
    cfg.write(b"CHATCFG1" + struct.pack("<II", maxgen, ct.MAXGEN_I)); cfg.close()
    qemu_args = os.environ.get("TERN_QEMU_ARGS", "-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G").split()
    addr = os.environ.get("TERN_MODEL_BASE", "0x00800000")
    cfg_addr = os.environ.get("TERN_CFG_ADDR", "0x1EFF0000")
    p = subprocess.Popen(["qemu-system-aarch64", *qemu_args, "-kernel", kernel,
                          *devs,
                          "-device", f"loader,file={cfg.name},addr={cfg_addr},force-raw=on",
                          "-serial", "stdio", "-display", "none", "-monitor", "none"],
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
    def fail(msg):
        nonlocal ok
        ok = False
        print("FAIL " + msg)
    chunks = []
    try:
        if not wait_for(b"\r\n> "):
            fail("no prompt")
        else:
            for ln in script:
                mark = len(got)
                p.stdin.write(ln.encode() + b"\n"); p.stdin.flush()
                if not wait_for(b"\r\n> "):
                    fail(f"no prompt after {ln!r}")
                    break
                chunks.append(got[mark:])
    finally:
        p.kill(); p.wait()
        os.unlink(cfg.name)
        for t in temps:
            os.unlink(t)
    boot = got.split(b"\r\n> ")[0]
    if bad:
        if b"MODEL invalid at slot 1" not in boot:
            fail("no 'MODEL invalid at slot 1' at boot")
        else:
            print("PASS multi: invalid second header reported")
    elif b"MODEL invalid" in boot:
        fail("unexpected MODEL invalid at boot")
    if not re.search(rb"\r\nctx=0/%d$" % ctxs[0], boot):
        fail(f"no initial ctx=0/{ctxs[0]}")
    act, last = 0, [0] * nmod
    for i, (ln, ch) in enumerate(zip(script, chunks)):
        kind = plan[i]
        if kind[0] == "model":
            arg, tgt = kind[1], kind[2]
            if ln == "/model":
                want = b"".join(b"%d %s%s ctx=%d/%d\r\n" % (m, nm[m].encode(), b" (active)" if m == act else b"", last[m], ctxs[m])
                                for m in range(nmod))
            elif tgt is None:
                want = USAGE
            else:
                act = tgt
                want = b"model: %s\r\nctx=%d/%d" % (nm[tgt].encode(), last[tgt], ctxs[tgt])
            if want not in ch:
                fail(f"step {i} {ln!r}: printed {ch[-200:]!r}, want {want!r}")
            else:
                print(f"PASS multi step {i}: {ln}")
            continue
        m, k = kind[1], kind[2]
        e = exps[m][k]
        if e.get("cmd"):
            want = e["expect"] + (b"" if ct.is_cli(ln) else b"\r\nctx=%d/%d" % (e["pos"], e["ctx"]))
            if want not in ch:
                fail(f"step {i} model {nm[m]} {ln!r}: printed {ch[-160:]!r}, want {want!r}")
            else:
                print(f"PASS multi step {i}: [{nm[m]}] {ln}")
            last[m] = e["pos"]
            continue
        m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", ch)
        m2 = re.search(rb"\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)(?:\r\n|$)", ch)
        if not m1 or not m2 or m2.start() < m1.end():
            fail(f"step {i}: no trace/status lines")
            continue
        pr = [int(x) for x in m1.group(1).split()]
        ge = [int(x) for x in m2.group(1).split()]
        pos, ctx = int(m2.group(2)), int(m2.group(3))
        reply = ch[m1.end():m2.start()].replace(b"ctx full, reset\r\n", b"").replace(b"\r\n", b"\n")  # model LF is sent as CRLF
        bad_ = []
        if pr != e["prompt"]: bad_.append(f"prompt ids {pr} != ref {e['prompt']}")
        if ge != e["gen"]: bad_.append(f"gen ids {ge} != ref {e['gen']}")
        if pos != e["pos"] or ctx != e["ctx"]: bad_.append(f"ctx={pos}/{ctx} != ref {e['pos']}/{e['ctx']}")
        if reply != e["reply"]: bad_.append(f"reply {reply!r} != ref {e['reply']!r}")
        if bad_:
            fail(f"step {i} model {nm[m]} {ln!r}: " + "; ".join(bad_))
        else:
            print(f"PASS multi step {i}: [{nm[m]}] prompt {len(pr)} tokens, gen {len(ge)} tokens, ctx={pos}/{ctx}")
        last[m] = e["pos"]
    return 0 if ok else 1
sys.exit(main())
