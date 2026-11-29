#!/usr/bin/env python3
"""Host-only driver for the FIM tests (tests/run-llmtests.sh group fim, FEAT-004 of pi5-qwen-coder).
  fim_test.py KERNEL MODEL.bin [--client] [--unsupported] [--maxgen N] [--timeout S]
KERNEL is built with -DNO_SELFTEST -DCHAT_TRACE (the "CHAT prompt/gen" lines list the ids). MODEL is a
chat-kind-2 file (tiny-fim) or, with --unsupported, any other model: "/fim" must then print
"fim not supported by this model" and read nothing.
Default run (stdio serial on pipes): the block cases below. For every block the expected output is the host
reference: the block is normalised (CR, LF, CR LF -> LF, tab kept, other control bytes and DEL dropped),
split at the first <CURSOR>, assembled as <|fim_prefix|>pre<|fim_suffix|>suf<|fim_middle|>, encoded with the
model's own tokenizer (tools/ref_tokenizer.py) and decoded greedily with tools/ref_engine.py (no repetition
penalty) until eos, H_STOP, an id >= H_STOPMIN1-1, the context end or /fimmax tokens. The kernel's prompt ids,
generated ids and printed text must be identical, FIM-BEGIN/FIM-END must frame the text, and ctx=0/N must
follow (stateless). At least one case must end on a stop id and one on the cap, so both rules are tested.
Also: /fimmax show/set/usage, a block over 16384 bytes (message, no fault, the loop still works), a prompt
longer than the context (message), and an ordinary line afterwards (continuation path of a kind-2 model).
--real-client: the same with a real model file: Python source, cursor on the empty line after 'def mul(a, b):', FIM_REAL_MAX tokens (default 8),
only the completion is compared (the host reference is tools/ref_engine.py on the packed file; slow for 7B).
--client: the kernel's UART is a TCP server socket (-serial tcp:...,server,nowait) and tools/pi5_client.py
complete / chat talk to it over socket://; its output must equal the host reference."""
import os, re, socket, subprocess, sys, tempfile, threading, queue, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qemu_load
import modelfile as mf, ref_engine as re_, ref_tokenizer as rt
import chat_test as ct
HERE = os.path.dirname(os.path.abspath(__file__))
FIM_BUF = 16384
CURSOR = "<CURSOR>"

def normalize(raw):
    """What the kernel keeps of the bytes typed between '/fim' and the '/end' line."""
    out, prev_cr = bytearray(), False
    for b in raw:
        was_cr, prev_cr = prev_cr, False
        if b == 10:
            if was_cr:
                continue
            out.append(10)
        elif b == 13:
            prev_cr = True
            out.append(10)
        elif b == 9 or (b >= 32 and b != 127):
            out.append(b)
    return bytes(out)

class Ref:
    def __init__(self, path):
        buf = open(path, "rb").read()
        self.m, self.bt = re_.Model(buf), rt.BlobTok(buf)
        c = self.m.cfg
        self.ctx, self.eos, self.stop, self.stopmin1 = c["ctx_len"], c["eos"], c["stop"], c["stop_min1"]
        self.tmpl = [x.decode() for x in c["tmpl"]]
    def prompt_text(self, block):
        t = block.decode("utf-8", "replace")
        i = t.find(CURSOR)
        pre, suf = (t, "") if i < 0 else (t[:i], t[i + len(CURSOR):])
        return self.tmpl[0] + pre + self.tmpl[1] + suf + self.tmpl[2]
    def complete(self, block, maxgen):
        """-> (prompt ids, generated ids, text bytes, why) why = 'stop' | 'cap' | 'ctx'"""
        ids = self.bt.encode(self.prompt_text(block))
        if self.bt.bos >= 0:
            ids = [self.bt.bos] + ids
        if len(ids) >= self.ctx:
            return ids, None, None, "toolong"
        ss = re_.Session(self.m)
        lg = ss.feed(ids)
        pos, gen, text, why = len(ids), [], b"", "cap"
        while True:
            if len(gen) >= maxgen:
                why = "cap"
                break
            if pos >= self.ctx:
                why = "ctx"
                break
            t = int(np.argmax(np.array(lg, dtype=np.float32)))
            if t == self.eos or t == self.stop or (self.stopmin1 and t >= self.stopmin1 - 1):
                why = "stop"
                break
            gen.append(t)
            text += ct.decode_tok(self.bt, t)
            lg = ss.feed([t])
            pos += 1
        return ids, gen, text, why

class Qemu:
    def __init__(self, kernel, model, serial="stdio", timeout=60):
        self.timeout = timeout
        args = os.environ.get("TERN_QEMU_ARGS", "-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G").split()
        addr = os.environ.get("TERN_MODEL_BASE", "0x00800000")
        cfg_addr = os.environ.get("TERN_CFG_ADDR", "0x1EFF0000")
        self.cfg = tempfile.NamedTemporaryFile(prefix="chatcfg", suffix=".bin", delete=False)
        import struct
        self.cfg.write(b"CHATCFG1" + struct.pack("<II", 8, 12)); self.cfg.close()
        self.p = subprocess.Popen(["qemu-system-aarch64", *args, "-kernel", kernel,
                                   *qemu_load.loader_args(model, int(addr, 0)),
                                   "-device", f"loader,file={self.cfg.name},addr={cfg_addr},force-raw=on",
                                   "-serial", serial, "-display", "none", "-monitor", "none"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.q = queue.Queue()
        if serial == "stdio":
            threading.Thread(target=lambda: [self.q.put(c) for c in iter(lambda: self.p.stdout.read(1), b"")],
                             daemon=True).start()
        self.got = b""
    def wait_for(self, tail):
        end = time.time() + self.timeout
        while time.time() < end:
            try:
                self.got += self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.got.endswith(tail):
                return True
        return False
    def send(self, data):
        for i in range(0, len(data), 512):
            self.p.stdin.write(data[i:i + 512]); self.p.stdin.flush()
    def close(self):
        self.p.kill(); self.p.wait()
        os.unlink(self.cfg.name)

ok = True
def fail(msg):
    global ok
    ok = False
    print("FAIL " + msg)

# Blocks of the default run: (name, raw bytes typed after /fim, maxgen).
def cases():
    return [
        ("marker", b"the world <CURSOR> in a\n", 8),
        ("marker mid line", b"in the <CURSOR>ing of", 8),
        ("no marker", b"the world in a\nof the", 8),
        ("empty block", b"", 8),
        ("raw bytes", b"the\tworld\r\n\x01\x1b in <CURSOR>\r a\x7f\n\n", 8),
        ("non-ascii", "the w\u00f6rld <CURSOR> \u00e9 in".encode(), 8),
        ("two markers", b"in a <CURSOR> the <CURSOR> world", 8),
        ("long cap", b"of the <CURSOR> in a world", 40),
        ("cap 1", b"the world <CURSOR>", 1),
    ]

def run_blocks(a):
    kernel, model = a[0], a[1]
    ref = Ref(model)
    qm = Qemu(kernel, model, timeout=float(os.environ.get("CHAT_T_TIMEOUT", "60")))
    ctxn = ref.ctx
    why_seen = set()
    try:
        if not qm.wait_for(b"\r\n> "):
            fail("no prompt at boot")
            return
        if not re.search(rb"\r\nctx=0/%d\r\n" % ctxn, qm.got):
            fail(f"no initial ctx=0/{ctxn}")
        def line(txt, tail=b"\r\n> "):
            mark = len(qm.got)
            qm.send(txt.encode() + b"\n")
            if not qm.wait_for(tail):
                fail(f"no prompt after {txt!r}")
                return None
            return qm.got[mark:]
        # /fimmax
        out = line("/fimmax")
        if out is not None and b"fimmax=256\r\n" not in out:
            fail(f"/fimmax printed {out!r}")
        for bad in ("/fimmax 0", "/fimmax x", "/fimmax 99999", "/fimmax 1.5"):
            out = line(bad)
            if out is not None and b"usage: /fimmax [N]" not in out:
                fail(f"{bad!r} printed {out!r}")
        if ok:
            print("PASS fim /fimmax show and usage")
        for name, raw, maxgen in cases():
            out = line(f"/fimmax {maxgen}")
            if out is None or f"fimmax={maxgen}\r\n".encode() not in out:
                fail(f"{name}: /fimmax {maxgen} printed {out!r}")
                return
            mark = len(qm.got)
            qm.send(b"/fim\n")
            if not qm.wait_for(b"FIM-READY\r\n"):
                fail(f"{name}: no FIM-READY")
                return
            qm.send(raw + b"\n/end\n")
            if not qm.wait_for(b"\r\n> "):
                fail(f"{name}: no prompt after the block")
                return
            part = qm.got[mark:]
            block = normalize(raw)
            ids, gen, text, why = ref.complete(block, maxgen)
            why_seen.add(why)
            m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", part)
            m2 = re.search(rb"FIM-BEGIN\r\n(.*)\r\nFIM-END\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)\r\n> $", part, re.S)
            if not m1 or not m2:
                fail(f"{name}: output not framed: {part[-200:]!r}")
                continue
            kp = [int(x) for x in m1.group(1).split()]
            kg = [int(x) for x in m2.group(2).split()]
            good = True
            if kp != ids:
                fail(f"{name}: prompt ids {kp} != reference {ids}"); good = False
            if kg != gen:
                fail(f"{name}: gen ids {kg} != reference {gen}"); good = False
            if m2.group(1) != text:
                fail(f"{name}: text {m2.group(1)!r} != reference {text!r}"); good = False
            if (int(m2.group(3)), int(m2.group(4))) != (0, ctxn):
                fail(f"{name}: ctx={m2.group(3).decode()}/{m2.group(4).decode()}, want 0/{ctxn}"); good = False
            if good:
                print(f"PASS fim {name}: {len(ids)} prompt ids, {len(gen)} generated, ended by {why}")
        if "stop" not in why_seen or "cap" not in why_seen:
            fail(f"cases ended by {sorted(why_seen)}: need both stop and cap")
        else:
            print("PASS fim stop-id rule and /fimmax cap both exercised")
        # block over the limit: read to /end, rejected with a message, no fault; the loop goes on
        mark = len(qm.got)
        line("/fimmax 8")
        qm.send(b"/fim\n")
        qm.wait_for(b"FIM-READY\r\n")
        mark = len(qm.got)
        qm.send(b"x" * 600 + (b"\n" + b"y" * 99 + b"\n") * 170 + b"/end\n")
        if not qm.wait_for(b"\r\n> "):
            fail("no prompt after an over-length block")
        else:
            part = qm.got[mark:]
            if b"fim block too long" in part and b"FIM-BEGIN" not in part:
                print("PASS fim over-length block rejected with a message")
            else:
                fail(f"over-length block: {part[-200:]!r}")
        # a block that fits with the template strings is read whole (prompt then exceeds the context);
        # one of exactly 16384 bytes does not fit with the template: rejected with the same message
        for n, want_long in ((FIM_BUF - 100, False), (FIM_BUF, True)):
            qm.send(b"/fim\n"); qm.wait_for(b"FIM-READY\r\n")
            mark = len(qm.got)
            qm.send(b"z" * n + b"\n/end\n")
            if not qm.wait_for(b"\r\n> "):
                fail(f"no prompt after a {n}-byte block")
                continue
            part = qm.got[mark:]
            if want_long == (b"fim block too long" in part) and b"FIM-BEGIN" not in part:
                print(f"PASS fim {n}-byte block " + ("rejected (template does not fit)" if want_long else "read whole"))
            else:
                fail(f"{n}-byte block: {part[-200:]!r}")
        # prompt longer than the context
        qm.send(b"/fim\n"); qm.wait_for(b"FIM-READY\r\n")
        mark = len(qm.got)
        qm.send(b"the world in a " * 40 + b"\n/end\n")
        qm.wait_for(b"\r\n> ")
        part = qm.got[mark:]
        if b"fim prompt too long for the context" in part and b"FIM-BEGIN" not in part:
            print("PASS fim prompt longer than the context rejected")
        else:
            fail(f"long prompt: {part[-200:]!r}")
        # an ordinary line afterwards takes the continuation path of the base model (no template)
        out = line("the world")
        bt = ref.bt
        m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", out or b"")
        want = bt.encode("the world")
        if m1 and [int(x) for x in m1.group(1).split()] == want and re.search(rb"\r\nctx=\d+/%d\r\n" % ctxn, out):
            print("PASS fim ordinary line after /fim: plain text prompt")
        else:
            fail(f"ordinary line after /fim: {out!r}")
        # stateless: the context counter is 0 after FIM even though the ordinary line left tokens
        qm.send(b"/fim\n"); qm.wait_for(b"FIM-READY\r\n")
        mark = len(qm.got)
        qm.send(b"in a <CURSOR>\n/end\n")
        qm.wait_for(b"\r\n> ")
        if re.search(rb"FIM-END\r\nCHAT gen:[ 0-9]*\r\nctx=0/%d\r\n" % ctxn, qm.got[mark:]):
            print("PASS fim stateless: ctx=0 after a completion that followed a normal turn")
        else:
            fail(f"stateless: {qm.got[mark:][-200:]!r}")
    finally:
        qm.close()

def run_unsupported(a):
    kernel, model = a[0], a[1]
    qm = Qemu(kernel, model, timeout=float(os.environ.get("CHAT_T_TIMEOUT", "60")))
    try:
        if not qm.wait_for(b"\r\n> "):
            fail("no prompt at boot")
            return
        mark = len(qm.got)
        qm.send(b"/fim\n")
        qm.wait_for(b"\r\n> ")
        part = qm.got[mark:]
        if b"fim not supported by this model\r\n" in part and b"FIM-READY" not in part and b"FIM-BEGIN" not in part:
            print("PASS fim unsupported model message")
        else:
            fail(f"unsupported: {part[-300:]!r}")
    finally:
        qm.close()

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

def run_client(a, real=False):
    kernel, model = a[0], a[1]
    ref = Ref(model)
    port = free_port()
    qm = Qemu(kernel, model, serial=f"tcp:127.0.0.1:{port},server,nowait")
    url = f"socket://127.0.0.1:{port}"
    client = os.path.join(HERE, "pi5_client.py")
    time.sleep(1.5)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    src = "the world of\nin a world\nand the thing\n"
    if real:        # a real code model (--real-client): a Python function with the cursor after "return "
        src = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n"
    tmp.write(src); tmp.close()
    try:
        # line 2, column 8 (1-based): after "in a wor"
        line, col, maxgen = (2, 8, 12) if not real else (6, 1, int(os.environ.get("FIM_REAL_MAX", "8")))
        lines = src.split("\n")
        block = "\n".join(lines[:line - 1] + [lines[line - 1][:col - 1] + CURSOR + lines[line - 1][col - 1:]] + lines[line:])
        ids, gen, text, why = ref.complete(block.encode(), maxgen)
        ct_ = os.environ.get("CHAT_T_TIMEOUT", "60")
        r = subprocess.run([sys.executable, client, "--port", url, "--timeout", ct_, "--json", "complete", tmp.name,
                            "--line", str(line), "--col", str(col), "--max", str(maxgen)],
                           capture_output=True, text=True, timeout=float(ct_) + 60)
        if r.returncode != 0:
            fail(f"client complete exit {r.returncode}: {r.stderr[-300:]}")
        else:
            j = json.loads(r.stdout)
            if j["completion"] == text.decode("utf-8", "replace"):
                print(f"PASS client complete over socket:// equals the host reference ({len(gen)} tokens, ended by {why})")
            else:
                fail(f"client completion {j['completion']!r} != reference {text!r}")
        if real:
            if not ok or not gen:
                fail("real-client: no tokens generated")
            return
        r = subprocess.run([sys.executable, client, "--port", url, "--timeout", "60", "complete", tmp.name,
                            "--line", "9", "--col", "1"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 and "line" in r.stderr:
            print("PASS client rejects a line outside the file")
        else:
            fail(f"client bad line: exit {r.returncode} {r.stderr[-200:]}")
        r = subprocess.run([sys.executable, client, "--port", url, "--timeout", "60", "chat", "the world"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and "CHAT" not in r.stdout:
            print(f"PASS client chat returned {r.stdout.strip()!r}")
        else:
            fail(f"client chat: exit {r.returncode} {r.stdout!r} {r.stderr[-200:]!r}")
    finally:
        os.unlink(tmp.name)
        qm.close()

def main():
    a = sys.argv[1:]
    flags = {f: f in a for f in ("--client", "--unsupported", "--real-client")}
    for f in flags:
        if flags[f]:
            a.remove(f)
    if flags["--client"] or flags["--real-client"]:
        run_client(a, flags["--real-client"])
    elif flags["--unsupported"]:
        run_unsupported(a)
    else:
        run_blocks(a)
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
