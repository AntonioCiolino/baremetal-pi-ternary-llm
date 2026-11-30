#!/usr/bin/env python3
"""Host-only driver for the card loader tests (tests/run-sdtests.sh --loader, FEAT-004 of pi5-sd-loader).
  card_test.py --kernels DIR --work DIR --models DIR --fdt-addr 0x.. [--only NAME[,NAME]]
Boots the chat kernels (DIR/<name>/kernel8.elf, built with -DNO_SELFTEST -DCHAT_TRACE) in QEMU virt with an
sdhci-pci controller and an SD card image made by tools/mkfat32.py (tiny models from tools/gen_tiny_model.py),
types lines on the UART and compares with the single-model host simulation (tools/chat_test.py simulate), as
tools/multi_test.py does for the initramfs chain. Scenarios (--only):
  basic    MODELS.TXT (order, names, comments, CRLF, bad lines, boot=), on-demand loading with progress, one
           `card: loading` per model (residency), the /model listing (`card N MiB` / `(active)`), traces equal
           the simulation, the card trace equals an initramfs run of the same model
  evict    DTB-limited memory (40 MiB usable), small arena constants (kernel `ldrev`): the least recently used
           card model goes (`evicted NAME`), is listed as `card` again and starts a fresh conversation on reload;
           the active model and the initramfs model are never evicted; a model that cannot fit even if every
           evictable model went prints `no room for NAME` and changes nothing
  split    a 6 MiB model in 3 pieces of 2 MiB equals the unsplit trace; missing STEM.B01 -> `card: STEM incomplete`;
           3 MiB pieces -> `card: STEM bad piece size`; a file that is not a model -> `card: STEM invalid`
  dtb      a DTB reservation at the start of the model window is skipped by card loads
  nocard   sd controller without a card: `SD: init failed rc 2`, the initramfs model still chats
  real     (--real FD, slow, SKIP when files are absent) bitnet_b1_58-large on the card, then Qwen2.5-Coder-7B (3 pieces)
           and Qwen3-4B-Instruct-2507 (2 pieces) from a power-of-two image: both resident at once, `/model` switches
           without reloading, no `clamp` line, and every chat turn prints the same CHAT prompt/gen/ctx lines as an
           initramfs run of the same files
  mutate   LOADER_MUTATE=1 (kernel `ldrevmut1`, no eviction) must fail `evict`, =2 (`ldrmut2`, pieces after the first land at the start) must fail `split`
Prints PASS / FAIL lines and a summary; exit 1 on any FAIL."""
import os, re, shutil, struct, subprocess, sys, tempfile, threading, queue, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_test as ct
import ref_engine as re_
import mkfat32, mkfdt, qemu_load
MB = 1 << 20
MB2 = 1 << 21
MAXGEN, MAXGEN_I = 8, 12
ct.MAXGEN_I = MAXGEN_I
RESULTS = []
HERE = os.path.dirname(os.path.abspath(__file__))


def out(ok, msg):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + msg, flush=True)


class Run:
    """One QEMU boot: card image and/or initramfs chain and/or DTB, then a line-by-line UART session."""

    def __init__(self, kernel, img=None, chain=(), dtb=None, nocard=False, timeout=90, maxgen=None, idle=None):
        base = int(os.environ.get("TERN_MODEL_BASE", "0x00800000"), 0)
        qargs = os.environ.get("TERN_QEMU_ARGS", "-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G").split()
        qargs = [a.replace("virtualization=on", "virtualization=on,highmem-ecam=off") for a in qargs]
        cfg_addr = os.environ.get("TERN_CFG_ADDR", "0x1EFF0000")
        self.tmp = []
        cfg = tempfile.NamedTemporaryFile(prefix="chatcfg", suffix=".bin", delete=False)
        cfg.write(b"CHATCFG1" + struct.pack("<II", maxgen or MAXGEN, maxgen or MAXGEN_I)); cfg.close()
        self.tmp.append(cfg.name)
        devs, off = [], 0
        for p in chain:
            devs += qemu_load.loader_args(p, base + off)
            sz = os.path.getsize(p)
            off += sz + (-sz % MB2)
        if dtb:
            f = tempfile.NamedTemporaryFile(prefix="fdt", suffix=".dtb", delete=False)
            f.write(dtb[0]); f.close()
            self.tmp.append(f.name)
            devs += ["-device", f"loader,file={f.name},addr={dtb[1]:#x},force-raw=on"]
        sd = []
        if img:
            sd = ["-device", "sdhci-pci", "-device", "sd-card,drive=sd0",
                  "-drive", f"if=none,id=sd0,format=raw,file={img},snapshot=on"]
        elif nocard:
            sd = ["-device", "sdhci-pci"]
        self.timeout = timeout
        self.idle = idle or timeout        # seconds without any UART byte that end a wait early (a stopped kernel)
        self.p = subprocess.Popen(["qemu-system-aarch64", *qargs, "-kernel", kernel, *devs, *sd,
                                   "-device", f"loader,file={cfg.name},addr={cfg_addr},force-raw=on",
                                   "-serial", "stdio", "-display", "none", "-monitor", "none"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.q = queue.Queue()
        threading.Thread(target=lambda: [self.q.put(c) for c in iter(lambda: self.p.stdout.read(1), b"")], daemon=True).start()
        self.got = b""
        self.up = self._wait(b"\r\n> ", self.timeout)
        self.boot = self.got

    def _wait(self, tail, secs, mark=0):
        end = time.time() + secs
        last = time.time()
        while time.time() < end and time.time() - last < self.idle:
            try:
                self.got += self.q.get(timeout=0.2)
                last = time.time()
            except queue.Empty:
                continue
            if len(self.got) > mark and self.got.endswith(tail):
                return True
        return False

    def cmd(self, line):
        m = len(self.got)
        self.p.stdin.write(line.encode() + b"\n"); self.p.stdin.flush()
        ok = self._wait(b"\r\n> ", self.timeout, m)
        return self.got[m:], ok

    def close(self):
        self.p.kill(); self.p.wait()
        for t in self.tmp:
            os.unlink(t)


class Model:
    def __init__(self, key, path, shown):
        self.key, self.path, self.shown = key, path, shown
        self.ctx = re_.Model(open(path, "rb").read()).cfg["ctx_len"]
        self.size = os.path.getsize(path)


def session(kernel, models, script, boot, resident0=(), **kw):
    """models: Model list in slot order. boot: key of the model that is active after boot. resident0: keys that
    are resident at boot besides the boot model (initramfs). script steps:
      ("chat", key, text)               a line for the active model (`key`)
      ("model", arg, [evicted keys])    "/model arg" switches to the model named/numbered arg; the `evicted NAME`
                                        lines must appear (in that order); a card model prints its loading line
      ("fail", arg, text)               "/model arg" prints text and changes nothing
      ("list", "arc...")                "/model": per slot a (active) / r (resident) / c (card)
    Returns (ok, problems, run); the caller closes the run."""
    bykey = {m.key: m for m in models}
    index = {}
    for i, m in enumerate(models):
        index[m.shown] = m.key
        index[str(i)] = m.key
    act = boot
    cur = {m.key: [[]] for m in models}
    plan = []
    for st in script:
        if st[0] == "chat":
            assert st[1] == act, f"script error: {st} while {act} is active"
            plan.append((st, act, len(cur[act]) - 1, len(cur[act][-1])))
            cur[act][-1].append(st[2])
        elif st[0] == "model":
            for k in st[2]:
                cur[k].append([])
            act = index[st[1]]
            plan.append((st, act, 0, 0))
        else:
            plan.append((st, act, 0, 0))
    exps = {k: [ct.simulate(bykey[k].path, e, MAXGEN)[0] if e else [] for e in eps] for k, eps in cur.items()}
    r = Run(kernel, **kw)
    probs = []

    def bad(msg):
        probs.append(msg)
    if not r.up:
        bad("no prompt after boot: " + repr(r.got[-300:]))
        return False, probs, r
    act = boot
    state = {m.key: ("r" if m.key in resident0 or m.key == boot else "c") for m in models}
    pos = {m.key: 0 for m in models}
    ctxs = {m.key: m.ctx for m in models}
    if not re.search(rb"\r\nctx=0/%d\r\n" % ctxs[boot], r.boot):
        bad(f"no initial ctx=0/{ctxs[boot]} for {boot}")
    for (st, mk, e, k) in plan:
        if st[0] == "chat":
            line = st[2]
            ch, ok = r.cmd(line)
            if not ok:
                bad(f"no prompt after {line!r}")
                break
            ex = exps[mk][e][k]
            m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", ch)
            m2 = re.search(rb"\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)(?:\r\n|$)", ch)
            if not m1 or not m2 or m2.start() < m1.end():
                bad(f"[{mk}] {line!r}: no trace lines in {ch[-200:]!r}")
                continue
            pr = [int(x) for x in m1.group(1).split()]
            ge = [int(x) for x in m2.group(1).split()]
            p_, c_ = int(m2.group(2)), int(m2.group(3))
            reply = ch[m1.end():m2.start()].replace(b"ctx full, reset\r\n", b"").replace(b"\r\n", b"\n")  # model LF is sent as CRLF
            if pr != ex["prompt"] or ge != ex["gen"] or p_ != ex["pos"] or c_ != ex["ctx"] or reply != ex["reply"]:
                bad(f"[{mk}] {line!r}: trace differs (prompt {pr == ex['prompt']}, gen {ge == ex['gen']}, "
                    f"ctx {p_}/{c_} vs {ex['pos']}/{ex['ctx']}, reply {reply == ex['reply']})")
            pos[mk] = ex["pos"]
        elif st[0] == "model":
            ch, ok = r.cmd("/model " + st[1])
            if not ok:
                bad(f"no prompt after /model {st[1]}")
                break
            m = bykey[mk]
            was_card = state[mk] == "c"
            name = re.escape(m.shown.encode())
            loads = len(re.findall(rb"card: loading " + name + rb" ", ch))
            if loads != (1 if was_card else 0):
                bad(f"/model {st[1]}: {loads} `card: loading {m.shown}` lines, want {1 if was_card else 0}: {ch[-240:]!r}")
            if was_card and not re.search(rb"card: loading " + name + rb" \d+ MiB( \d+%)+ ok \d+\.\d s\r\n", ch):
                bad(f"/model {st[1]}: no progress line: {ch[-240:]!r}")
            got_ev = re.findall(rb"evicted (\S+)\r\n", ch)
            want_ev = [bykey[x].shown.encode() for x in st[2]]
            if got_ev != want_ev:
                bad(f"/model {st[1]}: evicted {got_ev}, want {want_ev}")
            for x in st[2]:
                state[x] = "c"
                pos[x] = 0
            want = b"model: %s\r\nctx=%d/%d" % (m.shown.encode(), pos[mk], ctxs[mk])
            if want not in ch:
                bad(f"/model {st[1]}: printed {ch[-160:]!r}, want {want!r}")
            state[mk] = "r"
            act = mk
        elif st[0] == "fail":
            ch, ok = r.cmd("/model " + st[1])
            if not ok:
                bad(f"no prompt after /model {st[1]}")
                break
            if st[2].encode() not in ch or b"model: " in ch or b"evicted" in ch:
                bad(f"/model {st[1]}: printed {ch[-200:]!r}, want only {st[2]!r}")
        elif st[0] == "list":
            ch, ok = r.cmd("/model")
            if not ok:
                bad("no prompt after /model")
                break
            want = b""
            for i, (m, s) in enumerate(zip(models, st[1])):
                if s == "c":
                    want += b"%d %s card %d MiB\r\n" % (i, m.shown.encode(), (m.size + MB - 1) // MB)
                else:
                    want += b"%d %s%s ctx=%d/%d\r\n" % (i, m.shown.encode(), b" (active)" if s == "a" else b"", pos[m.key], ctxs[m.key])
            if want not in ch:
                bad(f"/model list: printed {ch[-300:]!r}, want {want!r}")
            tracked = "".join("a" if m.key == act else state[m.key] for m in models)
            if tracked != st[1]:
                bad(f"script says list {st[1]}, tracker says {tracked}")
    return not probs, probs, r


def tiny(md, name):
    return os.path.join(md, f"tiny-{name}.bin")


def gen(work, name, variant, pad=0):
    p = os.path.join(work, name)
    args = [sys.executable, os.path.join(HERE, "gen_tiny_model.py"), p, "--variant", variant]
    if pad:
        args += ["--pad-mib", str(pad)]
    subprocess.run(args, check=True)
    return p


def card(work, name, models, **kw):
    img = os.path.join(work, f"{name}.img")
    mkfat32.build_fat(img, mkfat32.models_spec(models, **kw))
    return img


def main():
    a = sys.argv[1:]

    def opt(n, d=None):
        if n in a:
            i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    kd, work, md = opt("--kernels"), opt("--work"), opt("--models")
    fdt_addr = int(opt("--fdt-addr"), 0)
    o = opt("--only")
    only = o.split(",") if o else None
    ram_base = int(os.environ.get("TERN_RAM_BASE", "0x40000000"), 0)
    model_base = int(os.environ.get("TERN_MODEL_BASE", "0x00800000"), 0)
    os.makedirs(work, exist_ok=True)
    K = lambda n: os.path.join(kd, n, "kernel8.elf")
    want = lambda n: (n in only) if only is not None else (n != "real")   # the slow tier runs only when asked for

    # ---- basic -------------------------------------------------------------------------------------------
    if want("basic"):
        txt = ("# loader test card\n"
               "tinyinst chat\r\n"
               "tinyqwen coder\n"
               "bogus1 nothing\n"
               "toolongstem9 y\n"
               "  tinybase   base  \n"
               "boot=coder\r\n")
        img = card(work, "basic", [("TINYBASE", tiny(md, "base")), ("TINYINST", tiny(md, "instruct")),
                                   ("TINYQWEN", tiny(md, "qwen2"))], txt=txt)
        ms = [Model("chat", tiny(md, "instruct"), "chat"), Model("coder", tiny(md, "qwen2"), "coder"),
              Model("base", tiny(md, "base"), "base")]
        script = [("list", "cac"), ("chat", "coder", "the world"),
                  ("model", "chat", []), ("chat", "chat", "hello in"),
                  ("model", "base", []), ("chat", "base", "the world"),
                  ("model", "coder", []), ("chat", "coder", "of the"),
                  ("list", "rar"), ("model", "0", []), ("chat", "chat", "in a"), ("list", "arr")]
        ok, probs, r = session(K("ldr"), ms, script, boot="coder", img=img)
        for m in ms:
            n = len(re.findall(rb"card: loading " + m.shown.encode() + rb" ", r.got))
            if n != 1:
                ok = False; probs.append(f"{m.shown}: {n} load lines, want 1")
        if b"card: loading chat" in r.boot or not re.search(rb"card: loading coder \d+ MiB", r.boot):
            ok = False; probs.append("boot= model is not the only one loaded at boot: " + repr(r.boot[-300:]))
        if b"bogus1" in r.got or b"toolongstem9" in r.got or b"EXCEPTION" in r.got:
            ok = False; probs.append("bad MODELS.TXT lines were not ignored quietly")
        r.close()
        out(ok, "loader basic: MODELS.TXT order/names/boot=, on-demand load with progress, residency, listing, traces equal the simulation"
            + ("" if ok else " :: " + " | ".join(probs[:4])))
        ri = Run(K("ldr"), chain=[tiny(md, "base")])
        c1, _ = ri.cmd("the world"); ri.close()
        rc = Run(K("ldr"), img=card(work, "one", [("TINYBASE", tiny(md, "base"))]))
        c2, _ = rc.cmd("the world"); rc.close()
        g1 = re.findall(rb"CHAT (?:prompt|gen):[ 0-9]*\r\n", c1)
        g2 = re.findall(rb"CHAT (?:prompt|gen):[ 0-9]*\r\n", c2)
        out(len(g1) == 2 and g1 == g2 and c1 == c2, "loader card trace and reply equal the initramfs run of the same model")
        # names: without a MODELS.TXT NAME the /model name is the stem in lower case, not the header name
        # (tiny-qwen2's header says "coder"); a bare `STEM` line and no MODELS.TXT at all behave the same
        for label, txt in (("bare MODELS.TXT line", "myqwen\n"), ("no MODELS.TXT", None)):
            rn = Run(K("ldr"), img=card(work, "names", [("MYQWEN", tiny(md, "qwen2")), ("TINYBASE", tiny(md, "base"))], txt=txt))
            lst, _ = rn.cmd("/model")
            sw, _ = rn.cmd("/model tinybase")
            good = (re.search(rb"\b\d+ myqwen\b", lst) is not None and re.search(rb"\b\d+ coder\b", lst) is None
                    and b"card: loading tinybase" in sw and b"EXCEPTION" not in rn.got)
            rn.close()
            out(good, f"loader names ({label}): /model lists the stem `myqwen`, not the header name, and `/model tinybase` loads by stem name"
                + ("" if good else " :: " + repr(lst[-300:])))
        # slots: 20 card models are all listed (MODEL_SLOTS 32), none `ignored`, and the last one loads by name
        many = [("M%02d" % i, tiny(md, "base")) for i in range(20)]
        rm = Run(K("ldr"), img=card(work, "many", many))
        lst, _ = rm.cmd("/model")
        sw, _ = rm.cmd("/model m19")
        listed = set(re.findall(rb"\b\d+ (m\d\d)\b", lst))
        good = (len(listed) == 20 and b"ignored" not in rm.got and b"card: loading m19" in sw and b"EXCEPTION" not in rm.got)
        rm.close()
        out(good, "loader slots: 20 card models are all listed (none ignored) and the 20th loads by name"
            + ("" if good else f" :: listed {len(listed)} :: " + repr(lst[-300:])))

    # ---- split / mutation 2 -----------------------------------------------------------------------------
    if want("split") or want("mutate"):
        pad6 = gen(work, "pad6.bin", "base", 6)
        pm = [Model("pad", pad6, "pad")]
        sc = [("list", "a"), ("chat", "pad", "the world"), ("chat", "pad", "hello in")]
        split3 = card(work, "split3", [("SPLIT", pad6)], piece_bytes=2 * MB, txt="split pad\n")
        if want("split"):
            ok, probs, r = session(K("ldr"), pm, sc, boot="pad", img=split3)
            if len(re.findall(rb"card: loading pad 6 MiB", r.got)) != 1:
                ok = False; probs.append("no `card: loading pad 6 MiB` line")
            r.close()
            out(ok, "loader split: 6 MiB model in 3 pieces of 2 MiB loads and chats like the simulation"
                + ("" if ok else " :: " + " | ".join(probs[:4])))
            one = card(work, "split1", [("SPLIT", pad6)], txt="split pad\n")
            ok, probs, r = session(K("ldr"), pm, sc, boot="pad", img=one)
            r.close()
            out(ok, "loader split: the unsplit 6 MiB model gives the same trace" + ("" if ok else " :: " + " | ".join(probs[:4])))
            miss = card(work, "missing", [("SPLIT", pad6), ("TINYBASE", tiny(md, "base"))], piece_bytes=2 * MB,
                        skip=["SPLIT.B01"], txt="tinybase base\n")
            rr = Run(K("ldr"), img=miss)
            lst, _ = rr.cmd("/model")
            good = (b"card: SPLIT incomplete" in rr.boot and b"0 base (active)" in lst and b"SPLIT" not in lst
                    and b"EXCEPTION" not in rr.got)
            rr.close()
            out(good, "loader split: missing SPLIT.B01 -> `card: SPLIT incomplete`, not listed, the other model boots")
            odd = card(work, "oddpiece", [("SPLIT", pad6), ("TINYBASE", tiny(md, "base"))], piece_bytes=3 * MB, txt="tinybase base\n")
            rr = Run(K("ldr"), img=odd)
            lst, _ = rr.cmd("/model")
            good = b"card: SPLIT bad piece size" in rr.boot and b"SPLIT" not in lst and b"0 base (active)" in lst
            rr.close()
            out(good, "loader split: 3 MiB pieces -> `card: SPLIT bad piece size`, not listed")
            # files padded after the model (pack_model.py --pad-2mb): H_TOTAL <= size < H_TOTAL + 2 MiB loads, more is rejected
            raw = open(tiny(md, "base"), "rb").read()
            padok = os.path.join(work, "padok.bin")
            open(padok, "wb").write(raw + bytes(MB2 - len(raw)))
            padbad = os.path.join(work, "padbad.bin")
            open(padbad, "wb").write(raw + bytes(MB2))
            ok, probs, r = session(K("ldr"), [Model("base", tiny(md, "base"), "base")], [("list", "a"), ("chat", "base", "the world")],
                                   boot="base", img=card(work, "padok", [("PADOK", padok)], txt="padok base\n"))
            r.close()
            out(ok, "loader split: a file padded to 2 MiB after the model (H_TOTAL smaller) loads and chats like the simulation"
                + ("" if ok else " :: " + " | ".join(probs[:4])))
            rr = Run(K("ldr"), img=card(work, "padbad", [("PADBAD", padbad), ("TINYBASE", tiny(md, "base"))], txt="tinybase base\n"))
            lst, _ = rr.cmd("/model")
            good = b"card: PADBAD incomplete" in rr.boot and b"PADBAD" not in lst and b"0 base (active)" in lst
            rr.close()
            out(good, "loader split: padding of 2 MiB or more after the model -> `card: PADBAD incomplete`, not listed")
            junk = os.path.join(work, "junk.bin")
            with open(junk, "wb") as fh:
                fh.write(bytes(range(256)) * 16)
            jimg = card(work, "junk", [("JUNK", junk), ("TINYBASE", tiny(md, "base"))], txt="")
            rr = Run(K("ldr"), img=jimg)
            lst, _ = rr.cmd("/model")
            good = b"card: JUNK invalid" in rr.boot and b"junk" not in lst.lower() and b"0 tinybase (active)" in lst
            rr.close()
            out(good, "loader split: a file that is not a model -> `card: JUNK invalid`, not listed")
        if want("mutate"):
            ok, probs, r = session(K("ldrmut2"), pm, sc, boot="pad", img=split3)
            r.close()
            out(not ok, "loader mutation LOADER_MUTATE=2 (pieces after the first land at the start) detected by the split scenario")

    # ---- evict / mutation 1 / dtb -----------------------------------------------------------------------
    if want("evict") or want("mutate") or want("dtb"):
        R = ram_base
        P = gen(work, "evP.bin", "base", 8)
        Q = gen(work, "evQ.bin", "instruct")
        RR = gen(work, "evR.bin", "qwen2", 14)
        S = gen(work, "evS.bin", "gqa", 12)
        U = gen(work, "evU.bin", "falcon", 40)
        g0 = tiny(md, "gqa")
        dtb = (mkfdt.build({"mem": [(R, 48 * MB)], "resmem_cells": (2, 2), "resmem": []}, R, fdt_addr)[0], fdt_addr)
        img = card(work, "evict", [("P", P), ("Q", Q), ("RR", RR), ("S", S), ("U", U)], txt="p pp\nq qq\nrr rr\ns ss\nu uu\n")
        ms = [Model("g0", g0, "model0"), Model("P", P, "pp"), Model("Q", Q, "qq"), Model("RR", RR, "rr"),
              Model("S", S, "ss"), Model("U", U, "uu")]
        script = [("list", "accccc"),
                  ("fail", "uu", "no room for uu"),                     # nothing evictable (only the pinned active model)
                  ("chat", "g0", "the world"),
                  ("model", "pp", []), ("chat", "P", "the world"),
                  ("model", "qq", []), ("chat", "Q", "hello in"),
                  ("model", "rr", []), ("chat", "RR", "the world"),
                  ("list", "rrracc"),
                  ("model", "ss", ["P", "Q"]), ("chat", "S", "the world"),
                  ("list", "rccrac"),
                  ("fail", "uu", "no room for uu"),                     # 40 MiB cannot fit even if every evictable model went
                  ("model", "pp", ["RR"]), ("chat", "P", "hello in"),   # P reloads with a fresh conversation
                  ("list", "raccrc"),
                  ("model", "0", []), ("chat", "g0", "in a"),      # the initramfs model is still there with its context
                  ("list", "arccrc")]
        if want("evict"):
            ok, probs, r = session(K("ldrev"), ms, script, boot="g0", chain=[g0], img=img, dtb=dtb)
            if b"EXCEPTION" in r.got:
                ok = False; probs.append("EXCEPTION")
            r.close()
            out(ok, "loader evict: LRU card models leave (evicted lines, listed as card), reload restarts the conversation, "
                    "active and initramfs models stay, `no room` changes nothing" + ("" if ok else " :: " + " | ".join(probs[:4])))
        if want("mutate"):
            ok, probs, r = session(K("ldrevmut1"), ms, script, boot="g0", chain=[g0], img=img, dtb=dtb)
            r.close()
            out(not ok, "loader mutation LOADER_MUTATE=1 (no eviction) detected by the evict scenario")
        if want("dtb"):
            # a reservation at the start of the model window: 8 MiB from MODEL_BASE, card models must start above it
            rsv = (model_base, 8 * MB)
            dtb2 = (mkfdt.build({"mem": [(R, 64 * MB)], "resmem_cells": (2, 2),
                                 "resmem": [("loader-res", rsv, False, False)]}, R, fdt_addr)[0], fdt_addr)
            img2 = card(work, "dtbres", [("TINYBASE", tiny(md, "base"))])
            rr = Run(K("ldrev"), img=img2, dtb=dtb2)
            c, _ = rr.cmd("/mem")
            c2, _ = rr.cmd("the world")
            slot = re.search(rb"slot 0 0x([0-9a-f]+)-0x([0-9a-f]+)", c)
            rs = re.search(rb"rsv 0x([0-9a-f]+)-0x([0-9a-f]+)", c[c.index(b"\n"):])
            lo = int(slot.group(1), 16) if slot else 0
            good = (slot is not None and lo >= model_base + 8 * MB and b"CHAT prompt:" in c2 and b"EXCEPTION" not in rr.got
                    and b"rsv 0x%016x-0x%016x" % (R, model_base + 8 * MB) in c)
            rr.close()
            out(good, "loader dtb: the card model is placed above the DTB reservation of the model window"
                + ("" if good else f" :: {c[-300:]!r}"))


    # ---- real (slow tier) -------------------------------------------------------------------------------
    if want("real"):
        fd = opt("--real-dir", "/Volumes/FastDisk/ai/bitnet-baremetal")
        tmpd = opt("--real-tmp", os.path.join(fd, "tmp"))
        os.makedirs(tmpd, exist_ok=True)
        TO = int(os.environ.get("REAL_TIMEOUT", "14400"))

        def trace(ch):
            m1 = re.search(rb"CHAT prompt:([ 0-9]*)\r\n", ch)
            m2 = re.search(rb"\r\nCHAT gen:([ 0-9]*)\r\nctx=(\d+)/(\d+)", ch)
            return None if not (m1 and m2) else (m1.group(1), m2.group(1), m2.group(2), m2.group(3),
                                                 ch[m1.end():m2.start()])

        def real_case(name, files, names, script, piece_mib=None):
            """files: [(STEM, path)], names: MODELS.TXT NAME per file, script: [("chat", text) | ("model", arg)]"""
            for _, pth in files:
                if not os.path.isfile(pth):
                    print(f"SKIP loader real {name}: {pth} not found")
                    return
            txt = "".join(f"{st.lower()} {nm}\n" for (st, _), nm in zip(files, names))
            bytes_total = sum(os.path.getsize(pth) for _, pth in files)
            img = os.path.join(tmpd, f"real-{name}.img")
            kw = dict(txt=txt)
            if piece_mib:
                kw["piece_bytes"] = piece_mib * MB

            def play(r):
                steps = []
                for st in script:
                    ch, ok = r.cmd(st[1] if st[0] == "chat" else "/model " + st[1])
                    steps.append((st, ch, ok))
                return steps
            t0 = time.time()
            ri = Run(K("ldr"), chain=[pth for _, pth in files], timeout=TO, maxgen=3, idle=1800)
            ref = play(ri) if ri.up else []
            ri_ok = ri.up and b"EXCEPTION" not in ri.got
            ri.close()
            print(f"real {name}: initramfs run done in {time.time() - t0:.0f} s", flush=True)
            # The image needs the space of the files again. FastDisk is nearly full: drop the cached qemu_load pieces
            # (regenerated on demand by any initramfs run of a file over 1 GiB) when there is not enough room.
            need = int(bytes_total * 1.05) + (64 << 20)
            if shutil.disk_usage(tmpd).free < need + (256 << 20):
                print(f"real {name}: {shutil.disk_usage(tmpd).free >> 20} MiB free, image needs {need >> 20}: cleaning {qemu_load.CACHE}", flush=True)
                shutil.rmtree(qemu_load.CACHE, ignore_errors=True)
            print(f"real {name}: building card image ({bytes_total >> 20} MiB of models)", flush=True)
            t0 = time.time()
            mkfat32.build_fat(img, mkfat32.models_spec(files, **kw))
            print(f"real {name}: image built in {time.time() - t0:.0f} s", flush=True)
            t0 = time.time()
            rc = Run(K("ldr"), img=img, timeout=TO, maxgen=3, idle=1800)
            got = play(rc) if rc.up else []
            boot_txt = rc.boot
            allt = rc.got
            rc.close()
            os.unlink(img)
            print(f"real {name}: card run done in {time.time() - t0:.0f} s", flush=True)
            probs = []
            if not ri_ok or not ref:
                probs.append("the initramfs reference run failed")
            if not got:
                probs.append("the card run did not boot")
            nchat = 0
            for (st, c1, ok1), (_, c2, ok2) in zip(ref, got):
                if not (ok1 and ok2):
                    probs.append(f"no prompt after {st}")
                    continue
                if st[0] == "chat":
                    t1, t2 = trace(c1), trace(c2)
                    nchat += 1
                    if t1 is None or t1 != t2:
                        probs.append(f"chat {st[1]!r}: card trace {t2} != initramfs {t1}")
            for _, pth in files[:0]:
                pass
            loads = len(re.findall(rb"card: loading ", allt))
            if loads != len(files):
                probs.append(f"{loads} `card: loading` lines for {len(files)} models")
            if b"clamp" in allt or b"EXCEPTION" in allt:
                probs.append("clamp or exception in the card run")
            if nchat == 0:
                probs.append("no chat turn compared")
            out(not probs, f"loader real {name}: {len(files)} model(s) on the card ({bytes_total >> 20} MiB) give the initramfs CHAT traces, "
                f"each loaded once, no clamp" + ("" if not probs else " :: " + " | ".join(probs[:4])))
        real_case("bitnet", [("BITNET", os.path.join(fd, "bitnet_b1_58-large.bin"))], ["bitnet"],
                  [("chat", "The capital of France is")])
        real_case("qwen", [("QWEN7B", os.path.join(fd, "Qwen2.5-Coder-7B.bin")), ("QWEN4B", os.path.join(fd, "Qwen3-4B-Instruct-2507.bin"))],
                  ["coder", "chat"],
                  [("chat", "def fib(n):"), ("model", "chat"), ("chat", "What is the capital of France?"),
                   ("model", "coder"), ("model", "")], piece_mib=1536)

    # ---- nocard ------------------------------------------------------------------------------------------
    if want("nocard"):
        rr = Run(K("ldr"), chain=[tiny(md, "base")], nocard=True)
        c, _ = rr.cmd("the world")
        good = b"SD: init failed rc 2" in rr.boot and b"CHAT prompt:" in c and b"EXCEPTION" not in rr.got
        rr.close()
        out(good, "loader nocard: controller without a card prints `SD: init failed rc 2`, the initramfs model still chats")
    print(f"card tests: {sum(RESULTS)} PASS, {len(RESULTS) - sum(RESULTS)} FAIL")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
