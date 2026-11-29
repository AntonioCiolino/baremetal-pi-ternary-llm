#!/usr/bin/env python3
"""Line editor check (src/chat.S): escape sequences are dropped and the up arrow recalls the
previous line. Boots a prompt-loop kernel with a tiny model under QEMU (stdio serial) and types:
  "the world\\r"              an ordinary turn
  ESC [ A, "\\r"              the up arrow brings back "the world"; the same turn runs again
  ESC [ B, ESC [ C, ESC O P, "hi\\r"   down, right and F1 are dropped: the line is "hi"
  "the world\\rx"            a key waiting when the reply starts ends it at once: no generated ids
                            (needs a -DCHAT_TRACE kernel: "CHAT gen:" with nothing after it)
Usage: lineedit_test.py MODEL.bin KERNEL.img [--timeout S]. Exit 0 when all checks pass."""
import queue, subprocess, sys, threading, time

def main(a):
    model, kernel = a[0], a[1]
    timeout = float(a[a.index("--timeout") + 1]) if "--timeout" in a else 60
    p = subprocess.Popen(["qemu-system-aarch64", "-M", "raspi3b", "-kernel", kernel, "-device",
                          f"loader,file={model},addr=0x00800000,force-raw=on", "-serial", "stdio",
                          "-display", "none", "-monitor", "none"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(c) for c in iter(lambda: p.stdout.read(1), b"")],
                     daemon=True).start()
    got = b""
    def wait_for(tail, start):
        nonlocal got
        end = time.time() + timeout
        while time.time() < end:
            try:
                got += q.get(timeout=0.2)
            except queue.Empty:
                continue
            if got.endswith(tail) and len(got) > start:
                return True
        return False
    def send(b):
        p.stdin.write(b); p.stdin.flush()
    ok = True
    try:
        if not wait_for(b"\r\n> ", 0):
            print("FAIL no prompt"); return 1
        turns = [b"the world\r", b"\x1b[A\r", b"\x1b[B\x1b[C\x1bOPhi\r", b"the world\rx"]
        marks = []
        for t in turns:
            marks.append(len(got))
            send(t)
            if not wait_for(b"\r\n> ", len(got) + 1):
                print("FAIL no prompt after %r" % t); return 1
        segs = [got[marks[i]:marks[i + 1]] if i + 1 < len(marks) else got[marks[i]:]
                for i in range(len(marks))]
        def reply(seg):                          # text up to the ctx= line
            return seg.split(b"ctx=")[0]
        r0, r1, r2, r3 = (reply(s) for s in segs)
        if not r0.startswith(b"the world\r\n"):
            print("FAIL turn 0 echo %r" % r0[:40]); ok = False
        if not r1.startswith(b"the world\r\n"):
            print("FAIL up arrow did not recall the line: %r" % r1[:40]); ok = False
        if b"[" in r2.split(b"\r\n")[0] or not r2.startswith(b"hi\r\n"):
            print("FAIL escape sequences not dropped: %r" % r2[:40]); ok = False
        if b"CHAT gen:\r\n" not in r3:
            print("FAIL a key during the reply did not end it: %r" % r3[-80:]); ok = False
        if ok:
            print("PASS any key ends a reply")
        if ok:
            print("PASS line editor: up arrow recalls the line, other escape sequences dropped")
        return 0 if ok else 1
    finally:
        p.kill()

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
