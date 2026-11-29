#!/usr/bin/env python3
"""Minimal prompt-loop check: boot KERNEL with MODEL under QEMU (stdio serial), wait for the prompt,
send each LINE, and require that the output after it contains WANT.
Usage: expect_test.py MODEL.bin KERNEL.img LINE=>WANT [LINE=>WANT ...] [--timeout S]
Prints PASS/FAIL lines; exit 0 when every WANT was seen."""
import queue, subprocess, sys, threading, time


def main(a):
    timeout = float(a[a.index("--timeout") + 1]) if "--timeout" in a else 60
    a = [x for i, x in enumerate(a) if x != "--timeout" and (i == 0 or a[i - 1] != "--timeout")]
    model, kernel, pairs = a[0], a[1], [x.split("=>", 1) for x in a[2:]]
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
    ok = True
    try:
        if not wait_for(b"\r\n> ", 0):
            print("FAIL no prompt"); return 1
        for line, want in pairs:
            m = len(got)
            p.stdin.write(line.encode() + b"\r"); p.stdin.flush()
            if not wait_for(b"\r\n> ", m + 1):
                print(f"FAIL no prompt after {line!r}"); return 1
            if want.encode() in got[m:]:
                print(f"PASS {line!r} -> {want!r}")
            else:
                print(f"FAIL {line!r}: {want!r} not in {got[m:][-120:]!r}"); ok = False
        return 0 if ok else 1
    finally:
        p.kill()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
