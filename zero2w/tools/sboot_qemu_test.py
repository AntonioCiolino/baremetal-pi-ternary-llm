#!/usr/bin/env python3
"""QEMU check of the serial boot stub (src/sboot.S), used by tests/run-sboottests.sh.

  sboot_qemu_test.py CASE CARD_KERNEL.img [SENT_KERNEL.img] [MODEL.bin]
CASE: none (send nothing), send (send SENT_KERNEL), badcrc, truncated.
QEMU raspi3b boots CARD_KERNEL (built with -DSERIAL_BOOT), its PL011 on pipes. Prints PASS/FAIL.
"""
import os, select, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sboot

def main():
    case, card = sys.argv[1], sys.argv[2]
    sent = open(sys.argv[3], "rb").read() if len(sys.argv) > 3 and sys.argv[3] != "-" else b""
    model = sys.argv[4] if len(sys.argv) > 4 else None
    cmd = ["qemu-system-aarch64", "-M", "raspi3b", "-kernel", card, "-serial", "stdio",
           "-display", "none", "-monitor", "none"]
    if model:
        cmd += ["-device", f"loader,file={model},addr=0x00800000,force-raw=on"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fd = p.stdout.fileno()
    os.set_blocking(fd, False)
    got = b""
    def read_some(t):
        nonlocal got
        r, _, _ = select.select([fd], [], [], t)
        b = os.read(fd, 65536) if r else b""
        got += b
        return b
    def write(b):
        p.stdin.write(b); p.stdin.flush()
    def wait_for(s, t):
        end = time.time() + t
        while time.time() < end and s not in got:
            read_some(0.2)
        return s in got
    ok, why = True, ""
    try:
        if case == "none":
            ok = wait_for(b"SBOOT none", 20) and wait_for(b"SELFTEST PASS", 60)
            ok = ok and b"SMP cores=4" in got and b"KERNEL B" not in got
            why = "card kernel did not continue after SBOOT none"
        elif case == "send":
            r, _ = sboot.run_protocol(read_some, write, sent, 30, echo=False)
            ok = r and wait_for(b"SELFTEST PASS", 60)
            ok = ok and b"KERNEL B" in got and b"SMP cores=4" in got
            if model:
                ok = ok and wait_for(b"ctx=0/", 30) and b"MODEL ok" in got
            why = "sent kernel did not boot (KERNEL B, SMP cores=4, model) "
        elif case == "badcrc":
            pl = bytearray(sboot.payload(sent)); pl[8] ^= 1
            r, _ = sboot.run_protocol(read_some, write, sent, 30, echo=False, pay=bytes(pl))
            ok = (not r) and b"SBOOT bad crc" in got and wait_for(b"SBOOT none", 20)
            ok = ok and got.count(b"SBOOT?") >= 2
            why = "bad CRC was not rejected with a reset"
        elif case == "truncated":
            pl = sboot.payload(sent)[:2000]
            r, _ = sboot.run_protocol(read_some, write, sent, 30, echo=False, pay=pl)
            ok = (not r) and b"SBOOT timeout" in got and wait_for(b"SBOOT none", 20)
            why = "truncated transfer did not time out and reset"
    finally:
        p.kill(); p.wait()
    print(("PASS sboot " + case) if ok else f"FAIL sboot {case}: {why}\n{got[-600:]!r}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
