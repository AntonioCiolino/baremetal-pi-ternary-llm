#!/usr/bin/env python3
"""Send a kernel to the Pi Zero 2 W over the serial console (src/sboot.S), then act as the
terminal. Standard library only (termios), so the system python3 works.

  python3 tools/sboot.py KERNEL.img [--port /dev/cu.usbmodem...] [--partition N] [--no-reboot]
                         [--no-term] [--wait 120]

1. Opens the port (default: the only /dev/cu.usbmodem* or /dev/cu.usbserial*) at 115200 raw.
2. Sends "/reboot [N]" (unless --no-reboot), which a running kernel at the "> " prompt obeys.
   Otherwise power-cycle the board. Everything the board prints is shown.
3. On "SBOOT?" sends "TLK1" + u32 size + u32 crc32 + the image, and waits for "SBOOT OK".
4. Then a plain terminal: keys go to the board, output to the screen. Quit with Ctrl-].
The firmware loads the model file before the kernel starts, so "SBOOT?" comes 10-30 s after the
reboot (longer for larger models).
Library use (tests): payload(img) and run_protocol(read_byte, write, img, wait).
"""
import glob, os, select, struct, sys, termios, time, tty, zlib

def payload(img):
    return b"TLK1" + struct.pack("<II", len(img), zlib.crc32(img) & 0xFFFFFFFF) + img

def run_protocol(read_some, write, img, wait, echo=True, pay=None):
    """read_some(timeout) -> bytes (possibly empty). Returns (ok, transcript bytes)."""
    got = b""
    end = time.time() + wait
    def pump(until):
        nonlocal got
        while time.time() < end:
            b = read_some(0.2)
            if b:
                got += b
                if echo:
                    sys.stdout.write(b.decode("utf-8", "replace")); sys.stdout.flush()
            for u in until:
                if u in got:
                    return u
        return None
    if pump([b"SBOOT?"]) is None:
        return False, got
    write(payload(img) if pay is None else pay)
    r = pump([b"SBOOT OK", b"SBOOT bad", b"SBOOT timeout"])
    return r == b"SBOOT OK", got

def open_port(path):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    a = termios.tcgetattr(fd)
    a[4] = a[5] = termios.B115200
    a[2] |= termios.CLOCAL | termios.CREAD
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd

def main():
    a = sys.argv[1:]
    def opt(n, d=None, conv=str):
        if n in a:
            i = a.index(n); v = conv(a[i + 1]); del a[i:i + 2]; return v
        return d
    def flag(n):
        if n in a:
            a.remove(n); return True
        return False
    port, part, wait = opt("--port"), opt("--partition"), opt("--wait", 120, float)
    no_reboot, no_term = flag("--no-reboot"), flag("--no-term")
    if len(a) != 1:
        print(__doc__); return 2
    img = open(a[0], "rb").read()
    if not port:
        c = glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
        if len(c) != 1:
            print(f"pass --port (found {c or 'no serial ports'})"); return 2
        port = c[0]
    try:
        fd = open_port(port)
    except OSError as e:
        import subprocess
        who = subprocess.run(["lsof", port], capture_output=True, text=True).stdout.strip()
        print(f"[sboot] cannot open {port}: {e.strerror}")
        if who:
            print("[sboot] another program has the port open; quit it first (screen: Ctrl-A then K):")
            print("\n".join("  " + l for l in who.splitlines()))
        return 1
    def read_some(t):
        r, _, _ = select.select([fd], [], [], t)
        return os.read(fd, 4096) if r else b""
    def write(b):
        while b:
            try:
                n = os.write(fd, b); b = b[n:]
            except BlockingIOError:
                select.select([], [fd], [], 1)
    print(f"[sboot] {port}: {len(img)} bytes, crc32 {zlib.crc32(img) & 0xFFFFFFFF:08x}")
    if not no_reboot:
        # The running kernel may be mid-reply (only Esc ends a reply) and its line editor treats the
        # byte after an Esc as part of an escape sequence; the bridge also drops bytes in a burst.
        # So: Esc, a throwaway space, Backspace and CR to get a clean empty line, then type the
        # command 20 ms per character, and wait for the kernel's "rebooting" echo; retry twice.
        cmd = b"/reboot" + (f" {part}".encode() if part is not None else b"")
        seen = False
        for attempt in range(3):
            for b, t in ((b"\x1b", 0.3), (b" ", 0.3), (b"\x7f", 0.05), (b"\r", 0.5)):
                write(b); time.sleep(t)
            read_some(0)
            for c in cmd + b"\r":
                write(bytes([c])); time.sleep(0.02)
            got = b""; end = time.time() + 3
            while time.time() < end:
                got += read_some(0.2)
                if b"rebooting" in got:
                    seen = True; break
            if seen:
                break
            print(f"[sboot] no 'rebooting' echo (try {attempt + 1} of 3)")
        if seen:
            print("[sboot] board is rebooting")
        else:
            print("[sboot] the board did not answer /reboot: power-cycle it now")
    t0 = time.time()
    ok, _ = run_protocol(read_some, write, img, wait)
    if not ok:
        print(f"\n[sboot] no kernel transfer (no SBOOT? within {wait:.0f} s, or an error above)")
        if no_term:
            return 1
    else:
        print(f"[sboot] kernel sent in {time.time() - t0:.1f} s")
    if no_term:
        return 0
    print("[sboot] terminal, quit with Ctrl-]")
    old = termios.tcgetattr(0)
    try:
        tty.setraw(0)
        while True:
            r, _, _ = select.select([0, fd], [], [])
            if fd in r:
                b = os.read(fd, 4096)
                if b:
                    os.write(1, b)
            if 0 in r:
                k = os.read(0, 64)
                if b"\x1d" in k:
                    break
                write(k)
    finally:
        termios.tcsetattr(0, termios.TCSADRAIN, old)
        print()
    return 0

if __name__ == "__main__":
    sys.exit(main())
