#!/usr/bin/env python3
"""Hardware stress test: long prompts back to back over the serial bridge, /clock after each turn.
    tools/hw_stress.py [PORT] [--minutes 30] [--csv stress.csv] [--temp 1.0]
Pi idle at the prompt, no other program on the port. Logs time, tok/s, temp, throttle flags per turn.
Stops on EXCEPTION, SELFTEST FAIL, a boot banner (reset), or a stalled reply. Standard library only."""
import argparse, glob, os, re, select, sys, termios, time
sys.path.insert(0, os.path.dirname(__file__))
from hw_echo_test import open_port

PROMPTS = [
    "Write a detailed story of at least ten chapters about a lighthouse keeper.",
    "Explain in great detail how a CPU works, with at least ten sections.",
    "Write a long essay on the history of the Roman Empire, ten chapters.",
    "Describe in depth how to build a house from the foundation to the roof.",
    "Write a detailed guide to learning three programming languages, ten parts.",
]
BAD = re.compile(r"EXCEPTION|SELFTEST FAIL|NEON OK|RESET rsts")

def read_until(fd, pat, timeout, stall, sink):
    """Read until regex pat matches the accumulated text. Returns (text, status)."""
    buf, t0, last = "", time.monotonic(), time.monotonic()
    while True:
        now = time.monotonic()
        if now - t0 > timeout: return buf, "timeout"
        if now - last > stall: return buf, "stall"
        r, _, _ = select.select([fd], [], [], 1.0)
        if r:
            d = os.read(fd, 4096).decode("latin1")
            buf += d; last = time.monotonic(); sink.write(d); sink.flush()
            if BAD.search(buf): return buf, "fault"
            if re.search(pat, buf): return buf, "ok"

def send(fd, s):
    for ch in s + "\r":
        os.write(fd, ch.encode()); time.sleep(0.01)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--csv", default="stress.csv")
    ap.add_argument("--temp", default="1.0")
    ap.add_argument("--stall", type=float, default=180)
    a = ap.parse_args()
    port = a.port or (glob.glob("/dev/cu.usbmodem*") or [None])[0]
    if not port: sys.exit("no port")
    fd = open_port(port)
    log = open(a.csv.replace(".csv", ".log"), "w")
    csv = open(a.csv, "w"); csv.write("elapsed_s,turn,reply_tok,tok_per_s,temp_c,arm_mhz,throttled,ctx\n")
    t_start = time.monotonic()
    send(fd, ""); read_until(fd, r"> $", 10, 10, log)
    for cmd in ("/time", "/temp " + a.temp):
        send(fd, cmd); read_until(fd, r"> $", 15, 15, log)
    turn = 0
    while time.monotonic() - t_start < a.minutes * 60:
        turn += 1
        send(fd, PROMPTS[turn % len(PROMPTS)])
        txt, st = read_until(fd, r"ctx=\d+/\d+[\s\S]*falcon> $", 1800, a.stall, log)
        if st != "ok":
            print(f"turn {turn}: {st} after {time.monotonic()-t_start:.0f}s\n{txt[-300:]}"); break
        m = re.search(r"reply (\d+) tok .*?([\d.]+) tok/s", txt)
        ctx = re.findall(r"ctx=(\d+/\d+)", txt)[-1]
        send(fd, "/clock"); ck, st = read_until(fd, r"throttled 0x[0-9a-fA-F]+.*> $", 20, 20, log)
        t = re.search(r"temp ([\d.]+) C", ck); arm = re.search(r"arm (\d+) MHz", ck); th = re.search(r"throttled (0x[0-9a-fA-F]+)", ck)
        row = [f"{time.monotonic()-t_start:.0f}", turn, m.group(1) if m else "", m.group(2) if m else "",
               t.group(1) if t else "", arm.group(1) if arm else "", th.group(1) if th else "", ctx]
        csv.write(",".join(map(str, row)) + "\n"); csv.flush(); print(row, flush=True)
        if st == "fault": print("fault during /clock"); break
    else:
        print("PASS: ran", a.minutes, "min without fault")
if __name__ == "__main__": main()
