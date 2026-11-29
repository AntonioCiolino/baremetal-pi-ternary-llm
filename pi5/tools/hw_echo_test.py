#!/usr/bin/env python3
"""Hardware check: keyboard echo latency of the prompt loop on the real Pi.

Run with the Pi idle at the "> " prompt and no other program (screen) on the port:

    tools/hw_echo_test.py [/dev/cu.usbmodemXXXX] [--max-ms 250]

Types a few characters one at a time, times each echo, then erases them with backspace so
nothing is sent to the model. Passes if every echo arrives within --max-ms.

Why: uart_getc sleeps in wfi until the PL011 interrupt. With only RXIM enabled the real PL011
raises it at the FIFO trigger level (half full), so single keystrokes lagged tens of seconds.
QEMU raises RXIM per byte and cannot show this; the QEMU self-test only checks the IMSC register
(uart_imsc_rxim_rtim). Standard library only (no pyserial).
"""
import argparse
import glob
import os
import select
import sys
import termios
import time


def open_port(path):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0                                   # iflag: raw
    attrs[1] = 0                                   # oflag: raw
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0                                   # lflag: no echo, no canonical mode
    attrs[4] = attrs[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def wait_for(fd, want, timeout):
    """Read until the byte string `want` has arrived or timeout (s). Returns seconds or None."""
    t0 = time.monotonic()
    buf = b""
    while True:
        left = timeout - (time.monotonic() - t0)
        if left <= 0:
            return None
        r, _, _ = select.select([fd], [], [], left)
        if r:
            buf += os.read(fd, 256)
            if want in buf:
                return time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("port", nargs="?", help="serial port (default: the only /dev/cu.usbmodem*)")
    ap.add_argument("--max-ms", type=float, default=250.0, help="pass limit per echo (ms)")
    ap.add_argument("--timeout", type=float, default=60.0, help="give up on one echo after (s)")
    a = ap.parse_args()
    port = a.port
    if not port:
        ports = glob.glob("/dev/cu.usbmodem*")
        if len(ports) != 1:
            sys.exit(f"name the port; found {ports or 'none'}")
        port = ports[0]
    fd = open_port(port)
    text = "abcdef"
    lat = []
    try:
        for ch in text:
            os.write(fd, ch.encode())
            dt = wait_for(fd, ch.encode(), a.timeout)
            if dt is None:
                print(f"FAIL no echo for {ch!r} within {a.timeout:.0f} s "
                      "(is the Pi at the '> ' prompt?)")
                return 1
            lat.append(dt * 1000)
            print(f"  {ch!r}: {dt * 1000:8.1f} ms")
        for _ in text:                              # erase the line again
            os.write(fd, b"\x7f")
            wait_for(fd, b"\b", a.timeout)
    finally:
        os.close(fd)
    worst = max(lat)
    verdict = "PASS" if worst <= a.max_ms else "FAIL"
    print(f"{verdict} echo latency: max {worst:.1f} ms, "
          f"median {sorted(lat)[len(lat) // 2]:.1f} ms (limit {a.max_ms:.0f} ms)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
