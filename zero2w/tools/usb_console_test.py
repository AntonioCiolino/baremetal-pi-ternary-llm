#!/usr/bin/env python3
"""Hardware check: the Pi Zero 2 W USB CDC-ACM console (micro-USB port to the Mac).
    tools/usb_console_test.py [PORT] [--timeout S] [--prompt TEXT]
PORT defaults to the first /dev/cu.usbmodemZERO2W01* (serial number ZERO2W01 in the descriptor;
the XIAO ESP32-S3 bridge has another name). Sends /help and passes if a command list comes back
within --timeout seconds; with --prompt it then sends that line and passes if any reply arrives.
Exit code 0 = PASS, 1 = FAIL. Needs pyserial (the FastDisk venv, TERN_PYTHON). Not run in CI.
Close screen first: only one program can hold the port.
"""
import argparse
import glob
import sys
import time

PATTERN = "/dev/cu.usbmodemZERO2W01*"


def read_for(ser, seconds, stop=None):
    end = time.time() + seconds
    buf = b""
    while time.time() < end:
        chunk = ser.read(256)
        if chunk:
            buf += chunk
            if stop and stop in buf:
                break
    return buf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", help="serial port (default: " + PATTERN + ")")
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds to wait for each reply")
    ap.add_argument("--prompt", help="also send this line and expect some reply")
    args = ap.parse_args()
    try:
        import serial
    except ImportError:
        print("FAIL: pyserial missing (use the FastDisk venv: $TERN_PYTHON tools/usb_console_test.py)")
        return 1
    port = args.port
    if not port:
        found = sorted(glob.glob(PATTERN))
        if not found:
            print("FAIL: no " + PATTERN + " (cable in the USB port? kernel past SELFTEST PASS? see /usb on the bridge)")
            return 1
        port = found[0]
    ser = serial.Serial(port, 115200, timeout=0.2)
    ser.dtr = True
    ser.rts = True
    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.write(b"/help\r")
    out = read_for(ser, args.timeout, stop=b"/clear")
    if b"/help" not in out and b"/clear" not in out:
        print("FAIL: no /help reply on " + port + " (got %d bytes)" % len(out))
        return 1
    print("/help reply on " + port + ": %d bytes" % len(out))
    if args.prompt:
        read_for(ser, 1.0)
        ser.write(args.prompt.encode() + b"\r")
        out = read_for(ser, max(args.timeout, 60.0), stop=b"ctx=")
        if not out.strip():
            print("FAIL: no reply to the prompt")
            return 1
        print("prompt reply: " + out.decode("utf-8", "replace").strip()[:200])
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
