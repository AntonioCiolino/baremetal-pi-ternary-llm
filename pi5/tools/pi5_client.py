#!/usr/bin/env python3
"""Mac host client for the Pi 5 kernel's UART console (FEAT-004 of pi5-qwen-coder). Needs pyserial
(`/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/pip install pyserial`).
  pi5_client.py [--port URL] [--baud 115200] [--timeout S] [--json] complete FILE --line L --col C
                                                              [--model NAME] [--max N]
  pi5_client.py [--port URL] [--model NAME] chat 'text'
URL: a serial device or socket://host:port (the QEMU test: -serial tcp:127.0.0.1:PORT,server,nowait).
Default device: $PI5_PORT, else the first /dev/cu.usbmodem* (the ESP32-S3 bridge of tools/esp32s3-bridge/
shows up as a CircuitPython CDC data port on the header UART, pins 8/10, docs/hardware-bringup-pi5.md), else
the first /dev/cu.usbserial-* (an FTDI/CP210x cable on the debug UART). Both consoles carry the same
conversation, so the client works on either; run only one client or terminal at a time.
complete: puts the marker <CURSOR> into FILE at line L, column C (both 1-based, as an editor shows them;
C counts characters, column 1 is before the first character; a column past the end of the line appends),
selects the model (/model NAME, e.g. coder; the model must be the FIM base model, chat kind 2), sends
/fim, waits for FIM-READY, sends the file in 64-byte chunks paced to the baud rate, then /end, waits for
FIM-END and prints the completion text between FIM-BEGIN and FIM-END (nothing else). --json prints
{"completion", "model", "line", "col", "max_tokens"} for an editor plugin. Errors go to stderr with a
non-zero exit status (the kernel's message is quoted: e.g. 'fim not supported by this model').
chat: sends one prompt line (after /model NAME when given) and prints the reply (the text between the
echoed line and the ctx= status line)."""
import argparse, glob, json, os, sys, time
CHUNK = 64
PORT_GLOBS = ("/dev/cu.usbmodem*", "/dev/cu.usbserial-*")
def default_port():
    """$PI5_PORT, else the first match of PORT_GLOBS in order (bridge first, then a USB-serial cable)"""
    if os.environ.get("PI5_PORT"):
        return os.environ["PI5_PORT"]
    for g in PORT_GLOBS:
        found = sorted(glob.glob(g))
        if found:
            return found[0]
    return None
class Link:
    def __init__(self, url, baud, timeout):
        try:
            import serial
        except ImportError:
            sys.exit("pyserial missing: /Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/pip install pyserial")
        self.sock = url.startswith("socket://")
        self.s = serial.serial_for_url(url, baudrate=baud, timeout=0.2)
        self.baud, self.timeout = baud, timeout
        self.buf = b""
    def write(self, data):
        for i in range(0, len(data), CHUNK):
            part = data[i:i + CHUNK]
            self.s.write(part); self.s.flush()
            if not self.sock:
                time.sleep(len(part) * 10.0 / self.baud)     # let the kernel drain the FIFO
    def wait(self, *tails):
        """read until the buffer ends with / contains one of the byte strings; returns (index, text)"""
        end = time.time() + self.timeout
        while time.time() < end:
            self.buf += self.s.read(4096)
            for i, t in enumerate(tails):
                if t in self.buf:
                    k = self.buf.index(t) + len(t)
                    got, self.buf = self.buf[:k], self.buf[k:]
                    return i, got
        raise TimeoutError(f"timeout waiting for {tails!r}; got {self.buf[-200:]!r}")
    def sync(self):
        """get to a fresh prompt: an empty line makes the kernel print '> ' again"""
        self.s.reset_input_buffer() if not self.sock else None
        self.buf = b""
        self.write(b"\n")
        self.wait(b"\r\n> ")
        self.buf = b""
    def select(self, model):
        if not model:
            return
        self.write(f"/model {model}\n".encode())
        _, got = self.wait(b"\r\n> ")
        if f"model: {model}".encode() not in got:
            raise RuntimeError(f"cannot select model {model!r}: {got.decode(errors='replace').strip()}")
        self.buf = b""
def insert_cursor(text, line, col):
    lines = text.split("\n")
    if not 1 <= line <= len(lines):
        raise ValueError(f"line {line} is outside the file (1..{len(lines)})")
    ln = lines[line - 1]
    if col < 1:
        raise ValueError("col is 1-based")
    c = min(col - 1, len(ln))
    lines[line - 1] = ln[:c] + "<CURSOR>" + ln[c:]
    return "\n".join(lines)
def complete(link, text, line, col, model, maxtok):
    block = insert_cursor(text, line, col)
    link.sync()
    link.select(model)
    if maxtok:
        link.write(f"/fimmax {maxtok}\n".encode())
        link.wait(b"\r\n> ")
    link.write(b"/fim\n")
    i, got = link.wait(b"FIM-READY\r\n", b"\r\n> ")
    if i != 0:
        lines = [l.strip() for l in got.decode(errors="replace").split("\r\n") if l.strip() not in ("", ">", "/fim")]
        raise RuntimeError(lines[-1] if lines else "fim refused")
    link.write(block.replace("\r\n", "\n").encode("utf-8") + b"\n/end\n")
    i, got = link.wait(b"\r\nFIM-END\r\n", b"too long")
    if i != 0:
        link.wait(b"\r\n> ")
        raise RuntimeError("fim block too long (16384 bytes with the template strings)")
    link.wait(b"\r\n> ")
    body = got.split(b"FIM-BEGIN\r\n", 1)
    if len(body) != 2:
        raise RuntimeError(got.decode(errors="replace").strip())
    return body[1][:-len(b"\r\nFIM-END\r\n")].decode("utf-8", "replace")
def chat(link, text, model):
    link.sync()
    link.select(model)
    link.write(text.encode() + b"\n")
    _, got = link.wait(b"\r\n> ")
    s = got.decode("utf-8", "replace")
    first = s.find("\r\n")
    last = s.rfind("\r\nctx=")
    reply = s[first + 2:last] if first >= 0 and last > first else s
    return "\n".join(l for l in reply.split("\r\n") if not l.startswith("CHAT ")).strip("\n")
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", default=default_port())
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for each answer")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--model", default=None, help="model NAME or number (/model), e.g. coder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("complete")
    c.add_argument("file")
    c.add_argument("--line", type=int, required=True)
    c.add_argument("--col", type=int, required=True)
    c.add_argument("--model", dest="model2", default=None)
    c.add_argument("--max", type=int, default=0, help="most tokens to generate (/fimmax)")
    h = sub.add_parser("chat")
    h.add_argument("text")
    h.add_argument("--model", dest="model2", default=None)
    a = ap.parse_args()
    if not a.port:
        sys.exit("no serial port: pass --port /dev/cu.usbmodemXXXX (ESP32-S3 bridge on the header UART), /dev/cu.usbserial-XXXX or socket://host:port")
    model = a.model2 or a.model
    try:
        link = Link(a.port, a.baud, a.timeout)
        if a.cmd == "complete":
            text = open(a.file, encoding="utf-8").read()
            out = complete(link, text, a.line, a.col, model, a.max)
            if a.json:
                print(json.dumps(dict(completion=out, model=model, line=a.line, col=a.col, max_tokens=a.max or None)))
            else:
                sys.stdout.write(out)
        else:
            out = chat(link, a.text, model)
            print(json.dumps(dict(reply=out, model=model)) if a.json else out)
    except (ValueError, RuntimeError, TimeoutError, OSError) as e:
        print(f"pi5_client: {e}", file=sys.stderr)
        return 1
    return 0
if __name__ == "__main__":
    sys.exit(main())
