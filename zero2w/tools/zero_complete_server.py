#!/usr/bin/env python3
"""Code completion from the Pi Zero 2 W for editors with the llama.vscode extension (Kiro, VS Code).

  python3 tools/zero_complete_server.py [--port /dev/cu.usbmodemZERO2W01...] [--listen 127.0.0.1:8013]
                                        [--max-chars 200] [--sample]

Serves a small part of llama.cpp's HTTP API on the Mac and answers it with the Zero over its USB
console (or the bridge): GET /health, GET /v1/models, POST /infill (llama.vscode) and POST /completion.
Each request becomes one "/paste [n_predict]" block on the Zero. The Zero keeps its context between
requests: when the editor text before the cursor (input_prefix + prompt) extends what the Zero
already holds (the previous request plus its completion), only the new characters are sent;
otherwise the server sends /clear and then the last --max-chars characters (default 200, cut at a
line start; Falcon reads about 4 tokens/s, 600 chars took about 30 s). The kernel continues the text
with the continuation rules (ends at a newline after text, a sentence end, eos or n_predict / 64
tokens) and prints it between PASTE-BEGIN and the ctx= line. One request at a time (a lock);
requests with n_predict 0 (llama.vscode cache warm-up) are answered at once without the board.
The suffix and the extra context chunks are not used (the Zero's models have no fill-in-middle).
At start it sends "/temp 0" (greedy) unless --sample. Stdlib only.

Kiro / VS Code settings (llama-vscode):
  "llama-vscode.endpoint": "http://127.0.0.1:8013",
  "llama-vscode.max_parallel_completions": 1,
  "llama-vscode.t_max_predict_ms": 60000,
  "llama-vscode.t_max_prompt_ms": 60000,
  "llama-vscode.ring_n_chunks": 0
"""
import glob, json, os, re, select, sys, termios, threading, time, tty
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

END_RE = re.compile(rb"\r\nctx=(\d+)/(\d+)\r\n")


class Zero:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self.lock = threading.Lock()
        self.held = None        # editor text the Zero's context ends with (None: unknown, /clear next)

    def open(self):
        fd = os.open(self.path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(fd)
        a = termios.tcgetattr(fd)
        a[4] = a[5] = termios.B115200
        a[2] |= termios.CLOCAL | termios.CREAD
        termios.tcsetattr(fd, termios.TCSANOW, a)
        self.fd = fd

    def write(self, b):
        while b:
            try:
                n = os.write(self.fd, b); b = b[n:]
            except BlockingIOError:
                select.select([], [self.fd], [], 1)

    def read_until(self, pat, timeout, buf=b""):
        """Reads until pat (bytes or compiled regex) matches; returns (match or None, buffer)."""
        end = time.time() + timeout
        while True:
            m = pat.search(buf) if hasattr(pat, "search") else (buf.find(pat) >= 0 or None)
            if m:
                return m, buf
            left = end - time.time()
            if left <= 0:
                return None, buf
            r, _, _ = select.select([self.fd], [], [], min(left, 0.2))
            if r:
                try:
                    buf += os.read(self.fd, 4096)
                except BlockingIOError:
                    pass

    def drain(self):
        while True:
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if not r:
                return
            try:
                os.read(self.fd, 4096)
            except BlockingIOError:
                return

    def command(self, line, timeout=10):
        self.drain()
        self.write(line.encode() + b"\r")
        m, buf = self.read_until(b"> ", timeout)
        return buf

    def complete(self, full, max_chars=200, n_predict=0, timeout=180):
        with self.lock:
            return self.complete_locked(full, max_chars, n_predict, timeout)

    def complete_locked(self, full, max_chars, n_predict=0, timeout=180):
        """full = editor text before the cursor -> (completion, info). The caller holds self.lock.
        When full extends the text the Zero already holds (the last request plus its completion),
        only the new part is sent; otherwise /clear, then the last max_chars characters."""
        if True:
            t0 = time.time()
            self.drain()
            if (self.held is not None and len(full) > len(self.held) and full.startswith(self.held)
                    and len(full) - len(self.held) <= max(max_chars, 900)):
                text, mode = full[len(self.held):], "append"
            else:
                self.command("/clear")
                text, mode = tail(full, max_chars), "fresh"
            self.held = None                      # unknown until this request finishes cleanly
            cap = max(1, min(int(n_predict), 1024)) if n_predict and n_predict > 0 else 0
            self.write(b"/paste" + (b" %d" % cap if cap else b"") + b"\r")
            m, buf = self.read_until(b"PASTE-READY\r\n", 10)
            if not m:
                raise RuntimeError("no PASTE-READY (is the Zero at a prompt, running a kernel with /paste?)")
            body = text.replace("\r\n", "\n").replace("\r", "\n")
            self.write(body.encode("utf-8") + b"\n/end\n")
            m, buf = self.read_until(b"PASTE-BEGIN\r\n", 30)
            if not m:
                raise RuntimeError("no PASTE-BEGIN: " + buf[-200:].decode("utf-8", "replace"))
            start = buf.index(b"PASTE-BEGIN\r\n") + len(b"PASTE-BEGIN\r\n")
            m, buf = self.read_until(END_RE, timeout, buf)
            if not m:
                raise RuntimeError("no end of reply within %d s" % timeout)
            m = END_RE.search(buf, start)
            raw = buf[start:m.start()]
            reset = b"ctx full, reset" in raw
            out = raw.replace(b"ctx full, reset\r\n", b"").replace(b"\r\n", b"\n").decode("utf-8", "replace")
            self.read_until(b"> ", 2, buf[m.end():])
            ctx, n = int(m.group(1)), int(m.group(2))
            if not reset and "\ufffd" not in out and ctx < n * 3 // 4:            # keep room: past 3/4 of the context, start fresh
                self.held = full + out            # the context now ends with exactly this text
            return out, {"ms": int((time.time() - t0) * 1000), "ctx": ctx, "mode": mode, "sent": len(text)}


def tail(text, max_chars):
    if len(text) <= max_chars:
        return text
    t = text[-max_chars:]
    nl = t.find("\n")
    return t[nl + 1:] if 0 <= nl < len(t) - 1 else t


def main():
    sys.stdout.reconfigure(line_buffering=True)
    a = sys.argv[1:]

    def opt(n, d=None):
        if n in a:
            i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    port = opt("--port")
    listen = opt("--listen", "127.0.0.1:8013")
    max_chars = int(opt("--max-chars", "200"))
    sample = "--sample" in a
    if not port:
        ports = sorted(glob.glob("/dev/cu.usbmodemZERO2W01*"))
        if not ports and sys.platform.startswith("linux"):
            ports = sorted(glob.glob("/dev/ttyACM*"))
        if not ports:
            sys.exit("no /dev/cu.usbmodemZERO2W01* or /dev/ttyACM* (Zero not on USB?); give --port")
        port = ports[0]
    zero = Zero(port)
    zero.open()
    # llama.vscode sends several requests per pause (the suggestion, then a prefetch of the next one
    # for the text with that suggestion accepted). At about 15 s each they queue up behind the
    # board, so: the newest request wins (an older one still waiting is answered empty at once),
    # and answers are cached by prompt text (repeats cost nothing).
    state = {"newest": 0, "cache": {}}
    state_lock = threading.Lock()
    print(f"[zero] {port}")
    zero.command("")                          # get to a clean prompt
    if not sample:
        print("[zero] " + zero.command("/temp 0").decode("utf-8", "replace").strip().splitlines()[-2:][0])

    class H(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._json(200, {"status": "ok"})
            if self.path.startswith("/v1/models") or self.path.startswith("/models"):
                return self._json(200, {"object": "list", "data": [{"id": "pi-zero-2w", "object": "model"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": "bad json"})
            if self.path.startswith("/infill"):
                text = (req.get("input_prefix") or "") + (req.get("prompt") or "")
            elif self.path.startswith("/completion"):
                text = req.get("prompt") or ""
            else:
                return self._json(404, {"error": "not found"})
            if req.get("n_predict", 1) == 0 or not text.strip():
                return self._json(200, {"content": "", "stop": True, "tokens_cached": 0})
            full = text
            with state_lock:
                if full in state["cache"]:
                    out = state["cache"][full]
                    print(f"[zero] cached: {out!r}")
                    return self._json(200, {"content": out, "stop": True, "tokens_cached": 0})
                state["newest"] += 1
                me = state["newest"]
            with zero.lock:                           # wait for the board; skip if a newer request came
                if me != state["newest"]:
                    print(f"[zero] skipped (a newer request is waiting)")
                    return self._json(200, {"content": "", "stop": True, "tokens_cached": 0})
                try:
                    out, info = zero.complete_locked(full, max_chars, req.get("n_predict", 0))
                except Exception as e:                   # noqa: BLE001 (report to the editor)
                    print(f"[zero] error: {e}")
                    return self._json(500, {"error": str(e)})
            with state_lock:
                if len(state["cache"]) > 200:
                    state["cache"].clear()
                state["cache"][full] = out
            print(f"[zero] {info['mode']}: {info['sent']} chars sent, {len(out)} out, {info['ms']} ms, ctx {info['ctx']}: {out!r}")
            self._json(200, {"content": out, "stop": True, "tokens_cached": 0,
                             "timings": {"predicted_ms": info["ms"]}})

    host, p = listen.rsplit(":", 1)
    srv = ThreadingHTTPServer((host, int(p)), H)
    print(f"[zero] serving http://{host}:{p} (/health, /infill, /completion); Ctrl-C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
