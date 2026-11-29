#!/usr/bin/env python3
"""Host-only driver for the header-UART console test (tests/run-hdrtests.sh, group H3).
  hdr_test.py MODEL.bin KERNEL.elf [--timeout S]
Runs a kernel built with -DNO_SELFTEST -DCHAT_TRACE -DHDR_TEST under QEMU virt with TWO serial
ports (QEMU's first PL011 = the debug UART, the second = the test double of the header UART), each
on its own unix socket, and checks the console fan-out and fan-in of src/boot.S:
  1. both consoles show the prompt "> " and the start line "ctx=0/N" (fan-out of uart_puts/putc)
  2. "/clear" typed on UART 0 gives another "ctx=0/N" on BOTH consoles
  3. "/clear" typed on UART 1 gives another "ctx=0/N" on BOTH consoles (fan-in of uart_getc)
  4. a prompt line typed on UART 1 gets its reply on both consoles, and everything printed after
     the line was sent is byte-identical on both, ending in a new prompt with ctx=P/N, P > 0.
Exit 0 on success, 1 with a message on any mismatch or timeout.
  hdr_test.py --client MODEL.bin KERNEL.elf
Same kernel, but UART 1 is a TCP port and tools/pi5_client.py (the host client used over the ESP32-S3
bridge) talks to it with `chat`; the reply it returns must be non-empty and appear on UART 0 too.
  hdr_test.py --port-order
Host only: pi5_client.default_port() prefers /dev/cu.usbmodem* (the bridge), then /dev/cu.usbserial-*."""
import os, re, socket, struct, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qemu_load

class Port:
    def __init__(self, path):
        self.path, self.buf, self.s = path, b"", None
    def connect(self, deadline):
        while time.time() < deadline:
            try:
                s = socket.socket(socket.AF_UNIX)
                s.connect(self.path)
                s.setblocking(False)
                self.s = s
                return
            except OSError:
                time.sleep(0.05)
        raise SystemExit("FAIL: QEMU did not open " + self.path)
    def pump(self):
        try:
            d = self.s.recv(65536)
            self.buf += d
            return bool(d)
        except BlockingIOError:
            return False
    def send(self, b):
        self.s.sendall(b)

def client_test(model, kernel):
    import glob
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    qemu_args = os.environ.get("TERN_QEMU_ARGS", "-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G").split()
    addr = int(os.environ.get("TERN_MODEL_BASE", "0x40800000"), 0)
    cfg_addr = os.environ.get("TERN_CFG_ADDR", "0x1EFF0000")
    tmp = tempfile.mkdtemp(prefix="hdrclient")
    cfg = os.path.join(tmp, "cfg.bin")
    open(cfg, "wb").write(b"CHATCFG1" + struct.pack("<II", 8, 12))
    out0 = os.path.join(tmp, "uart0.txt")
    q = subprocess.Popen(["qemu-system-aarch64", *qemu_args, "-kernel", kernel, *qemu_load.loader_args(model, addr),
                          "-device", f"loader,file={cfg},addr={cfg_addr},force-raw=on", "-display", "none", "-monitor", "none",
                          "-serial", f"file:{out0}", "-serial", f"tcp:127.0.0.1:{port},server=on,wait=off"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run([sys.executable, os.path.join(here, "pi5_client.py"), "--port", f"socket://127.0.0.1:{port}",
                            "--timeout", "30", "chat", "the world"], capture_output=True, text=True, timeout=90)
        reply = r.stdout.strip()
        time.sleep(0.3)
        seen = open(out0, "rb").read().decode(errors="replace")
        if r.returncode != 0 or not reply:
            print("FAIL: pi5_client over the header console:", r.returncode, r.stderr[-300:])
            return 1
        if reply not in seen.replace("\r", ""):
            print(f"FAIL: reply {reply!r} not on UART 0: {seen[-300:]!r}")
            return 1
    finally:
        q.kill(); q.wait()
    print("PASS pi5_client chat over the header console (reply also on the debug UART)")
    return 0

def port_order():
    import glob
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pi5_client
    real = glob.glob
    saved = os.environ.pop("PI5_PORT", None)
    try:
        def fake(modem, serial):
            return lambda g: sorted(modem if "modem" in g else serial)
        glob.glob = fake(["/dev/cu.usbmodem1101"], ["/dev/cu.usbserial-0001"])
        ok = pi5_client.default_port() == "/dev/cu.usbmodem1101"
        glob.glob = fake([], ["/dev/cu.usbserial-0001"])
        ok = ok and pi5_client.default_port() == "/dev/cu.usbserial-0001"
        glob.glob = fake([], [])
        ok = ok and pi5_client.default_port() is None
        os.environ["PI5_PORT"] = "/dev/cu.x"
        ok = ok and pi5_client.default_port() == "/dev/cu.x"
    finally:
        glob.glob = real
        os.environ.pop("PI5_PORT", None)
        if saved:
            os.environ["PI5_PORT"] = saved
    print("PASS pi5_client default port: usbmodem (bridge) before usbserial, PI5_PORT first" if ok else "FAIL: default_port order")
    return 0 if ok else 1

def main():
    if sys.argv[1:2] == ["--port-order"]:
        return port_order()
    if sys.argv[1:2] == ["--client"]:
        return client_test(sys.argv[2], sys.argv[3])
    a = [x for x in sys.argv[1:]]
    timeout = 60.0
    if "--timeout" in a:
        i = a.index("--timeout")
        timeout = float(a[i + 1])
        del a[i:i + 2]
    model, kernel = a[0], a[1]
    qemu_args = os.environ.get("TERN_QEMU_ARGS", "-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G").split()
    addr = int(os.environ.get("TERN_MODEL_BASE", "0x40800000"), 0)
    cfg_addr = os.environ.get("TERN_CFG_ADDR", "0x1EFF0000")
    tmp = tempfile.mkdtemp(prefix="hdrtest")
    cfg = os.path.join(tmp, "cfg.bin")
    open(cfg, "wb").write(b"CHATCFG1" + struct.pack("<II", 8, 12))
    paths = [os.path.join(tmp, "s0"), os.path.join(tmp, "s1")]
    cmd = ["qemu-system-aarch64", *qemu_args, "-kernel", kernel, *qemu_load.loader_args(model, addr),
           "-device", f"loader,file={cfg},addr={cfg_addr},force-raw=on", "-display", "none", "-monitor", "none"]
    for i, p in enumerate(paths):
        cmd += ["-chardev", f"socket,id=c{i},path={p},server=on,wait=on", "-serial", f"chardev:c{i}"]
    q = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ports = [Port(p) for p in paths]
    fail = None
    try:
        end = time.time() + timeout
        for p in ports:
            p.connect(end)
        def wait(pred, what):
            while time.time() < end:
                for p in ports:
                    p.pump()
                if pred():
                    return True
                time.sleep(0.02)
            raise SystemExit(f"FAIL: timeout waiting for {what}\nUART0: {ports[0].buf[-300:]!r}\nUART1: {ports[1].buf[-300:]!r}")
        def count(p, pat):
            return len(re.findall(pat, p.buf))
        wait(lambda: all(p.buf.endswith(b"> ") for p in ports), "the prompt on both consoles")
        for n, p in enumerate(ports):
            if count(p, rb"ctx=0/\d+") < 1:
                raise SystemExit(f"FAIL: UART{n} has no start line ctx=0/N: {p.buf[-200:]!r}")
        print("ok fan-out: prompt and ctx=0/N on both consoles")
        for src in (0, 1):
            before = [count(p, rb"ctx=0/\d+") for p in ports]
            ports[src].send(b"/clear\r")
            wait(lambda: all(count(p, rb"ctx=0/\d+") > b and p.buf.endswith(b"> ") for p, b in zip(ports, before)),
                 f"ctx=0/N on both consoles after /clear typed on UART{src}")
            print(f"ok fan-in: /clear typed on UART{src} answered on both consoles")
        marks = [len(p.buf) for p in ports]
        ports[1].send(b"the world\r")
        wait(lambda: all(re.search(rb"ctx=[1-9]\d*/\d+\r?\n> $", p.buf[m:]) for p, m in zip(ports, marks)),
             "a reply and a new prompt on both consoles after a line typed on UART1")
        t0, t1 = (p.buf[m:] for p, m in zip(ports, marks))
        if t0 != t1:
            raise SystemExit(f"FAIL: consoles differ after the line typed on UART1\nUART0: {t0!r}\nUART1: {t1!r}")
        print("ok reply to a line typed on UART1 is identical on both consoles")
    except SystemExit as e:
        fail = str(e)
    finally:
        q.kill()
        q.wait()
    if fail:
        print(fail)
        return 1
    print("PASS hdr console fan-out and fan-in")
    return 0

if __name__ == "__main__":
    sys.exit(main())
