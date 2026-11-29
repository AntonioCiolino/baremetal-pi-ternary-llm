#!/usr/bin/env python3
"""Host helper: type lines into the prompt loop under QEMU and print the transcript.
Boots the default kernel (build/run-chat, as scripts/run-chat.sh) with MODEL.bin at 0x00800000,
waits for each "> " prompt, sends the next line, and stops after the last reply.

  python tools/chat_drive.py MODEL.bin "line 1" "line 2" ... [--timeout 600]
"""
import os, subprocess, sys, time, threading, queue

def main():
    a = sys.argv[1:]
    timeout = 600.0
    if "--timeout" in a:
        i = a.index("--timeout"); timeout = float(a[i + 1]); del a[i:i + 2]
    model, lines = a[0], a[1:]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PATH="/opt/homebrew/bin:/opt/homebrew/opt/llvm/bin:" + os.environ["PATH"])
    subprocess.run(["make", "BUILD=build/run-chat"], cwd=root, env=env, check=True, stdout=subprocess.DEVNULL)
    p = subprocess.Popen(["qemu-system-aarch64", "-M", "raspi3b", "-kernel", f"{root}/build/run-chat/kernel8.img",
                          "-device", f"loader,file={model},addr=0x00800000,force-raw=on",
                          "-serial", "stdio", "-display", "none", "-monitor", "none"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(c) for c in iter(lambda: p.stdout.read(1), b"")], daemon=True).start()
    got = b""
    def wait_prompt():
        nonlocal got
        end = time.time() + timeout
        while time.time() < end:
            try:
                c = q.get(timeout=0.2)
            except queue.Empty:
                continue
            got += c
            sys.stdout.write(c.decode("utf-8", "replace")); sys.stdout.flush()
            if got.endswith(b"\r\n> "):
                return True
        return False
    try:
        for line in lines:
            if not wait_prompt():
                print("\n[timeout waiting for the prompt]"); return 1
            p.stdin.write(line.encode() + b"\n"); p.stdin.flush()
        wait_prompt()
        print()
    finally:
        p.kill(); p.wait()
    return 0

if __name__ == "__main__":
    sys.exit(main())
