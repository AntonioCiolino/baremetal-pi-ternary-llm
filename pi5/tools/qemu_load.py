#!/usr/bin/env python3
"""QEMU loader arguments for model files of any size (host-only test helper).
QEMU's loader device reads the whole file with one read(); on macOS read() rejects more than 2 GiB
("Failed to read from file: Invalid argument"), so a 4 GiB model cannot be loaded directly. Files over
PIECE bytes are cut into PIECE-sized pieces (cached in TERN_PIECES, default
/Volumes/FastDisk/ai/bitnet-baremetal/qemu-pieces, never the internal disk) and loaded back to back.
The kernel sees the same bytes at the same addresses.
  qemu_load.py FILE ADDR [FILE ADDR ...]   prints the -device arguments (one per line, for sh)
  qemu_load.py --clean                     deletes the cached pieces"""
import os, shutil, sys
PIECE = 1 << 30
CACHE = os.environ.get("TERN_PIECES", "/Volumes/FastDisk/ai/bitnet-baremetal/qemu-pieces")


def pieces(path):
    size = os.path.getsize(path)
    if size <= PIECE:
        return [(path, 0)]
    d = os.path.join(CACHE, os.path.basename(path))
    os.makedirs(d, exist_ok=True)
    stamp = os.path.join(d, "stamp")
    want = f"{os.path.realpath(path)} {size} {os.path.getmtime(path)}"
    n = (size + PIECE - 1) // PIECE
    out = [(os.path.join(d, f"p{i}"), i * PIECE) for i in range(n)]
    if not (os.path.exists(stamp) and open(stamp).read() == want):
        with open(path, "rb") as f:
            for p, off in out:
                with open(p, "wb") as g:
                    left = min(PIECE, size - off)
                    while left:
                        b = f.read(min(left, 64 << 20))
                        g.write(b)
                        left -= len(b)
        open(stamp, "w").write(want)
    return out


def loader_args(path, addr):
    args = []
    for p, off in pieces(path):
        args += ["-device", f"loader,file={p},addr={addr + off:#x},force-raw=on"]
    return args


def main():
    a = sys.argv[1:]
    if a == ["--clean"]:
        shutil.rmtree(CACHE, ignore_errors=True)
        return
    for i in range(0, len(a), 2):
        print("\n".join(x for x in loader_args(a[i], int(a[i + 1], 0)) if x != "-device"))


if __name__ == "__main__":
    main()
