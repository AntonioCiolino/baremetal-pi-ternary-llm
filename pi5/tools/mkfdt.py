#!/usr/bin/env python3
"""Builds the test device trees and the expected memory-map output for tests/run-sdtests.sh --mem
(FEAT-001 of pi5-sd-loader).

  mkfdt.py OUTDIR --ram-base 0x.. --ram-end 0x.. --model-base 0x.. --fdt-addr 0x..

writes OUTDIR/NAME.dtb (absent for the no-DTB cases) and OUTDIR/NAME.expected for every case and
prints the case names. The expected file is what a -DMEM_TEST kernel (src/memtest.S) must print
between MEMTEST BEGIN and MEMTEST END. It is computed here, independently of the kernel code, from the
rules in .agents/tasks/pi5-sd-loader/plan.md decision 1-3:
  free = the /memory ranges (granules fully inside; all RAM when there is no usable DTB or no
  /memory range) minus RAM_BASE..MODEL_BASE, the DTB blob, the /chosen initrd range, the memreserve
  entries and the /reserved-memory children with a reg, each rounded outward to 2 MiB granules.
The allocator sequence in memtest.S is replayed here (first fit, shrink, free by owner).
Cases cover cells 2/2 and 1/1, several banks, memreserve, reserved-memory children with and without
reg and no-map, the reserved-memory node's own cell sizes (and the 2/2 default), unaligned ranges,
look-alike nodes that must be ignored (memory-controller, nested memory), odd reg lengths, cells
values other than 1 or 2, a truncated blob (at a token and inside a name), a wrong magic and no DTB.
"""
import os, struct, sys

G = 1 << 21
MIB = 1 << 20
GIB = 1 << 30


def pad4(b):
    return b + bytes(-len(b) % 4)


class Dtb:
    def __init__(self):
        self.strings = bytearray()
        self.offs = {}
        self.st = bytearray()

    def nameoff(self, n):
        if n not in self.offs:
            self.offs[n] = len(self.strings)
            self.strings += n.encode() + b"\0"
        return self.offs[n]

    def begin(self, name):
        self.st += struct.pack(">I", 1) + pad4(name.encode() + b"\0")

    def end(self):
        self.st += struct.pack(">I", 2)

    def prop(self, name, data):
        self.st += struct.pack(">III", 3, len(data), self.nameoff(name)) + pad4(data)

    def mark(self):
        return len(self.st)


def cells(v, n):
    return struct.pack(">Q", v) if n == 2 else struct.pack(">I", v)


def reg(entries, ac, sc):
    return b"".join(cells(a, ac) + cells(s, sc) for a, s in entries)


def build(c, R, fdt_addr):
    """-> (bytes, effective /memory ranges, effective reserved ranges, blob length)"""
    d = Dtb()
    rac, rsc = c.get("root_cells", (2, 2))
    d.begin("")
    if "root_ac_raw" in c:
        d.prop("#address-cells", struct.pack(">I", c["root_ac_raw"]))
        d.prop("#size-cells", struct.pack(">I", c["root_sc_raw"]))
    else:
        d.prop("#address-cells", struct.pack(">I", rac))
        d.prop("#size-cells", struct.pack(">I", rsc))
    d.begin("memory-controller@7e000000")           # look-alike: not a memory node
    d.prop("reg", reg([(R + 0x1000000, 0x10000000)], 2, 2))
    d.end()
    d.begin("soc")
    d.begin("memory@0")                               # nested one: depth 3, not /memory
    d.prop("device_type", b"memory\0")
    d.prop("reg", reg([(R + 0x20000000, 0x10000000)], 2, 2))
    d.end()
    d.end()
    mem_eff = []
    for i, bank in enumerate(c.get("mem", [])):
        d.begin("memory@%x" % bank[0] if i else "memory")
        d.prop("device_type", b"memory\0")
        data = reg([bank], rac, rsc)
        if c.get("mem_oddlen"):
            data += b"\0\0\0\0"
        d.prop("reg", data)
        d.end()
        if not c.get("mem_oddlen"):
            mem_eff.append(bank)
    ch = d.mark()
    d.begin("chosen")
    if c.get("initrd"):
        s, e = c["initrd"]
        n = c.get("initrd_cells", 2)
        d.prop("linux,initrd-start", cells(s, n))
        d.prop("linux,initrd-end", cells(e, n))
    d.end()
    rsv_eff = []
    cut = None
    if "resmem" in c:
        cut = d.mark()                                # the BEGIN token of reserved-memory starts here
        d.begin("reserved-memory")
        qac, qsc = rac, rsc
        if c.get("resmem_cells") is not None:
            qac, qsc = c["resmem_cells"]
            d.prop("#address-cells", struct.pack(">I", qac))
            d.prop("#size-cells", struct.pack(">I", qsc))
        else:
            qac, qsc = 2, 2                           # the kernel's default (plan decision 2)
        d.prop("ranges", b"")
        for name, r, nomap, odd in c["resmem"]:
            d.begin(name)
            if r is not None:
                data = reg([r], qac, qsc)
                if odd:
                    data += b"\0\0\0\0"
                d.prop("reg", data)
                if not odd:
                    rsv_eff.append(r)
            if nomap:
                d.prop("no-map", b"")
            d.begin("grandchild")                      # depth 4: ignored
            d.prop("reg", reg([(R + 0x7000000, 0x1000000)], 2, 2))
            d.end()
            d.end()
        d.end()
    d.end()
    d.st += struct.pack(">I", 9)
    rsvmap = b"".join(struct.pack(">QQ", a, s) for a, s in c.get("memreserve", [])) + bytes(16)
    for a, s in c.get("memreserve", []):
        rsv_eff.append((a, s))
    off_rsv = 40
    st = bytes(d.st)
    strings = bytes(d.strings)
    if c.get("strings_first"):
        off_str = off_rsv + len(rsvmap)
        off_st = off_str + len(strings) + (-len(strings) % 4)
        body = rsvmap + strings + bytes(-len(strings) % 4) + st
    else:
        off_st = off_rsv + len(rsvmap)
        off_str = off_st + len(st)
        body = rsvmap + st + strings
    total = 40 + len(body)
    cutlen = None
    if c.get("trunc") and cut is not None:
        # keep everything before the reserved-memory token (trunc 1) or cut inside its name (trunc 2)
        keep = off_st + cut + (0 if c["trunc"] == 1 else 4 + 3)
        total = keep
        rsv_eff = [x for x in rsv_eff if x in c.get("memreserve", [])]
        cutlen = total
    hdr = struct.pack(">IIIIIIIIII", 0xD00DFEED if not c.get("badmagic") else 0xD00DFEEC, total, off_st,
                      off_str, off_rsv, 17, 16, 0, len(strings), len(st))
    blob = hdr + body
    return blob[:total] if cutlen else blob, mem_eff, rsv_eff, total


def expect(c, R, END, MB, fdt_addr, blob_len, mem_eff, rsv_eff, nodtb):
    N = (END - R) // G
    st = [0xFF] * N

    def mark(s, e, v, inward):
        s = max(s, R)
        e = min(e, END)
        if e <= s:
            return
        a = (s - R + (G - 1) // 1) // G if inward else (s - R) // G
        if inward:
            a = (s - R + G - 1) // G
            b = (e - R) // G
        else:
            b = (e - R + G - 1) // G
        for i in range(a, min(b, N)):
            st[i] = v
    if nodtb or c.get("badmagic") or not mem_eff:
        mark(R, END, 0, False)
    else:
        for a, s in mem_eff:
            mark(a, a + s, 0, True)
    mark(R, MB, 0xFF, False)
    if not nodtb and not c.get("badmagic"):
        mark(fdt_addr, fdt_addr + blob_len, 0xFF, False)
        if c.get("initrd"):
            mark(c["initrd"][0], c["initrd"][1], 0xFF, False)
        for a, s in rsv_eff:
            mark(a, a + s, 0xFF, False)
    return st


def runs(st, R):
    out, i = [], 0
    while i < len(st):
        j = i
        while j < len(st) and st[j] == st[i]:
            j += 1
        v = st[i]
        tag = "free" if v == 0 else ("rsv" if v == 0xFF else "slot %d" % (v - 1))
        out.append("%s 0x%016x-0x%016x" % (tag, R + i * G, R + j * G))
        i = j
    return out


def largest(st):
    best, bs, i = 0, 0, 0
    while i < len(st):
        if st[i] == 0:
            j = i
            while j < len(st) and st[j] == 0:
                j += 1
            if j - i > best:
                best, bs = j - i, i
            i = j
        else:
            i += 1
    return bs, best


def report(st, R):
    free = sum(1 for v in st if v == 0)
    lb, ln = largest(st)
    return ["mem free %d MiB largest %d MiB" % (free * G // MIB, ln * G // MIB)] + runs(st, R)


def alloc(st, nbytes, owner, R):
    if nbytes == 0 or nbytes > len(st) * G:
        return 0
    n = (nbytes + G - 1) // G
    i = 0
    while i + n <= len(st):
        if all(v == 0 for v in st[i:i + n]):
            for k in range(i, i + n):
                st[k] = owner
            return R + i * G
        i += 1
    return 0


def sequence(st, R):
    out = ["MEMTEST BEGIN"] + report(st, R)
    a1 = alloc(st, 1, 1, R)
    out.append("ALLOC a1 0x%016x" % a1)
    a2 = alloc(st, 5 * MIB, 2, R)
    out.append("ALLOC a2 0x%016x" % a2)
    a3 = alloc(st, 0x7FFFFFFFFFF, 3, R)
    out.append("ALLOC a3 0x%016x" % a3)
    freed = 0
    if a2:
        i = (a2 - R) // G + 1                           # keep 2 MiB = one granule
        while i < len(st) and st[i] == 2:
            st[i] = 0
            freed += G
            i += 1
    out.append("SHRINK freed MiB %d" % (freed // MIB))
    a4 = alloc(st, 2 * MIB, 3, R)
    out.append("ALLOC a4 0x%016x" % a4)
    fo = 0
    for i in range(len(st)):
        if st[i] == 2:
            st[i] = 0
            fo += G
    out.append("FREE_OWNER freed MiB %d" % (fo // MIB))
    lb, ln = largest(st)
    out.append("LARGEST base 0x%016x" % (R + lb * G if ln else 0))
    out.append("LARGEST MiB %d" % (ln * G // MIB))
    a5 = alloc(st, ln * G, 4, R)
    out.append("ALLOC a5 0x%016x" % a5)
    out.append("FREE MiB %d" % (sum(1 for v in st if v == 0) * G // MIB))
    out += report(st, R)
    out.append("MEMTEST END")
    return out


def cases(R, END, MB):
    k = 0x1000
    return {
        "e2e": dict(
            mem=[(R, END - R)], resmem_cells=(2, 2),
            resmem=[("arena-res", (MB + 0x400000, 64 * MIB), False, False)]),
        "cells22": dict(
            mem=[(R, 2 * GIB), (R + 4 * GIB, 2 * GIB)],
            memreserve=[(R + 0x30000000 + 0x1234, 0x10000), (R + 0x100000000 + 0x2000000, 3 * MIB)],
            resmem_cells=(2, 2),
            resmem=[("linux,cma", (R + 0x50000000, 64 * MIB), False, False),
                    ("nodata", None, False, False),
                    ("fw@%x" % (R + 0x70001000), (R + 0x70001000, k), True, False)],
            initrd=(R + 0x20000000, R + 0x20000000 + 5 * MIB + 100)),
        "cells11": dict(
            root_cells=(1, 1), mem=[(R, GIB), (R + 2 * GIB, GIB)],
            resmem_cells=(1, 1),
            resmem=[("a", (R + 0x20000000, 0x300000), False, False), ("b", (R + 0x20600000, k), True, False)],
            initrd=(R + 0x08000000, R + 0x08000000 + 3 * MIB), initrd_cells=1),
        "rsvdefault": dict(
            mem=[(R, 3 * GIB)], resmem=[("buf", (R + 0x40000000, 10 * MIB), False, False)]),
        "nomemory": dict(
            memreserve=[(R + 0x10000000, 1)],
            resmem_cells=(2, 2), resmem=[("x", (R + 0x4000000, 0x400000), False, False)]),
        "unaligned": dict(
            mem=[(R + 0x2345678, 50 * MIB + 0x123), (R + 0x20000000 + 5, 40 * MIB)],
            memreserve=[(R + 0x20000000 + G - 1, 2), (R + 0x28000000, 1)],
            resmem_cells=(2, 2), resmem=[("y", (R + 0x30000000 + 1, G), False, False)]),
        "oddlen": dict(
            mem=[(R, GIB)], mem_oddlen=True, memreserve=[(R + 0x10000000, 4 * MIB)],
            resmem_cells=(2, 2), resmem=[("odd", (R + 0x4000000, 0x400000), False, True)]),
        "cells3": dict(
            root_ac_raw=3, root_sc_raw=0, mem=[(R, GIB)],
            resmem_cells=(2, 2), resmem=[("z", (R + 0x10000000, 8 * MIB), False, False)]),
        "trunc1": dict(
            strings_first=True, trunc=1, mem=[(R, GIB)], memreserve=[(R + 0x20000000, 4 * MIB)],
            resmem_cells=(2, 2), resmem=[("lost", (R + 0x30000000, 8 * MIB), False, False)]),
        "trunc2": dict(
            strings_first=True, trunc=2, mem=[(R, GIB)], memreserve=[(R + 0x20000000, 4 * MIB)],
            resmem_cells=(2, 2), resmem=[("lost", (R + 0x30000000, 8 * MIB), False, False)]),
        "badmagic": dict(badmagic=True, mem=[(R, GIB)], memreserve=[(R + 0x20000000, 4 * MIB)]),
        "nodtb": dict(nodtb=True),
    }


def main():
    a = sys.argv[1:]
    out = a[0]
    def opt(n):
        return int(a[a.index(n) + 1], 0)
    R, END, MB, FA = opt("--ram-base"), opt("--ram-end"), opt("--model-base"), opt("--fdt-addr")
    os.makedirs(out, exist_ok=True)
    for name, c in cases(R, END, MB).items():
        nodtb = c.get("nodtb", False)
        if nodtb:
            mem_eff, rsv_eff, blen = [], [], 0
        else:
            blob, mem_eff, rsv_eff, blen = build(c, R, FA)
            open(os.path.join(out, name + ".dtb"), "wb").write(blob)
        st = expect(c, R, END, MB, FA, blen, mem_eff, rsv_eff, nodtb)
        open(os.path.join(out, name + ".expected"), "w").write("\n".join(sequence(st, R)) + "\n")
        print(name)


if __name__ == "__main__":
    main()
