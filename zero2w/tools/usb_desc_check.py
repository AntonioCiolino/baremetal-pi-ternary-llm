#!/usr/bin/env python3
"""Validate the USB descriptors inside build/kernel8.img against USB 2.0 and CDC 1.2 rules.

Independent of the assembly source and of usbtests.S: the bytes are located with the
symbols in build/kernel8.map (usb_dev_desc, usb_cfg_ram, usb_osc_ram, usb_qual_desc,
usb_str0..usb_str3) and parsed with a generic descriptor walker.

Usage: usb_desc_check.py [BUILD_DIR]      (default: build next to this script's parent)
Exit 0 and "USB DESC OK" when every rule holds, else prints each violation and exits 1.
"""
import os
import re
import struct
import sys

IMG_BASE = 0x80000      # load address of kernel8.img (linker/link.ld)

errors = []


def err(msg):
    errors.append(msg)


def symbols(map_path):
    syms = {}
    pat = re.compile(r"^\s+([0-9a-f]+)\s+[0-9a-f]+\s+\d+\s+\d+\s+(\S+)$")
    with open(map_path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                syms[m.group(2)] = int(m.group(1), 16)
    return syms


def need(cond, msg):
    if not cond:
        err(msg)


def walk(blob, total):
    """Split a configuration descriptor into (offset, bytes). Records structural errors."""
    out = []
    off = 0
    while off < len(blob) and off < total:
        ln = blob[off]
        if ln < 2 or off + ln > len(blob):
            err("descriptor at offset %d has bad bLength %d" % (off, ln))
            break
        out.append((off, blob[off:off + ln]))
        off += ln
    need(off == total, "descriptors end at %d but wTotalLength is %d" % (off, total))
    return out


def check_config(name, blob, want_type, bulk_mps, dev):
    need(len(blob) >= 9, name + ": too short")
    ln, typ, total, nif, cfgval, istr, attr, maxp = struct.unpack_from("<BBHBBBBB", blob, 0)
    need(ln == 9, name + ": bLength %d != 9" % ln)
    need(typ == want_type, name + ": bDescriptorType %d != %d" % (typ, want_type))
    need(attr & 0x80, name + ": bmAttributes bit 7 (reserved, must be 1) is clear")
    need(cfgval == 1, name + ": bConfigurationValue %d" % cfgval)
    need(total == 75, name + ": wTotalLength %d, expected 75" % total)
    items = walk(blob, total)
    ifaces = {}             # number -> (class, sub, proto, numep)
    eps = []                # (addr, attr, mps, interval, iface)
    cur = None
    func = []               # CDC functional descriptors: (subtype, bytes)
    iad = None
    prev_type = None
    for off, d in items[1:]:
        t = d[1]
        if t == 0x0B:       # interface association
            need(len(d) == 8, name + ": IAD length")
            iad = (d[2], d[3], d[4], d[5], d[6])
            need(prev_type is None, name + ": IAD must precede its first interface")
        elif t == 4:
            need(len(d) == 9, name + ": interface length")
            num, alt, nep, cls, sub, proto, istr2 = d[2:9]
            need(alt == 0, name + ": alternate setting %d" % alt)
            need(num not in ifaces, name + ": duplicate interface %d" % num)
            ifaces[num] = (cls, sub, proto, nep)
            cur = num
        elif t == 0x24:
            need(cur == 0, name + ": CDC functional descriptor outside interface 0")
            need(len(d) >= 4, name + ": functional descriptor too short")
            func.append((d[2], d))
        elif t == 5:
            need(len(d) == 7, name + ": endpoint length")
            addr, at, mps, iv = d[2], d[3], struct.unpack_from("<H", d, 4)[0], d[6]
            eps.append((addr, at, mps, iv, cur))
        else:
            err("%s: unexpected descriptor type %#x at offset %d" % (name, t, off))
        prev_type = t
    need(len(ifaces) == nif, name + ": bNumInterfaces %d but %d interface descriptors" % (nif, len(ifaces)))
    need(sorted(ifaces) == list(range(nif)), name + ": interface numbers not 0..n-1")
    # IAD must cover exactly the CDC function: comm interface 0 and data interface 1
    need(iad is not None, name + ": IAD missing (composite class EF/02/01 needs it)")
    if iad:
        first, count, cls, sub, proto = iad
        need((first, count) == (0, 2), name + ": IAD covers interfaces %d..%d" % (first, first + count - 1))
        need((cls, sub) == (0x02, 0x02), name + ": IAD class/subclass %02x/%02x" % (cls, sub))
    comm = ifaces.get(0)
    data = ifaces.get(1)
    need(comm is not None and comm[0] == 0x02 and comm[1] == 0x02, name + ": interface 0 is not CDC ACM")
    need(data is not None and data[0] == 0x0A, name + ": interface 1 is not CDC data (class 0x0A)")
    if comm:
        need(comm[3] == 1, name + ": interface 0 numEndpoints %d != 1" % comm[3])
    if data:
        need(data[3] == 2, name + ": interface 1 numEndpoints %d != 2" % data[3])
    # CDC functional descriptors, in the order hosts expect
    subs = [s for s, _ in func]
    need(subs == [0x00, 0x01, 0x02, 0x06], name + ": functional descriptor subtypes %s" % subs)
    for s, d in func:
        if s == 0x00:
            need(len(d) == 5 and struct.unpack_from("<H", d, 3)[0] == 0x0110, name + ": CDC header / bcdCDC")
        elif s == 0x01:
            need(len(d) == 5, name + ": call management length")
            need(d[4] == 1, name + ": call management data interface %d" % d[4])
        elif s == 0x02:
            need(len(d) == 4 and d[3] & ~0x0F == 0, name + ": ACM capabilities")
        elif s == 0x06:
            need(len(d) == 5, name + ": union length")
            need(d[3] == 0, name + ": union master %d (must be the communications interface 0)" % d[3])
            need(d[4] == 1, name + ": union slave %d (must be the data interface 1)" % d[4])
    # Endpoints
    addrs = [e[0] for e in eps]
    need(len(set(addrs)) == len(addrs), name + ": duplicate endpoint address")
    by_if = {}
    for e in eps:
        by_if.setdefault(e[4], []).append(e)
    need(len(by_if.get(0, [])) == 1, name + ": interface 0 endpoint count")
    need(len(by_if.get(1, [])) == 2, name + ": interface 1 endpoint count")
    for addr, at, mps, iv, ifn in eps:
        need(addr & 0x0F != 0, name + ": endpoint %#x uses number 0" % addr)
        ttype = at & 3
        if ifn == 0:
            need(ttype == 3 and addr & 0x80, name + ": notification endpoint %#x must be interrupt IN" % addr)
            need(mps <= 64 and mps >= 8, name + ": interrupt wMaxPacketSize %d" % mps)
            need(iv >= 1, name + ": interrupt interval 0")
        else:
            need(ttype == 2, name + ": data endpoint %#x is not bulk" % addr)
            need(mps == bulk_mps, name + ": bulk wMaxPacketSize %d, expected %d" % (mps, bulk_mps))
            need(iv == 0, name + ": bulk bInterval %d" % iv)
    dirs = sorted(a & 0x80 for a, at, *_ in eps if at & 3 == 2)
    need(dirs == [0, 0x80], name + ": data interface needs one bulk IN and one bulk OUT")
    return blob[:total]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    bdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "build")
    syms = symbols(os.path.join(bdir, "kernel8.map"))
    with open(os.path.join(bdir, "kernel8.img"), "rb") as f:
        img = f.read()

    def at(sym, n):
        if sym not in syms:
            err("symbol %s not found in kernel8.map" % sym)
            return b"\0" * n
        o = syms[sym] - IMG_BASE
        if o < 0 or o + n > len(img):
            err("symbol %s outside the image" % sym)
            return b"\0" * n
        return img[o:o + n]

    # Device descriptor
    dev = at("usb_dev_desc", 18)
    (ln, typ, bcd, cls, sub, proto, mps0, vid, pid, bcddev, iman, iprod, iser, ncfg) = \
        struct.unpack("<BBHBBBBHHHBBBB", dev)
    need(ln == 18 and typ == 1, "device descriptor header %d/%d" % (ln, typ))
    need(bcd == 0x0200, "bcdUSB %#x" % bcd)
    need((cls, sub, proto) == (0xEF, 0x02, 0x01), "device class %02x/%02x/%02x, IAD needs EF/02/01" % (cls, sub, proto))
    need(mps0 in (8, 16, 32, 64), "bMaxPacketSize0 %d" % mps0)
    need(vid != 0, "idVendor is 0")
    need((vid, pid) == (0x1209, 0x0001), "VID:PID %04x:%04x" % (vid, pid))
    need(ncfg == 1, "bNumConfigurations %d" % ncfg)
    need(len({iman, iprod, iser}) == 3 and 0 not in (iman, iprod, iser), "string indexes %d %d %d" % (iman, iprod, iser))

    # Configurations: high speed active, other-speed has the opposite bulk size
    cfg = at("usb_cfg_ram", 128)
    osc = at("usb_osc_ram", 128)
    c = check_config("configuration", cfg, 2, 512, dev)
    o = check_config("other-speed", osc, 7, 64, dev)
    if len(c) == len(o):
        diff = [i for i in range(len(c)) if c[i] != o[i]]
        allowed = {1, 65, 66, 72, 73}
        need(set(diff) <= allowed, "other-speed differs from configuration at offsets %s" % sorted(set(diff) - allowed))

    # Qualifier must describe the same device
    q = at("usb_qual_desc", 10)
    need(q[0] == 10 and q[1] == 6, "qualifier header")
    need(q[2:7] == dev[2:7] and q[7] == dev[7] and q[8] == dev[17], "qualifier does not match the device descriptor")
    need(q[9] == 0, "qualifier reserved byte")

    # Strings
    strs = {}
    for i in range(4):
        hdr = at("usb_str%d" % i, 2)
        ln = hdr[0]
        s = at("usb_str%d" % i, ln)
        need(s[1] == 3, "string %d type %d" % (i, s[1]))
        need(ln % 2 == 0 and ln >= 4, "string %d length %d" % (i, ln))
        strs[i] = s
    need(strs[0][2:4] == b"\x09\x04", "language id is not 0x0409")
    texts = {}
    for i in (1, 2, 3):
        raw = strs[i][2:]
        need(raw[1::2] == b"\0" * (len(raw) // 2), "string %d is not ASCII in UTF-16LE" % i)
        texts[i] = raw[0::2].decode("ascii", "replace")
    need(len(texts[1]) >= 1 and len(texts[2]) >= 1, "empty manufacturer or product string")
    need(re.fullmatch(r"[A-Za-z0-9]{1,126}", texts[3] or "") is not None, "serial %r must be alphanumeric" % texts[3])
    need(texts[3] == "ZERO2W01", "serial string %r (macOS port name depends on it)" % texts[3])

    if errors:
        for e in errors:
            print("FAIL usb_desc_check: " + e)
        return 1
    print("USB DESC OK  VID:PID %04x:%04x  config %d bytes  serial %s" % (vid, pid, len(c), texts[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
