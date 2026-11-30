#!/usr/bin/env python3
"""Card image tool for the Pi 5 SD loader tests (task pi5-sd-loader).
FEAT-003 part: FAT32 images (MBR + one FAT32 partition) with a manifest, see build_fat() and SCENARIOS:
  mkfat32.py --list                     scenario names
  mkfat32.py --scenario NAME IMG        writes IMG (sparse), IMG.manifest.json (per file: path, size, crc32)
                                        and IMG.expected (the lines tests/run-sdtests.sh --fat must see)
  mkfat32.py --spec SPEC.json IMG       the same from a spec (the dict build_fat() takes, as JSON)
  mkfat32.py --models IMG [--size N] [--piece-mib N|--piece-bytes N] [--txt TEXT] [--skip PIECE]... [--root NAME=PATH]...
                      STEM=MODELFILE...   card with /MODELS/STEM.BIN (+ .B01 ... pieces), MODELS.TXT; see models_spec()
  mkfat32.py --split SRC OUTDIR STEM MIB  writes OUTDIR/STEM.BIN, STEM.B01, ... of MIB MiB each (the last
                                        piece takes the rest) and prints their sizes and crc32
FEAT-002 part: raw pattern images.

  mkfat32.py --raw-pattern IMG SIZE     sparse image IMG of SIZE bytes (K/M/G suffix, a power of 2 for QEMU's
                                        sd-card) whose block i holds pattern_word(i, j) in word j
  mkfat32.py --sum LBA COUNT            prints the 32-bit sum of the pattern words of COUNT blocks from LBA

Block i, word j (little endian, 128 words of 512 bytes):
    (i * 0x9E3779B1 + j * 0x85EBCA6B + 0xA5A5A5A5) mod 2^32
Block 0, word 127 keeps its low 16 bits and gets 0xAA55 in the high half, so bytes 510/511 are 0x55 0xAA
(the boot signature the driver looks for when it adopts a controller). Only blocks 0..PATTERN_BLOCKS-1 and
the last PATTERN_TAIL blocks are written; the rest stays a hole (reads as zeros). src/sdtest.S computes the
same function independently and stays inside those ranges.
"""
import sys, os, json, zlib, struct
import numpy as np

PATTERN_BLOCKS = 16384
PATTERN_TAIL = 64
M = 0xFFFFFFFF


def pattern_blocks(lba, count):
    """Words of blocks lba .. lba+count-1 as a uint32 array of shape (count, 128)."""
    i = (np.arange(lba, lba + count, dtype=np.uint64) & M).astype(np.uint32)
    j = np.arange(128, dtype=np.uint32)
    with np.errstate(over="ignore"):
        w = (i[:, None] * np.uint32(0x9E3779B1) + j[None, :] * np.uint32(0x85EBCA6B) + np.uint32(0xA5A5A5A5)).astype(np.uint32)
    for k in range(count):
        if lba + k == 0:
            w[k, 127] = (int(w[k, 127]) & 0xFFFF) | 0xAA550000
    return w


def pattern_sum(lba, count):
    return int(pattern_blocks(lba, count).astype(np.uint64).sum() & M)


def parse_size(s):
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if s[-1].upper() in mult:
        return int(s[:-1]) * mult[s[-1].upper()]
    return int(s, 0)


def write_pattern(path, size):
    if size % 512 or size < (PATTERN_BLOCKS + PATTERN_TAIL) * 512 or size & (size - 1):
        sys.exit("SIZE must be a power of two of at least %d bytes" % ((PATTERN_BLOCKS + PATTERN_TAIL) * 512))
    nblocks = size // 512
    with open(path, "wb") as f:
        f.truncate(size)
        f.seek(0)
        step = 2048
        for lba in range(0, PATTERN_BLOCKS, step):
            f.write(pattern_blocks(lba, step).astype("<u4").tobytes())
        f.seek((nblocks - PATTERN_TAIL) * 512)
        f.write(pattern_blocks(nblocks - PATTERN_TAIL, PATTERN_TAIL).astype("<u4").tobytes())



# ---------------------------------------------------------------------------------------------------
# FAT32 image writer
SECTOR = 512
PART_LBA = 2048
def n83(name):
    """'BOOT.TXT' -> 11 raw bytes ('BOOT    TXT')."""
    stem, _, ext = name.partition(".")
    assert 1 <= len(stem) <= 8 and len(ext) <= 3, name
    return (stem.upper().ljust(8) + ext.upper().ljust(3)).encode("ascii")
def lfn_checksum(n11):
    s = 0
    for c in n11:
        s = ((((s & 1) << 7) | (s >> 1)) + c) & 0xFF
    return s
def lfn_entries(long, n11):
    """Long-name directory entries in on-disk order (highest sequence number first)."""
    u = long.encode("utf-16-le")
    chars = [struct.unpack_from("<H", u, i)[0] for i in range(0, len(u), 2)] + [0]
    while len(chars) % 13:
        chars.append(0xFFFF)
    n = len(chars) // 13
    ck = lfn_checksum(n11)
    out = []
    for seq in range(n, 0, -1):
        c = chars[(seq - 1) * 13: seq * 13]
        e = bytearray(32)
        e[0] = seq | (0x40 if seq == n else 0)
        struct.pack_into("<5H", e, 1, *c[0:5])
        e[11] = 0x0F
        e[13] = ck
        struct.pack_into("<6H", e, 14, *c[5:11])
        struct.pack_into("<2H", e, 28, *c[11:13])
        out.append(bytes(e))
    return out
def dir_entry(n11, attr, cluster, size, caseflag=False):
    e = bytearray(32)
    e[0:11] = n11
    e[11] = attr
    e[12] = 0x18 if caseflag else 0
    struct.pack_into("<H", e, 14, 0x6000)
    struct.pack_into("<H", e, 16, 0x5A21)
    struct.pack_into("<H", e, 18, 0x5A21)
    struct.pack_into("<H", e, 20, cluster >> 16)
    struct.pack_into("<H", e, 22, 0x6000)
    struct.pack_into("<H", e, 24, 0x5A21)
    struct.pack_into("<H", e, 26, cluster & 0xFFFF)
    struct.pack_into("<I", e, 28, size)
    return bytes(e)
class Content:
    """Deterministic file content: kind rand (seeded), zero (sparse), src (a file)."""
    def __init__(self, f):
        self.size = f.get("size", 0)
        self.kind = f.get("kind", "rand")
        if self.kind == "rand":
            self.data = np.random.default_rng(f.get("seed", 1)).integers(0, 256, self.size, dtype=np.uint8).tobytes()
        elif self.kind == "bytes":
            self.data = f["data"].encode()
            self.size = len(self.data)
        elif self.kind == "src":
            self.src = f["src"]
            self.offset = f.get("offset", 0)             # a slice of the source file (split pieces without copies)
            self.size = f.get("length", os.path.getsize(self.src) - self.offset)
            self.fh = None
    def read(self, off, n):
        n = min(n, self.size - off)
        if n <= 0:
            return b""
        if self.kind in ("rand", "bytes"):
            return self.data[off:off + n]
        if self.kind == "zero":
            return bytes(n)
        if self.fh is None:
            self.fh = open(self.src, "rb")
        self.fh.seek(self.offset + off)
        return self.fh.read(n)
    def crc(self):
        c = 0
        off = 0
        while off < self.size:
            b = self.read(off, 1 << 20)
            c = zlib.crc32(b, c)
            off += len(b)
        return c & M
def build_fat(path, spec):
    """spec keys: size (power of two bytes), spc (1, 8, 64, 128), frag (chunk clusters, 0 = contiguous),
    files [{path, size, kind, seed, src, long (LFN name)}], dirpad {dirpath: filler entries}, lfn (give every
    file a long name), deleted (insert deleted entries), caseflag (NT lower-case bits on every entry),
    neg (negative mode), target (path of the file the chain modes damage; default the first big file).
    Negative modes: fat16, small32, sector1024, nofats, badsig, nopart, freechain, badcluster, earlyeoc,
    cyclic, bigsize."""
    size = spec["size"]
    spc = spec.get("spc", 1)
    neg = spec.get("neg")
    frag = spec.get("frag", 0)
    cb = spc * SECTOR
    total = size // SECTOR - PART_LBA
    reserved, nfats = 32, 2
    if neg == "small32":
        pass                                    # image is small enough for < 65525 clusters
    fatsz = 1
    while True:
        count = (total - reserved - nfats * fatsz) // spc
        need = ((count + 2) * 4 + SECTOR - 1) // SECTOR
        if need <= fatsz:
            break
        fatsz += 1
    # tree: dirs in first-appearance order, children in file order
    dirs = {"/": []}
    contents = {}
    order = []
    for f in spec.get("files", []):
        parts = [p for p in f["path"].split("/") if p]
        d = "/"
        for i, p in enumerate(parts[:-1]):
            nd = d.rstrip("/") + "/" + p
            if nd not in dirs:
                dirs[nd] = []
                dirs[d].append(("dir", p, nd))
            d = nd
        dirs[d].append(("file", parts[-1], f))
        contents[f["path"]] = Content(f)
    for dpath, n in spec.get("dirpad", {}).items():
        for i in range(n):
            dirs[dpath].append(("file", "F%07d.TXT" % i, {"path": dpath.rstrip("/") + "/F%07d.TXT" % i, "size": 0, "kind": "zero"}))
            contents[dirs[dpath][-1][2]["path"]] = Content({"size": 0, "kind": "zero"})
    # entries per directory (for the cluster count)
    def entries_of(dpath):
        ents = []                               # list of byte entries
        if dpath != "/":
            ents += [None, None]                # '.' and '..', filled once clusters are known
        for i, ch in enumerate(dirs[dpath]):
            if spec.get("deleted") and i % 2 == 0:
                ents.append(("del", i))
                if spec.get("lfn"):
                    ents.append(("dellfn", i))
            kind, name, ref = ch
            long = None
            if spec.get("lfn") or (kind == "file" and ref.get("long")):
                long = (ref.get("long") if kind == "file" and ref.get("long") else "Long.Name_of_" + name.lower() + ".extra")
            nl = len(lfn_entries(long, n83(name))) if long else 0
            ents.append(("ent", ch, long, nl))
        return ents
    elist = {d: entries_of(d) for d in dirs}
    def nent(d):
        n = 0
        for e in elist[d]:
            n += 1 if e is None or e[0] in ("del", "dellfn") else 1 + e[3]
        return n + 1                            # terminator
    # clusters: objects in order (root first)
    objs = [("dir", d) for d in dirs] + [("file", p) for p in contents if contents[p].size > 0]
    need = {}
    for kind, key in objs:
        need[(kind, key)] = ((nent(key) * 32 + cb - 1) // cb) if kind == "dir" else ((contents[key].size + cb - 1) // cb)
    chains = {k: [] for k in need}
    cursor = 2
    chains[("dir", "/")] = list(range(cursor, cursor + need[("dir", "/")]))
    cursor += need[("dir", "/")]
    pending = {k: v for k, v in need.items() if k != ("dir", "/")}
    if frag:
        while any(pending.values()):
            for k in list(pending):
                n = min(frag, pending[k])
                chains[k] += range(cursor, cursor + n)
                cursor += n
                pending[k] -= n
    else:
        for k in pending:
            chains[k] += range(cursor, cursor + pending[k])
            cursor += pending[k]
    if cursor > count + 2:
        sys.exit("image too small: need %d clusters, have %d" % (cursor - 2, count))
    fat = np.zeros(count + 2, dtype=np.uint32)
    fat[0] = 0x0FFFFFF8
    fat[1] = 0x0FFFFFFF
    for k, ch in chains.items():
        for a, b in zip(ch, ch[1:]):
            fat[a] = b
        if ch:
            fat[ch[-1]] = 0x0FFFFFFF
    # directory bytes
    def first(k):
        return chains[k][0] if chains.get(k) else 0
    sizes_override = {}
    target = spec.get("target")
    if neg in ("freechain", "badcluster", "earlyeoc", "cyclic", "bigsize"):
        if target is None:
            big = [p for p in contents if contents[p].size >= 10 * cb and p != "/"]
            target = big[0] if big else None
        if target is None or len(chains[("file", target)]) < 4:
            sys.exit("negative mode %s needs a target file of at least 4 clusters" % neg)
        ch = chains[("file", target)]
        if neg == "freechain":
            fat[ch[1]] = 0
        elif neg == "badcluster":
            fat[ch[1]] = 0x0FFFFFF7
        elif neg == "earlyeoc":
            fat[ch[1]] = 0x0FFFFFFF
        elif neg == "cyclic":
            fat[ch[2]] = ch[1]
        elif neg == "bigsize":
            sizes_override[target] = 0x04800000
    dbytes = {}
    for d in dirs:
        out = bytearray()
        parent = None
        if d != "/":
            parent = d.rsplit("/", 1)[0] or "/"
        for e in elist[d]:
            if e is None:
                if not out:
                    out += dir_entry(b".          ", 0x10, first(("dir", d)), 0)
                else:
                    pc = 0 if parent == "/" else first(("dir", parent))
                    out += dir_entry(b"..         ", 0x10, pc, 0)
            elif e[0] == "del":
                out += dir_entry(b"\xE5ELETED TXT", 0x20, 3, 100)
            elif e[0] == "dellfn":
                x = bytearray(lfn_entries("deleted.txt", b"DELETED TXT")[0])
                x[0] = 0xE5
                out += x
            else:
                _, ch, long, nl = e
                kind, name, ref = ch
                n11 = n83(name)
                if long:
                    for x in lfn_entries(long, n11):
                        out += x
                if kind == "dir":
                    out += dir_entry(n11, 0x10, first(("dir", ref)), 0, spec.get("caseflag", False))
                else:
                    sz = sizes_override.get(ref["path"], contents[ref["path"]].size)
                    out += dir_entry(n11, 0x20, first(("file", ref["path"])), sz, spec.get("caseflag", False))
        dbytes[d] = bytes(out)
    # write the image
    data_start = reserved + nfats * fatsz
    with open(path, "wb") as fh:
        fh.truncate(size)
        ptype = {"nopart": 0x83}.get(neg, 0x0C)
        mbr = bytearray(512)
        mbr[446] = 0x80
        mbr[447:450] = b"\xFE\xFF\xFF"
        mbr[450] = ptype
        mbr[451:454] = b"\xFE\xFF\xFF"
        struct.pack_into("<II", mbr, 454, PART_LBA, total)
        mbr[510:512] = b"\x55\xAA" if neg != "badsig" else b"\x00\x00"
        fh.write(mbr)
        bs = bytearray(512)
        bs[0:3] = b"\xEB\x58\x90"
        bs[3:11] = b"MSWIN4.1"
        bps = 1024 if neg == "sector1024" else 512
        struct.pack_into("<H", bs, 11, bps)
        bs[13] = spc
        struct.pack_into("<H", bs, 14, reserved)
        bs[16] = 0 if neg == "nofats" else nfats
        struct.pack_into("<H", bs, 17, 0)
        struct.pack_into("<H", bs, 19, 0)
        bs[21] = 0xF8
        struct.pack_into("<H", bs, 22, 0)
        struct.pack_into("<HHI", bs, 24, 63, 255, PART_LBA)
        struct.pack_into("<I", bs, 32, total)
        struct.pack_into("<I", bs, 36, fatsz)
        struct.pack_into("<IHH", bs, 40, 0, 0, 0)
        struct.pack_into("<I", bs, 44, 2)
        struct.pack_into("<HH", bs, 48, 1, 6)
        bs[64] = 0x80
        bs[66] = 0x29
        struct.pack_into("<I", bs, 67, 0x12345678)
        bs[71:82] = b"PI5SD      "
        bs[82:90] = b"FAT32   "
        bs[510:512] = b"\x55\xAA"
        if neg == "fat16":
            struct.pack_into("<H", bs, 22, 200)         # FATSz16 != 0: a FAT12/16 volume
            bs[54:62] = b"FAT16   "
        fh.seek(PART_LBA * SECTOR)
        fh.write(bs)
        fh.seek((PART_LBA + 6) * SECTOR)
        fh.write(bs)
        fat_bytes = fat.astype("<u4").tobytes()
        for i in range(nfats):
            fh.seek((PART_LBA + reserved + i * fatsz) * SECTOR)
            fh.write(fat_bytes)
        def cluster_off(c):
            return (PART_LBA + data_start + (c - 2) * spc) * SECTOR
        for d in dirs:
            b = dbytes[d]
            ch = chains[("dir", d)]
            for i, c in enumerate(ch):
                fh.seek(cluster_off(c))
                fh.write(b[i * cb:(i + 1) * cb].ljust(cb, b"\0"))
        for p, c in contents.items():
            ch = chains.get(("file", p), [])
            if c.kind == "zero":
                continue
            for i, cl in enumerate(ch):
                fh.seek(cluster_off(cl))
                fh.write(c.read(i * cb, cb))
    # manifest and expected kernel lines
    files = []
    def walk(d, prefix):
        for kind, name, ref in dirs[d]:
            if kind == "dir":
                if prefix == "":
                    walk(ref, prefix + "/" + name)
            else:
                p = prefix + "/" + name
                c = contents[ref["path"]]
                files.append({"path": p, "size": c.size, "crc32": 0 if spec.get("nocrc") else c.crc(),
                              "chain": len(chains.get(("file", ref["path"]), []))})
    expected = []
    mount_rc = {"fat16": ("fat: not FAT32", 5), "small32": ("fat: not FAT32", 5), "sector1024": ("fat: bad BPB", 4),
                "nofats": ("fat: bad BPB", 4), "badsig": ("fat: bad signature", 2), "nopart": ("fat: no FAT32 partition", 3)}
    if neg in mount_rc:
        expected += [mount_rc[neg][0], "FAT mount failed rc %d" % mount_rc[neg][1]]
    else:
        walk("/", "")
        expected.append("FAT mount ok part %d spc %d clusters %d root 2" % (PART_LBA, spc, count))
        msgs = {"freechain": ("fat: bad cluster in chain", 2), "badcluster": ("fat: bad cluster in chain", 2),
                "earlyeoc": ("fat: chain ends early", 3), "cyclic": ("fat: chain loop", 4), "bigsize": ("fat: size exceeds volume", 5)}
        for f in files:
            bad = neg in msgs and ("/" + f["path"].strip("/")) == ("/" + target.strip("/"))
            if bad:
                expected += [msgs[neg][0], "FAT read failed %s rc %d" % (f["path"], msgs[neg][1])]
            elif f["size"] > (80 << 20):
                expected.append("FAT skip %s size %d" % (f["path"], f["size"]))
            else:
                expected.append("FAT crc32 %s 0x%016x size %d" % (f["path"], f["crc32"], f["size"]))
        expected.append("fat: bad cluster in chain")    # printed by the test kernel's own fat_read(1, ...) check
    with open(path + ".manifest.json", "w") as fh:
        json.dump({"spec_neg": neg, "spc": spc, "clusters": count, "files": files}, fh, indent=1)
    with open(path + ".expected", "w") as fh:
        fh.write("\n".join(expected) + "\n")
    return files
def split_file(src, outdir, stem, mib):
    os.makedirs(outdir, exist_ok=True)
    piece = mib << 20
    total = os.path.getsize(src)
    n = max(1, (total + piece - 1) // piece)
    res = []
    with open(src, "rb") as fh:
        for i in range(n):
            name = "%s.%s" % (stem.upper(), "BIN" if i == 0 else "B%02d" % i)
            buf = fh.read(piece if i < n - 1 else total - piece * (n - 1))
            with open(os.path.join(outdir, name), "wb") as o:
                o.write(buf)
            res.append((name, len(buf), zlib.crc32(buf) & M))
    return res
def scenarios():
    big = 3 * 1024 * 1024 + 123
    models = [{"path": "/MODELS/ALPHA.BIN", "size": 1500000, "seed": 11},
              {"path": "/MODELS/ALPHA.B01", "size": 70001, "seed": 12},
              {"path": "/MODELS/MODELS.TXT", "size": 96, "seed": 13},
              {"path": "/MODELS/BETA.BIN", "size": 4096, "seed": 14}]
    root = [{"path": "/CONFIG.TXT", "size": 700, "seed": 2}, {"path": "/KERNEL8.IMG", "size": big, "seed": 3},
            {"path": "/EMPTY.TXT", "size": 0, "kind": "zero"}]
    S = {}
    S["basic"] = dict(size=64 << 20, spc=1, files=root + models)
    S["spc8"] = dict(size=512 << 20, spc=8, frag=3, files=root + models)
    S["spc64"] = dict(size=4 << 30, spc=64, frag=2, files=root + models)
    S["frag"] = dict(size=64 << 20, spc=1, frag=1, files=root + models)
    S["bigdir"] = dict(size=64 << 20, spc=1, frag=2, dirpad={"/MODELS": 300}, files=root + models)
    S["lfn"] = dict(size=64 << 20, spc=1, frag=1, lfn=True, deleted=True, caseflag=True, files=root + models,
                    dirpad={"/MODELS": 20})
    S["fat16"] = dict(size=64 << 20, spc=1, neg="fat16", files=root)
    S["small32"] = dict(size=16 << 20, spc=1, neg="small32", files=[{"path": "/A.TXT", "size": 100, "seed": 1}])
    S["sector1024"] = dict(size=64 << 20, spc=1, neg="sector1024", files=root)
    S["nofats"] = dict(size=64 << 20, spc=1, neg="nofats", files=root)
    S["badsig"] = dict(size=64 << 20, spc=1, neg="badsig", files=root)
    S["nopart"] = dict(size=64 << 20, spc=1, neg="nopart", files=root)
    for n in ("freechain", "badcluster", "earlyeoc", "cyclic", "bigsize"):
        S[n] = dict(size=64 << 20, spc=1, neg=n, frag=0, files=root + models, target="/MODELS/ALPHA.BIN")
    return S
SCENARIOS = scenarios
def models_spec(models, piece_bytes=None, txt=None, size=None, spc=None, skip=(), root=()):
    """Card with models in /MODELS: models = [(STEM, path)], each written as STEM.BIN (+ STEM.B01 ...) in pieces of
    piece_bytes (default one piece; use a multiple of 2 MiB for models the loader must accept); txt = MODELS.TXT text
    or None; skip = piece names left out (e.g. 'ALPHA.B01'); root = [(NAME8.3, path)] extra root files. Slices of the
    source files are read in place (no copies). The image size is the next power of two above the data (QEMU's sd-card
    needs one) unless given, at least 64 MiB; spc chooses a FAT32-sized cluster count."""
    files, data = [], 0
    for name, path in root:
        files.append({"path": "/" + name, "kind": "src", "src": path})
        data += os.path.getsize(path)
    for stem, path in models:
        total = os.path.getsize(path)
        pb = piece_bytes or total
        n = max(1, (total + pb - 1) // pb)
        for i in range(n):
            nm = "%s.%s" % (stem.upper(), "BIN" if i == 0 else "B%02d" % i)
            ln = min(pb, total - i * pb)
            if nm in skip:
                continue
            files.append({"path": "/MODELS/" + nm, "kind": "src", "src": path, "offset": i * pb, "length": ln})
            data += ln
    if txt is not None:
        files.append({"path": "/MODELS/MODELS.TXT", "kind": "bytes", "data": txt})
        data += len(txt)
    if size is None:
        size = 64 << 20
        while size < data * 1.05 + (16 << 20):
            size *= 2
    if spc is None:
        spc = 1
        for c in (8, 64):
            if size // 512 // c >= 70000:
                spc = c
    return dict(size=size, spc=spc, files=files, nocrc=True)
def models_main(argv):
    """--models IMG [--size N] [--piece-mib N | --piece-bytes N] [--txt TEXT] [--skip NAME]... [--root NAME=PATH]... STEM=PATH..."""
    img, a = argv[0], argv[1:]
    opts = dict(piece_bytes=None, txt=None, size=None, skip=[], root=[])
    models = []
    i = 0
    while i < len(a):
        o = a[i]
        if o == "--size":
            opts["size"] = parse_size(a[i + 1]); i += 2
        elif o == "--piece-mib":
            opts["piece_bytes"] = int(a[i + 1]) << 20; i += 2
        elif o == "--piece-bytes":
            opts["piece_bytes"] = int(a[i + 1]); i += 2
        elif o == "--txt":
            opts["txt"] = a[i + 1].encode().decode("unicode_escape"); i += 2
        elif o == "--skip":
            opts["skip"].append(a[i + 1].upper()); i += 2
        elif o == "--root":
            k, v = a[i + 1].split("=", 1); opts["root"].append((k, v)); i += 2
        else:
            k, v = o.split("=", 1); models.append((k, v)); i += 1
    spec = models_spec(models, **opts)
    build_fat(img, spec)
def main(argv):
    if len(argv) == 4 and argv[1] == "--raw-pattern":
        write_pattern(argv[2], parse_size(argv[3]))
    elif len(argv) == 2 and argv[1] == "--list":
        print(" ".join(scenarios()))
    elif len(argv) == 4 and argv[1] == "--scenario":
        build_fat(argv[3], scenarios()[argv[2]])
    elif len(argv) == 4 and argv[1] == "--spec":
        build_fat(argv[3], json.load(open(argv[2])))
    elif len(argv) == 6 and argv[1] == "--split":
        for n, sz, c in split_file(argv[2], argv[3], argv[4], int(argv[5])):
            print(n, sz, "0x%08x" % c)
    elif len(argv) >= 3 and argv[1] == "--models":
        models_main(argv[2:])
    elif len(argv) == 4 and argv[1] == "--sum":
        print("0x%08x" % pattern_sum(int(argv[2], 0), int(argv[3], 0)))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
