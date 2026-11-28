"""Host-only: reader/writer for the ternary model file format v2 (see docs/model-format.md
and src/model.inc). Shared by pack_model.py, gen_tiny_model.py and ref_engine.py."""
import struct
import numpy as np

MAGIC = b"TERNLLM\0"
VERSION = 2
HDR_SIZE = 256
ENT = 64
FLAG_TIED, FLAG_SUBLN, FLAG_GATED = 1, 2, 4
TT_TERN2, TT_INT8, TT_F32, TT_F16 = 0, 1, 2, 3
(R_EMBD, R_OUTPUT, R_FNORM, R_ANORM, R_Q, R_K, R_V, R_O, R_FFNNORM, R_GATE, R_UP, R_DOWN,
 R_ASUBNORM, R_FSUBNORM) = range(14)
GLOBAL = 0xFFFF


def tid(layer, role):
    return (layer << 8) | role


def align64(n):
    return (n + 63) & ~63


def pack_ternary(w):
    """w: int array (rows, cols) of -1/0/+1 -> (bytes, row_stride). Codes 00=0 01=+1 11=-1;
    64 weights per 16 bytes: weight i of 16-block k sits in bits [2k+1:2k] of byte i;
    each row is zero padded to a whole number of 64-weight groups, then to 64 bytes."""
    rows, cols = w.shape
    ng = (cols + 63) // 64
    stride = align64(ng * 16)
    code = np.zeros(w.shape, np.uint8)
    code[w == 1] = 1
    code[w == -1] = 3
    padded = np.zeros((rows, ng * 64), np.uint8)
    padded[:, :cols] = code
    g = padded.reshape(rows, ng, 4, 16)  # [row, group, k, i]
    b = g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)
    out = np.zeros((rows, stride), np.uint8)
    out[:, :ng * 16] = b.reshape(rows, ng * 16)
    return out.tobytes(), stride


def unpack_ternary(buf, rows, cols, stride):
    a = np.frombuffer(buf, np.uint8).reshape(rows, stride)
    ng = (cols + 63) // 64
    b = a[:, :ng * 16].reshape(rows, ng, 1, 16)
    k = np.arange(4, dtype=np.uint8).reshape(1, 1, 4, 1)
    c = (b >> (2 * k)) & 3
    c = c.reshape(rows, ng * 64)[:, :cols].astype(np.int8)
    c[c == 3] = -1  # 10 (reserved) is not produced; it would read as 2 and is rejected below
    assert not (c == 2).any(), "reserved code 10 found"
    return c


class Writer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tensors = []  # dict(id,type,rows,cols,data,scale,stride,rscale)
        self.tok = b""
        self.rope = b""

    def add(self, layer, role, ttype, rows, cols, data, scale=0.0, stride=0, rscale=None):
        self.tensors.append(dict(id=tid(layer, role), type=ttype, rows=rows, cols=cols,
                                 data=data, scale=scale, stride=stride, rscale=rscale))

    def add_f32(self, layer, role, arr):
        a = np.ascontiguousarray(arr, np.float32).reshape(1, -1)
        self.add(layer, role, TT_F32, 1, a.shape[1], a.tobytes(), stride=a.shape[1] * 4)

    def add_int8(self, layer, role, q, rowscale):
        rows, cols = q.shape
        stride = align64(cols)
        buf = np.zeros((rows, stride), np.int8)
        buf[:, :cols] = q
        self.add(layer, role, TT_INT8, rows, cols, buf.tobytes(), stride=stride,
                 rscale=np.asarray(rowscale, np.float32).tobytes())

    def add_ternary(self, layer, role, w, scale):
        data, stride = pack_ternary(w)
        self.add(layer, role, TT_TERN2, w.shape[0], w.shape[1], data, scale=float(scale),
                 stride=stride)

    def build(self):
        c = self.cfg
        n = len(self.tensors)
        pos = align64(HDR_SIZE + n * ENT)
        table_off = HDR_SIZE
        body = []
        entries = []

        def place(b):
            nonlocal pos
            off = pos
            body.append((off, b))
            pos = align64(off + len(b))
            return off
        for t in self.tensors:
            off = place(t["data"])
            roff = place(t["rscale"]) if t["rscale"] is not None else 0
            entries.append(struct.pack("<IIIIQQfIQ16x", t["id"], t["type"], t["rows"], t["cols"],
                                       off, align64(len(t["data"])), t["scale"], t["stride"], roff))
        tok_off = place(self.tok) if self.tok else 0
        rope_off = place(self.rope) if self.rope else 0
        total = pos
        hdr = bytearray(HDR_SIZE)
        hdr[0:8] = MAGIC
        struct.pack_into("<IIQ", hdr, 8, VERSION, HDR_SIZE, total)
        struct.pack_into("<IIIIIIII", hdr, 24, c["n_layers"], c["hidden"], c["ffn"], c["n_heads"],
                         c["n_kv_heads"], c["head_dim"], c["vocab"], c["ctx_len"])
        struct.pack_into("<ffIIIII", hdr, 56, c["rope_theta"], c["norm_eps"], c["flags"],
                         c["act_bits"], c["act_kind"], c["tok_kind"], n)
        struct.pack_into("<iii", hdr, 84, c.get("bos", -1), c.get("eos", -1), c.get("unk", -1))
        struct.pack_into("<QQQQQ", hdr, 104, table_off, tok_off, len(self.tok), rope_off,
                         len(self.rope))
        out = bytearray(total)
        out[:HDR_SIZE] = hdr
        out[HDR_SIZE:HDR_SIZE + n * ENT] = b"".join(entries)
        for off, b in body:
            out[off:off + len(b)] = b
        return bytes(out)


def rope_table(ctx, head_dim, theta):
    """cos then sin, f32, each [ctx][head_dim/2], NEOX pairing (i, i+head_dim/2)."""
    i = np.arange(head_dim // 2, dtype=np.float64)
    inv = theta ** (-2.0 * i / head_dim)
    ang = np.arange(ctx, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang).astype(np.float32).tobytes() + np.sin(ang).astype(np.float32).tobytes()


def tok_blob(tokens, scores, types, merges):
    """Tokenizer blob: u32 n_tokens, n_merges, then offsets (from blob start) of: token
    offsets u32[n+1], strings, scores f32[n], types u8[n], merge offsets u32[m+1], merge
    strings ("left right"). Strings are raw bytes."""
    def pool(items):
        offs, buf = [0], bytearray()
        for s in items:
            buf += s
            offs.append(len(buf))
        return np.array(offs, np.uint32).tobytes(), bytes(buf)
    toffs, tstr = pool(tokens)
    moffs, mstr = pool(merges)
    sc = np.asarray(scores, np.float32).tobytes()
    ty = bytes(types)
    parts = [toffs, tstr, sc, ty, moffs, mstr]
    head_len = 4 * 8
    offs, pos = [], head_len
    for p in parts:
        pos = (pos + 3) & ~3
        offs.append(pos)
        pos += len(p)
    out = bytearray(pos)
    struct.pack_into("<II6I", out, 0, len(tokens), len(merges), *offs)
    for o, p in zip(offs, parts):
        out[o:o + len(p)] = p
    return bytes(out)


def read_model(buf):
    """Parse a model file (bytes) into (cfg dict, tensors dict {(layer, role): entry},
    helpers). Raises AssertionError on a malformed file (mirrors model_check)."""
    assert buf[:8] == MAGIC
    ver, hs, total = struct.unpack_from("<IIQ", buf, 8)
    assert ver == VERSION and hs == HDR_SIZE and total == len(buf) and total % 64 == 0
    names = ["n_layers", "hidden", "ffn", "n_heads", "n_kv_heads", "head_dim", "vocab", "ctx_len"]
    cfg = dict(zip(names, struct.unpack_from("<8I", buf, 24)))
    cfg["rope_theta"], cfg["norm_eps"] = struct.unpack_from("<ff", buf, 56)
    (cfg["flags"], cfg["act_bits"], cfg["act_kind"], cfg["tok_kind"], nt) = struct.unpack_from(
        "<IIIII", buf, 64)
    cfg["bos"], cfg["eos"], cfg["unk"] = struct.unpack_from("<iii", buf, 84)
    table, tok, toksz, rope, ropesz = struct.unpack_from("<QQQQQ", buf, 104)
    assert cfg["n_heads"] % cfg["n_kv_heads"] == 0 and cfg["head_dim"] % 2 == 0
    ts = {}
    for i in range(nt):
        (id_, ty, rows, cols, off, size, scale, stride, roff) = struct.unpack_from(
            "<IIIIQQfIQ", buf, table + i * ENT)
        assert off % 64 == 0 and off + size <= total
        ts[(id_ >> 8, id_ & 255)] = dict(type=ty, rows=rows, cols=cols, off=off, size=size,
                                         scale=scale, stride=stride, roff=roff)
    cfg["tok_off"], cfg["tok_size"], cfg["rope_off"], cfg["rope_size"] = tok, toksz, rope, ropesz
    return cfg, ts
