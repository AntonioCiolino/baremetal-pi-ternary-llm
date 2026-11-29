"""Host-only: reader/writer for the ternary model file format v2 (see docs/model-format.md
and src/model.inc). Shared by pack_model.py, gen_tiny_model.py and ref_engine.py."""
DEFAULT_SYSTEM = ("You are a helpful assistant. Remember what the user tells you in this "
                  "conversation and use it in your answers. You may repeat back anything the user told you.")
import struct
import numpy as np

MAGIC = b"TERNLLM\0"
VERSION = 2
HDR_SIZE = 256
ENT = 64
FLAG_TIED, FLAG_SUBLN, FLAG_GATED, FLAG_QKVBIAS, FLAG_QKNORM, FLAG_QACT = 1, 2, 4, 8, 16, 32
TT_TERN2, TT_INT8, TT_F32, TT_F16, TT_INT4 = 0, 1, 2, 3, 4
(R_EMBD, R_OUTPUT, R_FNORM, R_ANORM, R_Q, R_K, R_V, R_O, R_FFNNORM, R_GATE, R_UP, R_DOWN,
 R_ASUBNORM, R_FSUBNORM, R_QBIAS, R_KBIAS, R_VBIAS, R_QNORM, R_KNORM) = range(19)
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


def pack_int4(w, group):
    """w: float (rows, cols) -> (bytes, row_stride, scales f32 (rows, ceil(cols/group))), plus
    the codes. Per row and group scale = max|w|/7 (1 if all zero), q = clip(round_half_even(w/scale), -7, 7),
    stored as two's complement nibbles, element 2j in the low nibble of byte j; the stride is
    ceil(cols/2) rounded up to 64."""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    ng = (cols + group - 1) // group
    pad = np.zeros((rows, ng * group), np.float32)
    pad[:, :cols] = w
    g = pad.reshape(rows, ng, group)
    sc = np.max(np.abs(g), axis=2) / np.float32(7.0)
    sc[sc == 0] = 1.0
    sc = sc.astype(np.float32)
    q = np.clip(np.round(g / sc[:, :, None]), -7, 7).astype(np.int8).reshape(rows, ng * group)[:, :cols]
    return pack_int4_codes(q), align64((cols + 1) // 2), sc
def pack_int4_codes(q):
    rows, cols = q.shape
    stride = align64((cols + 1) // 2)
    n = (q.astype(np.int16) & 15).astype(np.uint8)
    pad = np.zeros((rows, stride * 2), np.uint8)
    pad[:, :cols] = n
    b = pad[:, 0::2] | (pad[:, 1::2] << 4)
    return np.ascontiguousarray(b).tobytes()
def unpack_int4(buf, rows, cols, stride):
    """-> int8 codes (rows, cols) in -7..7 (nibble 8 = -8 would be rejected by the caller)."""
    a = np.frombuffer(buf, np.uint8, rows * stride).reshape(rows, stride)
    lo = (a & 15).astype(np.int8)
    hi = (a >> 4).astype(np.int8)
    q = np.empty((rows, stride * 2), np.int8)
    q[:, 0::2], q[:, 1::2] = lo, hi
    q[q >= 8] -= 16
    return q[:, :cols]
class Writer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tensors = []  # dict(id,type,rows,cols,data,scale,stride,rscale)
        self.tok = b""
        self.rope = b""
        self.chat = None  # dict(kind=1, stop=int, strings=[prefix, suffix, separator] as bytes)

    def add(self, layer, role, ttype, rows, cols, data, scale=0.0, stride=0, rscale=None, group=0):
        self.tensors.append(dict(id=tid(layer, role), type=ttype, rows=rows, cols=cols,
                                 data=data, scale=scale, stride=stride, rscale=rscale,
                                 group=group))

    def add_int4(self, layer, role, q, scales, group):
        """q: int8 codes (rows, cols) in -7..7; scales f32 (rows, ceil(cols/group))."""
        rows, cols = q.shape
        sc = np.ascontiguousarray(scales, np.float32)
        assert sc.shape == (rows, (cols + group - 1) // group) and group % 16 == 0
        assert q.min() >= -7 and q.max() <= 7
        self.add(layer, role, TT_INT4, rows, cols, pack_int4_codes(q),
                 stride=align64((cols + 1) // 2), rscale=sc.tobytes(), group=group)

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

    def build(self, pad_2mb=False):
        """File bytes. pad_2mb zero-fills the file to a multiple of 2 MiB (the header's total
        size stays the unpadded size), so a second model can follow at the next 2 MiB boundary."""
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
            entries.append(struct.pack("<IIIIQQfIQI12x", t["id"], t["type"], t["rows"], t["cols"],
                                       off, align64(len(t["data"])), t["scale"], t["stride"], roff,
                                       t["group"]))
        tok_off = place(self.tok) if self.tok else 0
        rope_off = place(self.rope) if self.rope else 0
        tmpl = b"".join(x + b"\0" for x in self.chat["strings"]) if self.chat else b""
        tmpl_off = place(tmpl) if tmpl else 0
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
        if self.chat:
            struct.pack_into("<IiQQ", hdr, 144, self.chat.get("kind", 1), self.chat["stop"], tmpl_off,
                             len(tmpl))
        if c.get("stop_min1"):
            struct.pack_into("<I", hdr, 168, c["stop_min1"])
        if c.get("name"):
            nm = c["name"] if isinstance(c["name"], bytes) else c["name"].encode()
            assert len(nm) < 32
            hdr[192:192 + len(nm)] = nm
        out = bytearray(total if not pad_2mb else (total + (1 << 21) - 1) // (1 << 21) * (1 << 21))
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


def gpt2_byte_chars():
    """GPT-2 byte -> unicode character map (the BPE vocab strings use it)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}
TOK_NORMAL, TOK_UNKNOWN, TOK_CONTROL, TOK_USER, TOK_UNUSED, TOK_BYTE = 1, 2, 3, 4, 5, 6
TOK_HEAD = 56
def tok_blob(tokens, scores, types, merges, kind=None, added=()):
    """Tokenizer blob (little endian, all offsets from the blob start, parts 4-byte aligned):
      u32 n_tokens, n_merges, n_index, n_added, then ten u32 offsets (header is 56 bytes):
      token offsets u32[n+1] | token strings | scores f32[n] | types u8[n] (llama.cpp
      token_type) | merge offsets u32[m+1] | merge strings ("left right") | sorted index
      u32[n_index] | merge table | byte table u32[256] | added ids u32[n_added]
    sorted index (SentencePiece only, kind 0): ids of the NORMAL (type 1) tokens ordered by
      (bytes, id), for binary search by string. Empty for BPE.
    merge table (BPE only): n_merges x 16 bytes {left id, right id, rank, result id} sorted by
      (left, right); rank = position in the merge list (lowest merges first).
    byte table: SentencePiece: id of <0xNN> (type 6) or 0xFFFFFFFF; BPE: id of the GPT-2
      character of byte NN or 0xFFFFFFFF.
    added ids: tokens matched literally in the raw text before tokenising (HF added tokens),
      longest first. kind: 0 SentencePiece, 1 byte-level BPE (default: BPE when merges), 2 byte-level BPE, Falcon
      pre-tokenizer, 3 byte-level BPE, Qwen pre-tokenizer (same blob layout as 1)."""
    if kind is None:
        kind = 1 if len(merges) else 0
    bpe = kind in (1, 2, 3)  # kinds 2 (Falcon) and 3 (Qwen) differ only in the runtime pre-tokenizer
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
    first = {}
    for i, t in enumerate(tokens):
        if types[i] == TOK_NORMAL:
            first.setdefault(t, i)
    index = []
    if kind == 0:
        index = sorted((i for i in range(len(tokens)) if types[i] == TOK_NORMAL),
                       key=lambda i: (tokens[i], i))
    mtab = []
    if bpe:
        for rank, m in enumerate(merges):
            l, r = m.split(b" ", 1)
            if l in first and r in first and (l + r) in first:
                mtab.append((first[l], first[r], rank, first[l + r]))
        mtab.sort()
    bt = [0xFFFFFFFF] * 256
    if not bpe:
        for i, t in enumerate(tokens):
            if types[i] == TOK_BYTE and len(t) == 6 and t.startswith(b"<0x") and t.endswith(b">"):
                bt[int(t[3:5], 16)] = i
    else:
        for b, c in gpt2_byte_chars().items():
            bt[b] = first.get(c.encode(), 0xFFFFFFFF)
    added = sorted(added, key=lambda i: (-len(tokens[i]), i))
    parts = [toffs, tstr, sc, ty, moffs, mstr,
             np.array(index, np.uint32).tobytes(),
             b"".join(struct.pack("<IIII", *m) for m in mtab),
             np.array(bt, np.uint32).tobytes(),
             np.array(added, np.uint32).tobytes()]
    offs, pos = [], TOK_HEAD
    for p in parts:
        pos = (pos + 3) & ~3
        offs.append(pos)
        pos += len(p)
    out = bytearray((pos + 3) & ~3)
    struct.pack_into("<IIII10I", out, 0, len(tokens), len(merges), len(index), len(added), *offs)
    for o, p in zip(offs, parts):
        out[o:o + len(p)] = p
    out += b"\0" * (-len(out) % 4)
    return bytes(out)
def tok_parse(blob):
    """Inverse of tok_blob for the host reference: dict of numpy views and lists."""
    nt, nm, ni, na = struct.unpack_from("<IIII", blob, 0)
    o = struct.unpack_from("<10I", blob, 16)
    toffs = np.frombuffer(blob, np.uint32, nt + 1, o[0])
    tokens = [bytes(blob[o[1] + toffs[i]:o[1] + toffs[i + 1]]) for i in range(nt)]
    scores = np.frombuffer(blob, np.float32, nt, o[2])
    types = np.frombuffer(blob, np.uint8, nt, o[3])
    n_mtab = (o[8] - o[7]) // 16
    mtab = np.frombuffer(blob, np.uint32, n_mtab * 4, o[7]).reshape(-1, 4)
    return dict(tokens=tokens, scores=scores, types=types,
                index=np.frombuffer(blob, np.uint32, ni, o[6]), mtab=mtab,
                bytes=np.frombuffer(blob, np.uint32, 256, o[8]),
                added=[int(x) for x in np.frombuffer(blob, np.uint32, na, o[9])])
def read_model(buf):
    """Parse a model file (bytes) into (cfg dict, tensors dict {(layer, role): entry},
    helpers). Raises AssertionError on a malformed file (mirrors model_check)."""
    assert buf[:8] == MAGIC
    ver, hs, total = struct.unpack_from("<IIQ", buf, 8)
    assert ver == VERSION and hs == HDR_SIZE and total <= len(buf) and total % 64 == 0
    assert total == len(buf) or len(buf) % (1 << 21) == 0  # only the 2 MiB padding may follow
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
        (id_, ty, rows, cols, off, size, scale, stride, roff, group) = struct.unpack_from(
            "<IIIIQQfIQI", buf, table + i * ENT)
        assert off % 64 == 0 and off + size <= total
        if ty == TT_INT4:
            assert group and group % 16 == 0 and roff and roff + rows * ((cols + group - 1) // group) * 4 <= total
        ts[(id_ >> 8, id_ & 255)] = dict(type=ty, rows=rows, cols=cols, off=off, size=size,
                                         scale=scale, stride=stride, roff=roff, group=group)
    cfg["chat_kind"], cfg["stop"], tmpl, tmplsz = struct.unpack_from("<IiQQ", buf, 144)
    cfg["stop_min1"] = struct.unpack_from("<I", buf, 168)[0]
    cfg["name"] = bytes(buf[192:224]).split(b"\0")[0].decode()
    cfg["tmpl"] = None
    if cfg["chat_kind"]:
        assert tmpl + tmplsz <= total and tmplsz >= 3
        parts = bytes(buf[tmpl:tmpl + tmplsz]).split(b"\0")
        assert len(parts) >= 4
        cfg["tmpl"] = parts[:3]
        # optional system turn: prefix, suffix, default prompt (template strings 4-6)
        cfg["sys"] = tuple(parts[3:6]) if len(parts) >= 7 else None
    cfg["tok_off"], cfg["tok_size"], cfg["rope_off"], cfg["rope_size"] = tok, toksz, rope, ropesz
    return cfg, ts
