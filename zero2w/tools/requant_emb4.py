#!/usr/bin/env python3
"""Rewrite a packed model with its INT8 embedding (and head, when untied) as INT4 (group G, the
Falcon layout: per row and group scale = max|w|/7). The int8 values are dequantised with their row
scales and requantised, so no original checkpoint is needed (the 4-bit step dominates the error).
Every other tensor, the tokenizer blob, the RoPE table and the chat block are copied unchanged.
For a tied model (BitNet) the embedding is also the head, so the head reads half the bytes.
Usage: requant_emb4.py IN.bin OUT.bin [--group 64]"""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf


def main(a):
    src, dst = a[0], a[1]
    group = int(a[a.index("--group") + 1]) if "--group" in a else 64
    buf = open(src, "rb").read()
    cfg, ts = mf.read_model(buf)
    nt = struct.unpack_from("<I", buf, 80)[0]
    table = struct.unpack_from("<Q", buf, 104)[0]
    order = [struct.unpack_from("<I", buf, table + i * mf.ENT)[0] for i in range(nt)]
    w = mf.Writer(cfg)
    changed = []
    for id_ in order:
        key = (id_ >> 8, id_ & 255)
        t = ts[key]
        data = buf[t["off"]:t["off"] + t["size"]]
        rows, cols = t["rows"], t["cols"]
        if key[0] == mf.GLOBAL and key[1] in (mf.R_EMBD, mf.R_OUTPUT) and t["type"] == mf.TT_INT8:
            q = np.frombuffer(data, np.int8).reshape(rows, t["stride"])[:, :cols].astype(np.float32)
            s = np.frombuffer(buf, np.float32, rows, t["roff"])
            m = q * s[:, None]
            packed, stride, sc = mf.pack_int4(m, group)
            w.add(key[0], key[1], mf.TT_INT4, rows, cols, packed, stride=stride,
                  rscale=sc.tobytes(), group=group)
            changed.append(f"role {key[1]} {rows}x{cols} int8 -> int4 g{group}: "
                           f"{rows * t['stride']} -> {rows * stride} bytes")
            continue
        if t["type"] == mf.TT_INT4:
            rs = buf[t["roff"]:t["roff"] + rows * ((cols + t["group"] - 1) // t["group"]) * 4]
        elif t["type"] == mf.TT_INT8:
            rs = buf[t["roff"]:t["roff"] + rows * 4]
        else:
            rs = None
        w.add(key[0], key[1], t["type"], rows, cols, data, scale=t["scale"], stride=t["stride"],
              rscale=rs, group=t["group"])
    w.tok = buf[cfg["tok_off"]:cfg["tok_off"] + cfg["tok_size"]] if cfg["tok_off"] else b""
    w.rope = buf[cfg["rope_off"]:cfg["rope_off"] + cfg["rope_size"]] if cfg["rope_off"] else b""
    if cfg["chat_kind"]:
        tmpl, tmplsz = struct.unpack_from("<QQ", buf, 152)
        parts = bytes(buf[tmpl:tmpl + tmplsz]).split(b"\0")[:-1]
        w.chat = dict(kind=cfg["chat_kind"], stop=cfg["stop"], strings=parts)
    out = w.build()
    open(dst, "wb").write(out)
    for c in changed:
        print(c)
    print(f"{dst}: {len(buf)} -> {len(out)} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
