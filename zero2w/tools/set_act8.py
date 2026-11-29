#!/usr/bin/env python3
"""Switch a packed float-activation model (act_bits 0, e.g. TriLM) to int8 activations with the
float head: header act_bits (offset 68) = 8 and flags (offset 64) |= FLAG_HEADF (64, bit 6). The weights
are unchanged, so no repacking is needed. Host check that this keeps TriLM's quality:
tools/trilm_act8_probe.py (greedy 5/6 like act_bits 0 on both TriLM sizes) and perplexity 18.81 ->
18.76 (560M), 15.78 -> 15.79 (830M) on a 115-token text.
Usage: set_act8.py IN.bin OUT.bin"""
import struct, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf
src, dst = sys.argv[1], sys.argv[2]
buf = bytearray(open(src, "rb").read())
flags, act = struct.unpack_from("<II", buf, 64)
if act != 0:
    sys.exit(f"{src}: act_bits is {act}, expected 0 (float activations)")
struct.pack_into("<II", buf, 64, flags | mf.FLAG_HEADF, 8)
open(dst, "wb").write(buf)
print(f"{dst}: flags {flags:#x} -> {flags | mf.FLAG_HEADF:#x}, act_bits 0 -> 8, {len(buf)} bytes")
