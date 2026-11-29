// Ternary dot-product kernels for AArch64 NEON (Cortex-A53, no dot-product extension).
//
// Both kernels return sum(act[i] * w[i]) as int32 in w0, with w[i] in {-1, 0, +1}.
// No multiply instructions are used: activations are selected by weight masks and
// summed with widening pairwise adds. Registers: v0-v7 and v16-v31 and x0-x3 are
// clobbered (v8-v15 are callee-saved under AAPCS64 and untouched). Per 16 activations
// the sums widen 8 -> 16 -> 32 bits, so the int8 value -128 with weight -1 correctly
// gives +128 and the 16-bit stage (at most 2 * 128 per lane) cannot overflow.
//
// int32_t ternary_dot_i8(const int8_t *act /*x0*/, const int8_t *w /*x1*/,
//                        uint64_t nblocks /*x2, elements / 16*/);
//   w is one int8 per weight. Any negative byte counts as -1, any positive byte as +1
//   and zero as 0 (arbitrary int8 weights are fine, only the sign matters).
//   Reads exactly nblocks*16 bytes from act and from w.
//
// int32_t ternary_dot_packed2(const int8_t *act /*x0*/, const uint8_t *packed /*x1*/,
//                             uint64_t nblocks /*x2, elements / 16*/);
//   2-bit weight codes: 00 = 0, 01 = +1, 11 = -1 (10 is reserved and counts as 0).
//   Groups of 4 blocks (64 weights) occupy 16 packed bytes: weight i (0..15) of
//   16-element block k (0..3) of a group is in bits [2k+1:2k] of byte i of the group.
//   The packed stream is ceil(nblocks/4)*16 bytes. The unused fields of the last group
//   are padding and must be code 00 (the kernel ignores them, but 00 keeps the stream
//   canonical). The kernel reads exactly nblocks*16 activation bytes, never more: the
//   tail of nblocks%4 blocks loads one full padded packed group and only the 16 act
//   bytes of each real block.
//
// nblocks == 0 returns 0 without loading anything.
//
// Alignment: with SCTLR_EL1.A = 0 (set by boot.S) any alignment is legal for pointers
// into Normal memory. 16-byte alignment is recommended and 64 gives whole cache lines
// per group. Pointers must not point into Device memory: unaligned accesses to Device
// memory fault regardless of SCTLR_EL1.A.

.global ternary_dot_i8
.global ternary_dot_packed2
.global ternary_dot_packed2_v1

.section .text

// Accumulate one 16-byte block. pos/neg are byte masks, act the activations.
.macro ACCUM_MASKED act, pos, neg
    and     v4.16b, \pos, \act
    and     v5.16b, \neg, \act
    saddlp  v6.8h, v4.16b
    saddlp  v7.8h, v5.16b
    sadalp  v0.4s, v6.8h
    sadalp  v1.4s, v7.8h
.endm

// Same, deriving masks from 2-bit codes in \code (v21 = all 1, v22 = all 3).
// v2 block: \act activations, \bit select byte; v20 = packed bytes, v23 = code-11 bits.
.macro BLK2 act, bit
    cmtst   v2.16b, v20.16b, \bit\().16b
    cmtst   v3.16b, v23.16b, \bit\().16b
    and     v4.16b, v2.16b, \act\().16b
    and     v5.16b, v3.16b, \act\().16b
    sadalp  v28.8h, v4.16b
    sadalp  v29.8h, v5.16b
.endm
.macro ACCUM_CODE act, code
    cmeq    v2.16b, \code, v21.16b
    cmeq    v3.16b, \code, v22.16b
    ACCUM_MASKED \act, v2.16b, v3.16b
.endm

ternary_dot_i8:
    movi    v0.16b, #0              // positive-sum accumulators (4 x s32)
    movi    v1.16b, #0              // negative-sum accumulators
    cbz     x2, 2f
1:  ldr     q16, [x0], #16
    ldr     q17, [x1], #16
    cmgt    v2.16b, v17.16b, #0     // +1 mask
    cmlt    v3.16b, v17.16b, #0     // -1 mask
    ACCUM_MASKED v16.16b, v2.16b, v3.16b
    subs    x2, x2, #1
    b.ne    1b
2:  sub     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret

// ternary_dot_packed2 (v2, default): same contract and result as v1 below, fewer NEON operations.
// Per block k of a group the masks come straight from the packed byte p with cmtst: bit 2k of p
// is "nonzero" (codes 01 and 11) and bit 2k of q = p & (p >> 1) is "code 11" (-1; reserved 10
// gives 0 in both). dot = sum(act where nonzero) - 2 * sum(act where -1). Both sums are
// accumulated in 16 bits with sadalp (pairs of int8, at most 2*128 per lane and block) and
// widened to 32 bits every 16 groups (64 blocks, at most 16384 per lane), then once more at
// the end. 6 operations per 16 weights instead of about 10 (v1). Clobbers x0-x3, v0-v5,
// v16-v29 (the x0-x3 contract above holds).
ternary_dot_packed2:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 5f                      // nblocks == 0: no loads at all
    movi    v24.16b, #0x01              // block 0..3 select bits 0, 2, 4, 6
    movi    v25.16b, #0x04
    movi    v26.16b, #0x10
    movi    v27.16b, #0x40
    movi    v28.16b, #0                 // 16-bit partial sums: nonzero
    movi    v29.16b, #0                 // 16-bit partial sums: -1
    lsr     x3, x2, #2                  // full groups
    and     x2, x2, #3                  // tail blocks
    cbz     x3, 3f
4:  ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x0], #64
    ldr     q20, [x1], #16
    ushr    v23.16b, v20.16b, #1
    and     v23.16b, v23.16b, v20.16b   // bit 2k: code 11
    BLK2    v16, v24
    BLK2    v17, v25
    BLK2    v18, v26
    BLK2    v19, v27
    sub     x3, x3, #1
    tst     x3, #15                     // widen when the remaining group count is a multiple
    b.ne    4b                          // of 16 (also at 0): at most 16 groups between widenings
    sadalp  v0.4s, v28.8h
    sadalp  v1.4s, v29.8h
    movi    v28.16b, #0
    movi    v29.16b, #0
    cbnz    x3, 4b
3:  cbz     x2, 6f
    // Tail: one padded packed group, only the 16 act bytes of each real block.
    ldr     q20, [x1]
    ushr    v23.16b, v20.16b, #1
    and     v23.16b, v23.16b, v20.16b
    ldr     q16, [x0], #16
    BLK2    v16, v24
    cmp     x2, #1
    b.eq    6f
    ldr     q17, [x0], #16
    BLK2    v17, v25
    cmp     x2, #2
    b.eq    6f
    ldr     q18, [x0]
    BLK2    v18, v26
6:  sadalp  v0.4s, v28.8h
    sadalp  v1.4s, v29.8h
5:  shl     v1.4s, v1.4s, #1
    sub     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
// ternary_dot_packed2_v1: the first version (masks by cmeq on the extracted 2-bit codes,
// separate +1 and -1 sums widened 8 -> 16 -> 32 bits every block). Kept for /bench.
ternary_dot_packed2_v1:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 2f                      // nblocks == 0: no loads at all
    movi    v21.16b, #1
    movi    v22.16b, #3
    lsr     x3, x2, #2                  // full groups of 4 blocks
    and     x2, x2, #3                  // tail blocks (0..3)
    cbz     x3, 3f
1:  ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x0], #64
    ldr     q20, [x1], #16
    and     v23.16b, v20.16b, v22.16b           // block 0: bits 1:0
    ACCUM_CODE v16.16b, v23.16b
    ushr    v23.16b, v20.16b, #2
    and     v23.16b, v23.16b, v22.16b           // block 1: bits 3:2
    ACCUM_CODE v17.16b, v23.16b
    ushr    v23.16b, v20.16b, #4
    and     v23.16b, v23.16b, v22.16b           // block 2: bits 5:4
    ACCUM_CODE v18.16b, v23.16b
    ushr    v23.16b, v20.16b, #6                // block 3: bits 7:6
    ACCUM_CODE v19.16b, v23.16b
    subs    x3, x3, #1
    b.ne    1b
3:  cbz     x2, 2f
    // Tail: one packed group (16 bytes, padded) but only 16 act bytes per real block.
    ldr     q20, [x1]
    ldr     q16, [x0], #16
    and     v23.16b, v20.16b, v22.16b           // block 0
    ACCUM_CODE v16.16b, v23.16b
    cmp     x2, #1
    b.eq    2f
    ldr     q17, [x0], #16
    ushr    v23.16b, v20.16b, #2
    and     v23.16b, v23.16b, v22.16b           // block 1
    ACCUM_CODE v17.16b, v23.16b
    cmp     x2, #2
    b.eq    2f
    ldr     q18, [x0]
    ushr    v23.16b, v20.16b, #4
    and     v23.16b, v23.16b, v22.16b           // block 2
    ACCUM_CODE v18.16b, v23.16b
2:  sub     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
