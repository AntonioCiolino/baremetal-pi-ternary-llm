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
.global ternary_dot_packed2_v2
.global ternary_dot_packed2_v3
.global ternary_dot_packed2_x4
.global ternary_dot_packed2_pf256
.global ternary_dot_packed2_pf512
.global ternary_dot_packed2_pf1024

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
// v3: one block into its own accumulators (\nz, \mi), masks in v2/v3 (tail only).
.macro BLK3 act, bit, nz, mi
    cmtst   v2.16b, v20.16b, \bit\().16b
    cmtst   v3.16b, v23.16b, \bit\().16b
    and     v2.16b, v2.16b, \act\().16b
    and     v3.16b, v3.16b, \act\().16b
    sadalp  \nz\().8h, v2.16b
    sadalp  \mi\().8h, v3.16b
.endm
// v3: add the 16-bit accumulators into v0 (nonzero) / v1 (-1) and clear them.
.macro bl_widen_v3
    sadalp  v0.4s, v28.8h
    sadalp  v1.4s, v8.8h
    sadalp  v0.4s, v29.8h
    sadalp  v1.4s, v9.8h
    sadalp  v0.4s, v30.8h
    sadalp  v1.4s, v10.8h
    sadalp  v0.4s, v31.8h
    sadalp  v1.4s, v11.8h
    movi    v28.16b, #0
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    movi    v8.16b, #0
    movi    v9.16b, #0
    movi    v10.16b, #0
    movi    v11.16b, #0
.endm
// v4: add the eight 16-bit accumulators into v0/v1 and clear them.
.macro bl_widen_v4
    sadalp  v0.4s, v26.8h
    sadalp  v1.4s, v27.8h
    sadalp  v0.4s, v28.8h
    sadalp  v1.4s, v29.8h
    sadalp  v0.4s, v30.8h
    sadalp  v1.4s, v31.8h
    sadalp  v0.4s, v6.8h
    sadalp  v1.4s, v7.8h
    movi    v26.16b, #0
    movi    v27.16b, #0
    movi    v28.16b, #0
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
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

// ternary_dot_packed2 (v4, default): decode, then multiply-accumulate. Each packed byte p holds
// the codes of blocks 0..3 in bit pairs 1:0, 3:2, 5:4, 7:6, so its low nibble carries blocks 0
// and 1 and its high nibble blocks 2 and 3. Two 16-entry tbl tables map a nibble to the int8
// weight of its low pair (T0[n] = w(n & 3)) or high pair (T1[n] = w(n >> 2)), w(00) = 0,
// w(01) = +1, w(11) = -1, w(10) = 0 (reserved). The four weight vectors of a group then go
// through smlal/smlal2 (int8 x int8 -> int16) into eight 16-bit accumulators. Each lane gets one
// product (|p| <= 128) per group, so the accumulators are widened into v0/v1 every 128 groups
// (at most 16384). 14 NEON operations per 64 weights instead of 26 (v3); the integer result is
// identical. Clobbers x0-x3, v0-v7, v16-v31 (no callee-saved registers, no stack).
.macro TDOT4 name, pf
\name:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 5f                      // nblocks == 0: no loads at all
    adrp    x3, t4_tabs
    add     x3, x3, :lo12:t4_tabs
    ldp     q24, q25, [x3]              // T0, T1
    movi    v23.16b, #0x0f
    movi    v26.16b, #0
    movi    v27.16b, #0
    movi    v28.16b, #0
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    lsr     x3, x2, #2
    and     x2, x2, #3
    cbz     x3, 3f
4:
.if \pf
    prfm    pldl1keep, [x1, #\pf]
.endif
    ldr     q20, [x1], #16
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x0], #64
    and     v21.16b, v20.16b, v23.16b   // blocks 0, 1
    ushr    v22.16b, v20.16b, #4        // blocks 2, 3
    tbl     v2.16b, {v24.16b}, v21.16b
    tbl     v3.16b, {v25.16b}, v21.16b
    smlal   v26.8h, v16.8b, v2.8b
    tbl     v4.16b, {v24.16b}, v22.16b
    smlal2  v27.8h, v16.16b, v2.16b
    tbl     v5.16b, {v25.16b}, v22.16b
    smlal   v28.8h, v17.8b, v3.8b
    smlal2  v29.8h, v17.16b, v3.16b
    smlal   v30.8h, v18.8b, v4.8b
    smlal2  v31.8h, v18.16b, v4.16b
    smlal   v6.8h, v19.8b, v5.8b
    smlal2  v7.8h, v19.16b, v5.16b
    sub     x3, x3, #1
    tst     x3, #127                    // widen when the remaining count is a multiple of 128
    b.ne    4b
    bl_widen_v4
    cbnz    x3, 4b
3:  cbz     x2, 6f
    // Tail: one padded packed group, only the 16 act bytes of each real block.
    ldr     q20, [x1]
    and     v21.16b, v20.16b, v23.16b
    ushr    v22.16b, v20.16b, #4
    tbl     v2.16b, {v24.16b}, v21.16b
    tbl     v3.16b, {v25.16b}, v21.16b
    tbl     v4.16b, {v24.16b}, v22.16b
    ldr     q16, [x0], #16
    smlal   v26.8h, v16.8b, v2.8b
    smlal2  v27.8h, v16.16b, v2.16b
    cmp     x2, #1
    b.eq    6f
    ldr     q17, [x0], #16
    smlal   v28.8h, v17.8b, v3.8b
    smlal2  v29.8h, v17.16b, v3.16b
    cmp     x2, #2
    b.eq    6f
    ldr     q18, [x0]
    smlal   v30.8h, v18.8b, v4.8b
    smlal2  v31.8h, v18.16b, v4.16b
6:  bl_widen_v4
5:  add     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
.endm
#ifndef PF_DIST
#define PF_DIST 0
#endif
// Default kernel: prefetch distance PF_DIST bytes ahead in the packed stream (0: none; prfm never
// faults, so reading past the row is harmless). The _pfN copies exist for /bench (ternary DRAM pf).
TDOT4 ternary_dot_packed2, PF_DIST
TDOT4 ternary_dot_packed2_pf256, 256
TDOT4 ternary_dot_packed2_pf512, 512
TDOT4 ternary_dot_packed2_pf1024, 1024
// ternary_dot_packed2_x4(x0 = act of token 0, x1 = packed, x2 = nblocks, x3 = byte stride between
// the activation vectors of the 4 tokens) -> v0.4s = the four int32 dots (lane b = token b), each
// equal to ternary_dot_packed2(act0 + b * stride, packed, nblocks): the weights of a group are
// decoded once (as v4: two nibble tbl lookups) and multiplied with all four tokens' activations
// (smlal/smlal2 into two int16 accumulators per token; each lane gets 4 products of at most 128
// per group, widened every 32 groups). Reads exactly nblocks*16 activation bytes per token.
// Clobbers x0-x10, v0-v7, v16-v31; saves d8, d9.
ternary_dot_packed2_x4:
    stp     d8, d9, [sp, #-16]!
    movi    v30.4s, #0              // int32 totals, tokens 0-3
    movi    v31.4s, #0
    movi    v8.4s, #0
    movi    v9.4s, #0
    cbz     x2, 8f
    adrp    x4, t4_tabs
    add     x4, x4, :lo12:t4_tabs
    ldp     q24, q25, [x4]
    movi    v26.16b, #0x0f
    add     x6, x0, x3              // token pointers
    add     x7, x6, x3
    add     x8, x7, x3
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v18.8h, #0
    movi    v19.8h, #0
    movi    v20.8h, #0
    movi    v21.8h, #0
    movi    v22.8h, #0
    movi    v23.8h, #0
    lsr     x4, x2, #2              // groups
    and     x5, x2, #3              // tail blocks
    cbz     x4, 3f
1:  ldr     q29, [x1], #16
    and     v0.16b, v29.16b, v26.16b
    ushr    v1.16b, v29.16b, #4
    tbl     v2.16b, {v24.16b}, v0.16b
    tbl     v3.16b, {v25.16b}, v0.16b
    tbl     v4.16b, {v24.16b}, v1.16b
    tbl     v5.16b, {v25.16b}, v1.16b
    ld1     {v6.16b, v7.16b}, [x0], #32
    ld1     {v27.16b, v28.16b}, [x0], #32
    smlal   v16.8h, v6.8b, v2.8b
    smlal2  v17.8h, v6.16b, v2.16b
    smlal   v16.8h, v7.8b, v3.8b
    smlal2  v17.8h, v7.16b, v3.16b
    smlal   v16.8h, v27.8b, v4.8b
    smlal2  v17.8h, v27.16b, v4.16b
    smlal   v16.8h, v28.8b, v5.8b
    smlal2  v17.8h, v28.16b, v5.16b
    ld1     {v6.16b, v7.16b}, [x6], #32
    ld1     {v27.16b, v28.16b}, [x6], #32
    smlal   v18.8h, v6.8b, v2.8b
    smlal2  v19.8h, v6.16b, v2.16b
    smlal   v18.8h, v7.8b, v3.8b
    smlal2  v19.8h, v7.16b, v3.16b
    smlal   v18.8h, v27.8b, v4.8b
    smlal2  v19.8h, v27.16b, v4.16b
    smlal   v18.8h, v28.8b, v5.8b
    smlal2  v19.8h, v28.16b, v5.16b
    ld1     {v6.16b, v7.16b}, [x7], #32
    ld1     {v27.16b, v28.16b}, [x7], #32
    smlal   v20.8h, v6.8b, v2.8b
    smlal2  v21.8h, v6.16b, v2.16b
    smlal   v20.8h, v7.8b, v3.8b
    smlal2  v21.8h, v7.16b, v3.16b
    smlal   v20.8h, v27.8b, v4.8b
    smlal2  v21.8h, v27.16b, v4.16b
    smlal   v20.8h, v28.8b, v5.8b
    smlal2  v21.8h, v28.16b, v5.16b
    ld1     {v6.16b, v7.16b}, [x8], #32
    ld1     {v27.16b, v28.16b}, [x8], #32
    smlal   v22.8h, v6.8b, v2.8b
    smlal2  v23.8h, v6.16b, v2.16b
    smlal   v22.8h, v7.8b, v3.8b
    smlal2  v23.8h, v7.16b, v3.16b
    smlal   v22.8h, v27.8b, v4.8b
    smlal2  v23.8h, v27.16b, v4.16b
    smlal   v22.8h, v28.8b, v5.8b
    smlal2  v23.8h, v28.16b, v5.16b
    sub     x4, x4, #1
    tst     x4, #31
    b.ne    2f
    sadalp  v30.4s, v16.8h
    sadalp  v30.4s, v17.8h
    sadalp  v31.4s, v18.8h
    sadalp  v31.4s, v19.8h
    sadalp  v8.4s, v20.8h
    sadalp  v8.4s, v21.8h
    sadalp  v9.4s, v22.8h
    sadalp  v9.4s, v23.8h
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v18.8h, #0
    movi    v19.8h, #0
    movi    v20.8h, #0
    movi    v21.8h, #0
    movi    v22.8h, #0
    movi    v23.8h, #0
2:  cbnz    x4, 1b
3:  cbz     x5, 7f
    ldr     q29, [x1]               // tail: one padded group, only the real blocks' activations
    and     v0.16b, v29.16b, v26.16b
    ushr    v1.16b, v29.16b, #4
    tbl     v2.16b, {v24.16b}, v0.16b
    tbl     v3.16b, {v25.16b}, v0.16b
    tbl     v4.16b, {v24.16b}, v1.16b
    ldr     q6, [x0], #16
    smlal   v16.8h, v6.8b, v2.8b
    smlal2  v17.8h, v6.16b, v2.16b
    cmp     x5, #1
    b.eq    91f
    ldr     q6, [x0], #16
    smlal   v16.8h, v6.8b, v3.8b
    smlal2  v17.8h, v6.16b, v3.16b
    cmp     x5, #2
    b.eq    91f
    ldr     q6, [x0]
    smlal   v16.8h, v6.8b, v4.8b
    smlal2  v17.8h, v6.16b, v4.16b
91:
    ldr     q6, [x6], #16
    smlal   v18.8h, v6.8b, v2.8b
    smlal2  v19.8h, v6.16b, v2.16b
    cmp     x5, #1
    b.eq    92f
    ldr     q6, [x6], #16
    smlal   v18.8h, v6.8b, v3.8b
    smlal2  v19.8h, v6.16b, v3.16b
    cmp     x5, #2
    b.eq    92f
    ldr     q6, [x6]
    smlal   v18.8h, v6.8b, v4.8b
    smlal2  v19.8h, v6.16b, v4.16b
92:
    ldr     q6, [x7], #16
    smlal   v20.8h, v6.8b, v2.8b
    smlal2  v21.8h, v6.16b, v2.16b
    cmp     x5, #1
    b.eq    93f
    ldr     q6, [x7], #16
    smlal   v20.8h, v6.8b, v3.8b
    smlal2  v21.8h, v6.16b, v3.16b
    cmp     x5, #2
    b.eq    93f
    ldr     q6, [x7]
    smlal   v20.8h, v6.8b, v4.8b
    smlal2  v21.8h, v6.16b, v4.16b
93:
    ldr     q6, [x8], #16
    smlal   v22.8h, v6.8b, v2.8b
    smlal2  v23.8h, v6.16b, v2.16b
    cmp     x5, #1
    b.eq    94f
    ldr     q6, [x8], #16
    smlal   v22.8h, v6.8b, v3.8b
    smlal2  v23.8h, v6.16b, v3.16b
    cmp     x5, #2
    b.eq    94f
    ldr     q6, [x8]
    smlal   v22.8h, v6.8b, v4.8b
    smlal2  v23.8h, v6.16b, v4.16b
94:
7:  sadalp  v30.4s, v16.8h
    sadalp  v30.4s, v17.8h
    sadalp  v31.4s, v18.8h
    sadalp  v31.4s, v19.8h
    sadalp  v8.4s, v20.8h
    sadalp  v8.4s, v21.8h
    sadalp  v9.4s, v22.8h
    sadalp  v9.4s, v23.8h
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v18.8h, #0
    movi    v19.8h, #0
    movi    v20.8h, #0
    movi    v21.8h, #0
    movi    v22.8h, #0
    movi    v23.8h, #0
8:  addv    s0, v30.4s
    addv    s1, v31.4s
    addv    s2, v8.4s
    addv    s3, v9.4s
    mov     v0.s[1], v1.s[0]
    mov     v0.s[2], v2.s[0]
    mov     v0.s[3], v3.s[0]
    ldp     d8, d9, [sp], #16
    ret
// ternary_dot_packed2_v3 (default before v4, kept for /bench): v2's arithmetic (cmtst masks from the packed byte, 16-bit
// sadalp sums of "nonzero" and "-1" activations, dot = nonzero - 2 * minus) with one 16-bit
// accumulator per block and sum (8 instead of 2) and the four blocks of a group interleaved, so an
// in-order Cortex-A53 never waits for the previous sadalp. Each accumulator gets one block per group
// (at most 2*128 per lane), so it is widened every 64 groups (at most 16384). Results are identical to
// v1/v2. Uses v8-v11 as accumulators: their low halves (d8-d11, callee-saved) are saved on the stack.
// Clobbers x0-x3, v0-v7, v16-v31.
ternary_dot_packed2_v3:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 5f                      // nblocks == 0: no loads at all
    stp     d8, d9, [sp, #-32]!
    stp     d10, d11, [sp, #16]
    movi    v24.16b, #0x01
    movi    v25.16b, #0x04
    movi    v26.16b, #0x10
    movi    v27.16b, #0x40
    movi    v28.16b, #0                 // nonzero sums, blocks 0-3
    movi    v29.16b, #0
    movi    v30.16b, #0
    movi    v31.16b, #0
    movi    v8.16b, #0                  // -1 sums, blocks 0-3
    movi    v9.16b, #0
    movi    v10.16b, #0
    movi    v11.16b, #0
    lsr     x3, x2, #2
    and     x2, x2, #3
    cbz     x3, 3f
4:  ldr     q20, [x1], #16
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x0], #64
    ushr    v23.16b, v20.16b, #1
    cmtst   v2.16b, v20.16b, v24.16b
    cmtst   v3.16b, v20.16b, v25.16b
    and     v23.16b, v23.16b, v20.16b   // bit 2k: code 11
    cmtst   v4.16b, v20.16b, v26.16b
    cmtst   v5.16b, v20.16b, v27.16b
    and     v2.16b, v2.16b, v16.16b
    cmtst   v6.16b, v23.16b, v24.16b
    and     v3.16b, v3.16b, v17.16b
    cmtst   v7.16b, v23.16b, v25.16b
    and     v4.16b, v4.16b, v18.16b
    cmtst   v21.16b, v23.16b, v26.16b
    and     v5.16b, v5.16b, v19.16b
    cmtst   v22.16b, v23.16b, v27.16b
    sadalp  v28.8h, v2.16b
    and     v6.16b, v6.16b, v16.16b
    sadalp  v29.8h, v3.16b
    and     v7.16b, v7.16b, v17.16b
    sadalp  v30.8h, v4.16b
    and     v21.16b, v21.16b, v18.16b
    sadalp  v31.8h, v5.16b
    and     v22.16b, v22.16b, v19.16b
    sadalp  v8.8h, v6.16b
    sadalp  v9.8h, v7.16b
    sadalp  v10.8h, v21.16b
    sadalp  v11.8h, v22.16b
    sub     x3, x3, #1
    tst     x3, #63                     // widen when the remaining count is a multiple of 64
    b.ne    4b
    bl_widen_v3
    cbnz    x3, 4b
3:  cbz     x2, 6f
    // Tail: one padded packed group, only the 16 act bytes of each real block (into block 0..2
    // accumulators of the same sums).
    ldr     q20, [x1]
    ushr    v23.16b, v20.16b, #1
    and     v23.16b, v23.16b, v20.16b
    ldr     q16, [x0], #16
    BLK3    v16, v24, v28, v8
    cmp     x2, #1
    b.eq    6f
    ldr     q17, [x0], #16
    BLK3    v17, v25, v29, v9
    cmp     x2, #2
    b.eq    6f
    ldr     q18, [x0]
    BLK3    v18, v26, v30, v10
6:  bl_widen_v3
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp], #32
5:  shl     v1.4s, v1.4s, #1
    sub     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
// ternary_dot_packed2_v2: same contract and result as v1 below, fewer NEON operations.
// Per block k of a group the masks come straight from the packed byte p with cmtst: bit 2k of p
// is "nonzero" (codes 01 and 11) and bit 2k of q = p & (p >> 1) is "code 11" (-1; reserved 10
// gives 0 in both). dot = sum(act where nonzero) - 2 * sum(act where -1). Both sums are
// accumulated in 16 bits with sadalp (pairs of int8, at most 2*128 per lane and block) and
// widened to 32 bits every 16 groups (64 blocks, at most 16384 per lane), then once more at
// the end. 6 operations per 16 weights instead of about 10 (v1). Clobbers x0-x3, v0-v5,
// v16-v29 (the x0-x3 contract above holds).
ternary_dot_packed2_v2:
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

.section .rodata
.balign 16
t4_tabs:                                // T0[n] = w(n & 3), T1[n] = w(n >> 2)
    .byte   0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1
    .byte   0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1
