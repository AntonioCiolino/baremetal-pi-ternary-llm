// Ternary dot-product kernels for AArch64 NEON (Cortex-A53, no dot-product extension).
//
// Both kernels return sum(act[i] * w[i]) as int32 in w0, with w[i] in {-1, 0, +1}.
// No multiply instructions are used: activations are selected by weight masks and
// summed with widening pairwise adds. Only v0-v7 and v16-v31 are touched (v8-v15 are
// callee-saved under AAPCS64), plus x0-x2. Per 16 activations the sums widen
// 8 -> 16 -> 32 bits, so the int8 value -128 with weight -1 correctly gives +128 and
// the 16-bit stage (at most 2 * 128 per lane) cannot overflow.
//
// int32_t ternary_dot_i8(const int8_t *act /*x0*/, const int8_t *w /*x1*/,
//                        uint64_t nblocks /*x2, elements / 16*/);
//   w is one int8 per weight. Any negative byte counts as -1 and any positive byte as +1.
//
// int32_t ternary_dot_packed2(const int8_t *act /*x0*/, const uint8_t *packed /*x1*/,
//                             uint64_t ngroups /*x2, elements / 64*/);
//   2-bit weight codes: 00 = 0, 01 = +1, 11 = -1 (10 is reserved and counts as 0).
//   64 weights occupy 16 bytes. Weight i (0..15) of 16-element block k (0..3) of a
//   group is stored in bits [2k+1:2k] of byte i of that group's 16 bytes.
//   A group consumes 64 activation bytes and 16 packed bytes.
//
// Both return 0 when the count is 0.

.global ternary_dot_i8
.global ternary_dot_packed2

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

ternary_dot_packed2:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 2f
    movi    v21.16b, #1
    movi    v22.16b, #3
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
    subs    x2, x2, #1
    b.ne    1b
2:  sub     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
