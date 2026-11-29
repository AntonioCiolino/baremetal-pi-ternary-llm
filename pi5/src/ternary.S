// Ternary dot-product kernels for AArch64 NEON with the dot-product extension (Cortex-A76,
// FEAT-002 of pi5-qwen-coder: `sdot` replaces the earlier mask-and-widen code of the Cortex-A53).
//
// Both kernels return sum(act[i] * w[i]) as int32 in w0, with w[i] in {-1, 0, +1}, and the
// integers are identical to the previous implementation (every product and sum is exact in
// int32). The weight codes are expanded to int8 {-1, 0, +1} (cmgt/cmlt for the int8 form, `tbl`
// through the table {0, +1, 0, -1} for the 2-bit form) and multiplied with `sdot`, so
// -128 * -1 = +128 stays exact. Registers: v0-v7 and v16-v31 and x0-x3 are clobbered (v8-v15 are
// callee-saved under AAPCS64 and untouched, no other x register is used).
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
// -DDOT_MUTATE=1 (tests only): udot instead of sdot (negative activations come out wrong).
.global ternary_dot_i8
.global ternary_dot_packed2
.section .text
.macro DOT acc, a, b
#if defined(DOT_MUTATE) && DOT_MUTATE == 1
    udot    \acc, \a, \b
#else
    sdot    \acc, \a, \b
#endif
.endm
ternary_dot_i8:
    movi    v0.16b, #0
    cbz     x2, 2f
1:  ldr     q16, [x0], #16
    ldr     q17, [x1], #16
    cmgt    v2.16b, v17.16b, #0     // 0xFF (= -1) where the weight is positive
    cmlt    v3.16b, v17.16b, #0     // 0xFF (= -1) where it is negative
    sub     v2.16b, v3.16b, v2.16b  // -1 negative, +1 positive, 0 zero
    DOT     v0.4s, v16.16b, v2.16b
    subs    x2, x2, #1
    b.ne    1b
2:  addv    s0, v0.4s
    fmov    w0, s0
    ret
ternary_dot_packed2:
    movi    v0.16b, #0
    movi    v1.16b, #0
    cbz     x2, 2f                      // nblocks == 0: no loads at all
    movz    w3, #0x0100                 // tbl table {0, +1, 0, -1}: code 10 stays 0
    movk    w3, #0xFF00, lsl #16
    fmov    s21, w3
    movi    v22.16b, #3
    lsr     x3, x2, #2                  // full groups of 4 blocks
    and     x2, x2, #3                  // tail blocks (0..3)
    cbz     x3, 3f
1:  ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x0], #64
    ldr     q20, [x1], #16
    and     v23.16b, v20.16b, v22.16b   // block 0: bits 1:0
    ushr    v24.16b, v20.16b, #2
    ushr    v25.16b, v20.16b, #4
    ushr    v26.16b, v20.16b, #6        // block 3: bits 7:6
    and     v24.16b, v24.16b, v22.16b   // block 1
    and     v25.16b, v25.16b, v22.16b   // block 2
    tbl     v23.16b, {v21.16b}, v23.16b
    tbl     v24.16b, {v21.16b}, v24.16b
    tbl     v25.16b, {v21.16b}, v25.16b
    tbl     v26.16b, {v21.16b}, v26.16b
    DOT     v0.4s, v16.16b, v23.16b
    DOT     v1.4s, v17.16b, v24.16b
    DOT     v0.4s, v18.16b, v25.16b
    DOT     v1.4s, v19.16b, v26.16b
    subs    x3, x3, #1
    b.ne    1b
3:  cbz     x2, 2f
    // Tail: one packed group (16 bytes, padded) but only 16 act bytes per real block.
    ldr     q20, [x1]
    ldr     q16, [x0], #16
    and     v23.16b, v20.16b, v22.16b           // block 0
    tbl     v23.16b, {v21.16b}, v23.16b
    DOT     v0.4s, v16.16b, v23.16b
    cmp     x2, #1
    b.eq    2f
    ldr     q17, [x0], #16
    ushr    v24.16b, v20.16b, #2
    and     v24.16b, v24.16b, v22.16b           // block 1
    tbl     v24.16b, {v21.16b}, v24.16b
    DOT     v1.4s, v17.16b, v24.16b
    cmp     x2, #2
    b.eq    2f
    ldr     q18, [x0]
    ushr    v25.16b, v20.16b, #4
    and     v25.16b, v25.16b, v22.16b           // block 2
    tbl     v25.16b, {v21.16b}, v25.16b
    DOT     v0.4s, v18.16b, v25.16b
2:  add     v0.4s, v0.4s, v1.4s
    addv    s0, v0.4s
    fmov    w0, s0
    ret
