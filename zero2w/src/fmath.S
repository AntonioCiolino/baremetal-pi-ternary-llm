// Scalar and vector float32 library, no libm. AAPCS64: v8-v15 low halves and x19-x28 are
// preserved. Leaf routines clobber only v0-v7 and x0-x10. Accuracy (checked in
// src/llmtests.S against host double results rounded to float32):
//   expf:     rel error <= 2e-7 for x in [-87.3, 88]; x < -87.3 returns 0 (the true result
//             is denormal), x > 88 is clamped to 88. Range reduction x = k*ln2 + r with a
//             two-part ln2, |r| <= 0.347, degree-7 Taylor polynomial for e^r, scaled by 2^k
//             built in the exponent field.
//   silu:     x / (1 + expf(-x)), rel error <= 4e-7 (exact fdiv).
//   softmax:  max-subtract, expf, exact fdiv by the sum; rel error <= 4e-7 per element.
//   rmsnorm:  w * (x * (1 / sqrt(mean(x^2) + eps))) with fsqrt and fdiv (no frsqrte). The
//             sum of squares uses 4 lane partial sums, so it differs from a sequential
//             sum by float rounding only; rel error <= 4e-7 for well-scaled inputs.
//   dot_f32:  4 lane partial sums plus a scalar tail; rel error ~ n * 6e-8 worst case.
//   vec_*:    one rounding per element (exact IEEE).
//   dot_f32_i8, axpy_i8: float x int8 for the KV cache, embedding and head (int8 converted
//             exactly to float, fmla accumulation).
//   dot_f32_i4, axpy_i4: float x INT4 rows (embedding and head of Falcon-E): two signed
//             nibbles per byte (element 2j in the low nibble of byte j), one f32 scale per
//             `group` elements. The group must be a multiple of 16 (model_check requires it),
//             so only the last group of a row can end in a partial 16-block; that tail is
//             scalar. Reads exactly ceil(n/2) row bytes, n floats, ceil(n/group) scales.
//             dot_f32_i4: per group, 4+4 lane fmla partial sums of act * float(q), reduced,
//             then multiplied by the group scale and added to the row sum (the order differs
//             from a sequential sum by float rounding only).
.global expf
.global silu
.global softmax
.global rmsnorm
.global vec_mul
.global vec_add
.global vec_scale
.global dot_f32
.global argmax_f32
.global dot_f32_i8
.global axpy_i8
.global dot_f32_i4
.global axpy_i4
.section .text
// EXPF4: v0 = expf(v0) per lane, the operations of expf (below -87.3 or NaN -> 0, min 88, k =
// round(x log2 e), r = x - k ln2_hi - k ln2_lo fused, degree-7 Horner, times 2^k). Needs v18-v23
// = -87.3, 88, log2(e), ln2_hi, ln2_lo, 1/5040 and x4 -> exp_tab + 20 (the next coefficients).
// Clobbers v1-v7, v24-v28.
.macro EXPF4
    fcmge   v24.4s, v0.4s, v18.4s   // keep: x >= -87.3 (false for NaN)
    fmin    v0.4s, v0.4s, v19.4s
    fmul    v2.4s, v0.4s, v20.4s
    frintn  v2.4s, v2.4s
    fcvtzs  v25.4s, v2.4s           // k
    mov     v4.16b, v0.16b
    fmls    v4.4s, v2.4s, v21.4s    // x - k * ln2_hi
    fmls    v4.4s, v2.4s, v22.4s    // r
    mov     v5.16b, v23.16b
    .irp off, 4, 8, 12, 16, 20, 24, 28
    ldr     s1, [x4, #\off]
    dup     v1.4s, v1.s[0]
    fmla    v1.4s, v5.4s, v4.4s     // c + p * r (fmadd s5, s5, s4, s1)
    mov     v5.16b, v1.16b
    .endr
    movi    v26.4s, #127
    add     v25.4s, v25.4s, v26.4s
    shl     v25.4s, v25.4s, #23     // 2^k
    fmul    v0.4s, v5.4s, v25.4s
    and     v0.16b, v0.16b, v24.16b
.endm
// float expf(float x /*s0*/) -> s0. Clobbers v0-v5, w9, w10.
expf:
    adr     x9, exp_tab
    ldr     s1, [x9]
    fcmp    s0, s1
    b.lt    8f                      // below -87.3 (or NaN): 0
    ldr     s1, [x9, #4]
    fmin    s0, s0, s1
    ldr     s1, [x9, #8]
    fmul    s2, s0, s1              // x * log2(e)
    frintn  s2, s2
    fcvtzs  w10, s2                 // k
    ldr     s3, [x9, #12]
    fmsub   s4, s2, s3, s0          // x - k * ln2_hi (exact)
    ldr     s3, [x9, #16]
    fmsub   s4, s2, s3, s4          // r = ... - k * ln2_lo
    ldr     s5, [x9, #20]           // 1/5040
    .irp off, 24, 28, 32, 36, 40, 44, 48
    ldr     s1, [x9, #\off]         // 1/720 ... 1/2, 1, 1
    fmadd   s5, s5, s4, s1
    .endr
    add     w10, w10, #127
    lsl     w10, w10, #23
    fmov    s1, w10                 // 2^k
    fmul    s0, s5, s1
    ret
8:  movi    d0, #0
    ret
.balign 4
exp_tab:
    .float  -87.3
    .float  88.0
    .float  1.44269504088896341
    .word   0x3F317200              // ln2_hi, low 9 mantissa bits zero
    .word   0x35BFBE8E              // ln2_lo
    .float  1.98412698412698413e-4  // 1/5040
    .float  1.38888888888888894e-3  // 1/720
    .float  8.33333333333333322e-3  // 1/120
    .float  4.16666666666666644e-2  // 1/24
    .float  1.66666666666666657e-1  // 1/6
    .float  0.5
    .float  1.0
    .float  1.0
// float silu(float x /*s0*/) -> s0
silu:
    stp     x29, x30, [sp, #-32]!
    str     d8, [sp, #16]
    fmov    s8, s0
    fneg    s0, s0
    bl      expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s8, s0
    ldr     d8, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// void softmax(float *x /*x0, in place*/, uint64_t n /*x1*/)
// Four lanes at a time: max (order does not matter for fmax), e = expf(x - max) with EXPF4 (the same
// operations as expf per lane), the sum added lane by lane in index order (as the scalar loop did),
// then x / sum. Bit-identical to the scalar version. Clobbers x2-x5, v0-v7, v16-v28.
softmax:
    cbz     x1, 9f
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     d8, d9, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldr     s8, [x19]               // max
    lsr     x3, x20, #2
    mov     x2, x19
    cbz     x3, 12f
    dup     v16.4s, v8.s[0]
11: ldr     q0, [x2], #16
    fmax    v16.4s, v16.4s, v0.4s
    subs    x3, x3, #1
    b.ne    11b
    fmaxv   s8, v16.4s
12: and     x3, x20, #3
    cbz     x3, 2f
13: ldr     s0, [x2], #4
    fmax    s8, s8, s0
    subs    x3, x3, #1
    b.ne    13b
2:  movi    d9, #0                  // sum
    dup     v17.4s, v8.s[0]
    adr     x4, exp_tab
    ld1r    {v18.4s}, [x4], #4      // -87.3
    ld1r    {v19.4s}, [x4], #4      // 88.0
    ld1r    {v20.4s}, [x4], #4      // log2(e)
    ld1r    {v21.4s}, [x4], #4      // ln2_hi
    ld1r    {v22.4s}, [x4], #4      // ln2_lo
    ld1r    {v23.4s}, [x4]          // 1/5040
    mov     x2, x19
    lsr     x3, x20, #2
    cbz     x3, 31f
3:  ldr     q0, [x2]
    fsub    v0.4s, v0.4s, v17.4s
    EXPF4
    str     q0, [x2], #16
    fadd    s9, s9, s0              // sum in index order
    mov     s1, v0.s[1]
    fadd    s9, s9, s1
    mov     s1, v0.s[2]
    fadd    s9, s9, s1
    mov     s1, v0.s[3]
    fadd    s9, s9, s1
    subs    x3, x3, #1
    b.ne    3b
31: and     x3, x20, #3
    cbz     x3, 33f
32: ldr     s0, [x2]
    fsub    s0, s0, s8
    stp     x2, x3, [sp, #48]
    bl      expf
    ldp     x2, x3, [sp, #48]
    str     s0, [x2], #4
    fadd    s9, s9, s0
    subs    x3, x3, #1
    b.ne    32b
33: dup     v1.4s, v9.s[0]
    mov     x2, x19
    lsr     x3, x20, #2
    cbz     x3, 42f
41: ldr     q0, [x2]
    fdiv    v0.4s, v0.4s, v1.4s
    str     q0, [x2], #16
    subs    x3, x3, #1
    b.ne    41b
42: and     x3, x20, #3
    cbz     x3, 44f
43: ldr     s0, [x2]
    fdiv    s0, s0, s9
    str     s0, [x2], #4
    subs    x3, x3, #1
    b.ne    43b
44: ldp     x19, x20, [sp, #16]
    ldp     d8, d9, [sp, #32]
    ldp     x29, x30, [sp], #64
9:  ret
// void rmsnorm(const float *x /*x0*/, const float *w /*x1*/, float *out /*x2*/,
//              uint64_t n /*x3*/, float eps /*s0*/). out may alias x.
rmsnorm:
    cbz     x3, 9f
    fmov    s7, s0
    movi    v1.4s, #0
    mov     x4, x0
    lsr     x5, x3, #2
    cbz     x5, 2f
1:  ldr     q2, [x4], #16
    fmla    v1.4s, v2.4s, v2.4s
    subs    x5, x5, #1
    b.ne    1b
2:  faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    and     x5, x3, #3
    cbz     x5, 4f
3:  ldr     s2, [x4], #4
    fmadd   s1, s2, s2, s1
    subs    x5, x5, #1
    b.ne    3b
4:  ucvtf   s2, x3
    fdiv    s1, s1, s2              // mean of squares
    fadd    s1, s1, s7
    fsqrt   s1, s1
    fmov    s3, #1.0
    fdiv    s3, s3, s1              // 1 / sqrt(mean + eps), exact division
    dup     v3.4s, v3.s[0]
    mov     x4, x0
    mov     x6, x1
    mov     x7, x2
    lsr     x5, x3, #2
    cbz     x5, 6f
5:  ldr     q2, [x4], #16
    ldr     q4, [x6], #16
    fmul    v2.4s, v2.4s, v3.4s
    fmul    v2.4s, v2.4s, v4.4s
    str     q2, [x7], #16
    subs    x5, x5, #1
    b.ne    5b
6:  and     x5, x3, #3
    cbz     x5, 9f
7:  ldr     s2, [x4], #4
    ldr     s4, [x6], #4
    fmul    s2, s2, s3
    fmul    s2, s2, s4
    str     s2, [x7], #4
    subs    x5, x5, #1
    b.ne    7b
9:  ret
// Element-wise helper: out[i] = a[i] OP b[i], x0 = a, x1 = b, x2 = out, x3 = n.
.macro VEC2 name, vop, sop
\name:
    lsr     x4, x3, #2
    cbz     x4, 2f
1:  ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    \vop    v0.4s, v0.4s, v1.4s
    str     q0, [x2], #16
    subs    x4, x4, #1
    b.ne    1b
2:  and     x4, x3, #3
    cbz     x4, 4f
3:  ldr     s0, [x0], #4
    ldr     s1, [x1], #4
    \sop    s0, s0, s1
    str     s0, [x2], #4
    subs    x4, x4, #1
    b.ne    3b
4:  ret
.endm
VEC2 vec_mul, fmul, fmul
VEC2 vec_add, fadd, fadd
// void vec_scale(const float *in /*x0*/, float *out /*x1*/, uint64_t n /*x2*/, float s /*s0*/)
vec_scale:
    dup     v2.4s, v0.s[0]
    lsr     x4, x2, #2
    cbz     x4, 2f
1:  ldr     q1, [x0], #16
    fmul    v1.4s, v1.4s, v2.4s
    str     q1, [x1], #16
    subs    x4, x4, #1
    b.ne    1b
2:  and     x4, x2, #3
    cbz     x4, 4f
3:  ldr     s1, [x0], #4
    fmul    s1, s1, s2
    str     s1, [x1], #4
    subs    x4, x4, #1
    b.ne    3b
4:  ret
// float dot_f32(const float *a /*x0*/, const float *b /*x1*/, uint64_t n /*x2*/) -> s0
dot_f32:
    movi    v0.4s, #0
    lsr     x4, x2, #2
    cbz     x4, 2f
1:  ldr     q1, [x0], #16
    ldr     q2, [x1], #16
    fmla    v0.4s, v1.4s, v2.4s
    subs    x4, x4, #1
    b.ne    1b
2:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    and     x4, x2, #3
    cbz     x4, 4f
3:  ldr     s1, [x0], #4
    ldr     s2, [x1], #4
    fmadd   s0, s1, s2, s0
    subs    x4, x4, #1
    b.ne    3b
4:  ret
// uint64_t argmax_f32(const float *x /*x0*/, uint64_t n /*x1*/) -> x0 = index of the first
// maximum (0 when n == 0). NaN inputs are never selected.
argmax_f32:
    mov     x2, #0
    cbz     x1, 9f
    ldr     s0, [x0]
    mov     x3, #1
1:  cmp     x3, x1
    b.hs    9f
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    b.le    2f
    fmov    s0, s1
    mov     x2, x3
2:  add     x3, x3, #1
    b       1b
9:  mov     x0, x2
    ret
// float dot_f32_i8(const float *a /*x0*/, const int8_t *b /*x1*/, uint64_t n /*x2*/) -> s0
// Reads exactly n floats and n bytes (8-wide loop, scalar tail).
dot_f32_i8:
    movi    v0.4s, #0
    movi    v6.4s, #0
    lsr     x4, x2, #3
    cbz     x4, 2f
1:  ldr     d1, [x1], #8
    sxtl    v1.8h, v1.8b
    sxtl    v2.4s, v1.4h
    sxtl2   v3.4s, v1.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ldp     q4, q5, [x0], #32
    fmla    v0.4s, v4.4s, v2.4s
    fmla    v6.4s, v5.4s, v3.4s
    subs    x4, x4, #1
    b.ne    1b
2:  fadd    v0.4s, v0.4s, v6.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    and     x4, x2, #7
    cbz     x4, 4f
3:  ldr     s1, [x0], #4
    ldrsb   w5, [x1], #1
    scvtf   s2, w5
    fmadd   s0, s1, s2, s0
    subs    x4, x4, #1
    b.ne    3b
4:  ret
// void axpy_i8(float *out /*x0*/, const int8_t *b /*x1*/, uint64_t n /*x2*/, float c /*s0*/)
// out[i] += c * b[i]. Reads exactly n bytes.
axpy_i8:
    dup     v7.4s, v0.s[0]
    lsr     x4, x2, #3
    cbz     x4, 2f
1:  ldr     d1, [x1], #8
    sxtl    v1.8h, v1.8b
    sxtl    v2.4s, v1.4h
    sxtl2   v3.4s, v1.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ldp     q4, q5, [x0]
    fmla    v4.4s, v2.4s, v7.4s
    fmla    v5.4s, v3.4s, v7.4s
    stp     q4, q5, [x0], #32
    subs    x4, x4, #1
    b.ne    1b
2:  and     x4, x2, #7
    cbz     x4, 4f
3:  ldr     s1, [x0]
    ldrsb   w5, [x1], #1
    scvtf   s2, w5
    fmadd   s1, s2, s0, s1
    str     s1, [x0], #4
    subs    x4, x4, #1
    b.ne    3b
4:  ret
// Unpack 8 bytes of INT4 in v1.8b to 16 sign-extended int8 in v1.16b (element 2j = low
// nibble of byte j). Clobbers v2, v3.
.macro UNPACK4
    shl     v2.8b, v1.8b, #4
    sshr    v2.8b, v2.8b, #4
    sshr    v3.8b, v1.8b, #4
    zip1    v1.16b, v2.16b, v3.16b
.endm
// float dot_i8_i4(const int8_t *a /*x0*/, const uint8_t *row /*x1*/, uint64_t n /*x2*/,
//                 uint64_t group /*x3*/, const float *scales /*x4*/) -> s0.
// Integer version of dot_f32_i4 for the quantised head input: per group the int8 x int4 products
// are summed exactly in int32 (smull/sadalp, |sum| <= group * 127 * 8), converted to f32 and
// added as s0 += float(sum_g) * scale_g (fmadd), groups in order. Clobbers v0-v7, v16-v19,
// x0-x10.
// group must be a nonzero multiple of 16; only the last group may have a tail (n % 16).
.global dot_i8_i4
dot_i8_i4:
    movi    d7, #0
1:  cbz     x2, 9f
    cmp     x2, x3
    csel    x5, x2, x3, lo          // elements in this group
    sub     x2, x2, x5
    movi    v0.4s, #0
    movi    v6.4s, #0
    // 32 weights per step: low nibbles are the even elements, high nibbles the odd ones; ld2
    // splits the activations the same way, so no zip is needed (the int32 group sum does not
    // depend on the order). smlal into int16 (|product| <= 8 * 128), widened every 16 steps.
    lsr     x6, x5, #5
    cbz     x6, 21f
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v18.8h, #0
    movi    v19.8h, #0
20: ldr     q1, [x1], #16
    ld2     {v4.16b, v5.16b}, [x0], #32
    shl     v2.16b, v1.16b, #4
    sshr    v2.16b, v2.16b, #4      // elements 2j
    sshr    v3.16b, v1.16b, #4      // elements 2j + 1
#ifdef HEAD4_MUTATE
    smlal   v16.8h, v3.8b, v4.8b    // mutation: odd weights times even activations
#else
    smlal   v16.8h, v2.8b, v4.8b
#endif
    smlal2  v17.8h, v2.16b, v4.16b
    smlal   v18.8h, v3.8b, v5.8b
    smlal2  v19.8h, v3.16b, v5.16b
    subs    x6, x6, #1
    tst     x6, #15
    b.ne    20b
    sadalp  v0.4s, v16.8h
    sadalp  v6.4s, v17.8h
    sadalp  v0.4s, v18.8h
    sadalp  v6.4s, v19.8h
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v18.8h, #0
    movi    v19.8h, #0
    cbnz    x6, 20b
21: tbz     x5, #4, 3f              // one more block of 16
    mov     x6, #1
2:  ldr     d1, [x1], #8
    UNPACK4                         // v1.16b = 16 signed weights (clobbers v2, v3)
    ldr     q5, [x0], #16
    smull   v2.8h, v1.8b, v5.8b
    smull2  v3.8h, v1.16b, v5.16b
    sadalp  v0.4s, v2.8h
    sadalp  v6.4s, v3.8h
    subs    x6, x6, #1
    b.ne    2b
3:  add     v0.4s, v0.4s, v6.4s
    addv    s0, v0.4s
    fmov    w9, s0                  // int32 group sum
    and     x6, x5, #15             // scalar tail (last group only)
    lsr     x7, x6, #1
    cbz     x7, 5f
4:  ldrb    w8, [x1], #1
    sbfx    w10, w8, #0, #4
    ldrsb   w5, [x0], #1
    madd    w9, w10, w5, w9
    sbfx    w10, w8, #4, #4
    ldrsb   w5, [x0], #1
    madd    w9, w10, w5, w9
    subs    x7, x7, #1
    b.ne    4b
5:  tbz     x6, #0, 6f
    ldrb    w8, [x1], #1
    sbfx    w10, w8, #0, #4
    ldrsb   w5, [x0], #1
    madd    w9, w10, w5, w9
6:  scvtf   s0, w9
    ldr     s1, [x4], #4
    fmadd   s7, s0, s1, s7
    b       1b
9:  fmov    s0, s7
    ret
// float dot_f32_i4(const float *a /*x0*/, const uint8_t *row /*x1*/, uint64_t n /*x2*/,
//                  uint64_t group /*x3*/, const float *scales /*x4*/) -> s0.
// Clobbers v0-v7, x0-x10. group must be a nonzero multiple of 16.
dot_f32_i4:
    movi    d7, #0
1:  cbz     x2, 9f
    cmp     x2, x3
    csel    x5, x2, x3, lo          // elements in this group
    sub     x2, x2, x5
    movi    v0.4s, #0
    movi    v6.4s, #0
    lsr     x6, x5, #4
    cbz     x6, 3f
2:  ldr     d1, [x1], #8
    UNPACK4
    sxtl    v2.8h, v1.8b
    sxtl2   v3.8h, v1.16b
    sxtl    v4.4s, v2.4h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0], #16
    fmla    v0.4s, v4.4s, v5.4s
    sxtl2   v4.4s, v2.8h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0], #16
    fmla    v6.4s, v4.4s, v5.4s
    sxtl    v4.4s, v3.4h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0], #16
    fmla    v0.4s, v4.4s, v5.4s
    sxtl2   v4.4s, v3.8h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0], #16
    fmla    v6.4s, v4.4s, v5.4s
    subs    x6, x6, #1
    b.ne    2b
3:  fadd    v0.4s, v0.4s, v6.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    and     x6, x5, #15             // scalar tail (last group only)
    lsr     x7, x6, #1
    cbz     x7, 5f
4:  ldrb    w8, [x1], #1
    sbfx    w9, w8, #0, #4
    sbfx    w10, w8, #4, #4
    ldr     s1, [x0], #4
    scvtf   s2, w9
    fmadd   s0, s1, s2, s0
    ldr     s1, [x0], #4
    scvtf   s2, w10
    fmadd   s0, s1, s2, s0
    subs    x7, x7, #1
    b.ne    4b
5:  tbz     x6, #0, 6f
    ldrb    w8, [x1], #1
    sbfx    w9, w8, #0, #4
    ldr     s1, [x0], #4
    scvtf   s2, w9
    fmadd   s0, s1, s2, s0
6:  ldr     s1, [x4], #4
    fmadd   s7, s0, s1, s7
    b       1b
9:  fmov    s0, s7
    ret
// void axpy_i4(float *out /*x0*/, const uint8_t *row /*x1*/, uint64_t n /*x2*/,
//              uint64_t group /*x3*/, const float *scales /*x4*/, float c /*s0*/)
// out[i] += c * scale[i / group] * q[i]. Clobbers v1-v6, x0-x10 (s0 kept).
axpy_i4:
1:  cbz     x2, 9f
    cmp     x2, x3
    csel    x5, x2, x3, lo
    sub     x2, x2, x5
    ldr     s6, [x4], #4
    fmul    s6, s6, s0              // c * group scale
    dup     v6.4s, v6.s[0]
    lsr     x6, x5, #4
    cbz     x6, 3f
2:  ldr     d1, [x1], #8
    UNPACK4
    sxtl    v2.8h, v1.8b
    sxtl2   v3.8h, v1.16b
    sxtl    v4.4s, v2.4h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0]
    fmla    v5.4s, v4.4s, v6.4s
    str     q5, [x0], #16
    sxtl2   v4.4s, v2.8h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0]
    fmla    v5.4s, v4.4s, v6.4s
    str     q5, [x0], #16
    sxtl    v4.4s, v3.4h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0]
    fmla    v5.4s, v4.4s, v6.4s
    str     q5, [x0], #16
    sxtl2   v4.4s, v3.8h
    scvtf   v4.4s, v4.4s
    ldr     q5, [x0]
    fmla    v5.4s, v4.4s, v6.4s
    str     q5, [x0], #16
    subs    x6, x6, #1
    b.ne    2b
3:  and     x6, x5, #15
    lsr     x7, x6, #1
    cbz     x7, 5f
4:  ldrb    w8, [x1], #1
    sbfx    w9, w8, #0, #4
    sbfx    w10, w8, #4, #4
    scvtf   s2, w9
    ldr     s1, [x0]
    fmadd   s1, s2, s6, s1
    str     s1, [x0], #4
    scvtf   s2, w10
    ldr     s1, [x0]
    fmadd   s1, s2, s6, s1
    str     s1, [x0], #4
    subs    x7, x7, #1
    b.ne    4b
5:  tbz     x6, #0, 1b
    ldrb    w8, [x1], #1
    sbfx    w9, w8, #0, #4
    scvtf   s2, w9
    ldr     s1, [x0]
    fmadd   s1, s2, s6, s1
    str     s1, [x0], #4
    b       1b
9:  ret
