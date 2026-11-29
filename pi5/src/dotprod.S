// 4-bit (INT4, group 64) weights with int8 group-quantised activations, on the Cortex-A76 dot
// product extension (FEAT-002 of pi5-qwen-coder). Layer tensors of models with FLAG_QACT.
//
// Activation scheme (docs/model-notes.md, tools/ref_engine.py): per token and per group of 64
// elements, amax = max|x| (at least 1e-20), inv = 127 / amax, q = clamp(round-half-even(x * inv),
// -128, 127) (fcvtns), scale = amax / 127 (f32 divisions, f32 multiply). A weight row holds two signed
// nibbles per byte (element 2j in the low nibble of byte j), group 64 = 32 bytes, f32 scale per group.
// Dot of one row with one quantised vector, in this order:
//   per group g: lane j (0..3) of an int32x4 accumulates, over the two 16-byte weight chunks
//   c = 0, 1 of the group, the 8 consecutive elements 32c + 8j .. 32c + 8j + 7 (four sdot: even
//   activations x low nibbles, odd activations x high nibbles, for each chunk; the activations are
//   split with ld2);
//   t = a_scale[g] * w_scale[g] (f32); acc[j] = acc[j] + float(isum[j]) * t   (separate fmul and
//   fadd, no fused multiply-add), sequentially over g;
//   result = (acc[0] + acc[1]) + (acc[2] + acc[3]).
// Every integer sum is exact, so single-row, batched and 4-core results are bit-identical.
//
// void quantize_act_g64(const float *x /*x0*/, int8_t *q /*x1*/, uint64_t n /*x2, multiple of 64*/,
//                       float *scales /*x3, n/64 floats*/);
//   Reads exactly n floats, writes exactly n bytes and n/64 floats. n == 0 is a no-op.
//
// float i4_dot_g64(const uint8_t *w /*x0*/, const int8_t *aq /*x1*/, const float *as /*x2*/,
//                  const float *ws /*x3*/, uint64_t ngroups /*x4*/);   -> s0
//   Reads exactly ngroups * 32 weight bytes, ngroups * 64 activation bytes and ngroups scales
//   of each kind. ngroups == 0 returns 0.0 without loading anything.
//   Clobbers x0-x4, v0-v7, v16-v31 (v8-v15 untouched).
//
// Batched jobs for smp_run (smp.S): x0 = core, x1 = pointer to the mm_args block below. Each
// core computes the rows [lo, hi) of smp_range(rows, core), so the result is bit-identical to a
// single call over all rows (-DSINGLE_CORE too).
//   i4mv_job   one activation vector (nb is ignored): out[r] = i4_dot_g64(row r)
//   i4mm_job   nb <= 8 vectors: each weight group is loaded and unpacked once and dotted with all
//              nb quantised vectors (accumulators on the stack); out[b * outs + r], same value as
//              the single-vector kernel for vector b.
//   tmm_job    ternary rows (TERN2), nb <= 8 int8 vectors with one ascale each:
//              out[b * outs + r] = float(dot) * (wscale / ascale_b), the value ternary_matvec gives.
// mm_args (all fields written by the caller, read-only for the jobs):
//   +0 weights (row 0)   +8 weight scales (i4: row 0 scale pointer; tmm: f32 wscale bits)
//   +16 int8 activations +24 activation scales (f32 per group for i4 / one per vector for tmm)
//   +32 out (floats)     +40 rows   +48 ngroups (i4) / nblocks (tmm)   +56 weight row stride (bytes)
//   +64 nb               +72 activation vector stride (bytes)   +80 scale vector stride (bytes)
//   +88 out vector stride (bytes)
// ternary_matvec_mm(x0 = mm_args) and i4_matvec_mm(x0 = mm_args): the whole matrix on the calling core
// (the four shares one after another, the same partition as smp_run). Clobbers like the jobs.
// -DDOT_MUTATE=1 (tests only): the high-nibble sdot is dropped from both i4 kernels (and ternary.S uses udot).
.global quantize_act_g64
.global i4_dot_g64
.global i4mv_job
.global i4mm_job
.global tmm_job
.global mm_args
.global ternary_matvec_mm
.global i4_matvec_mm
.equ A_W,    0
.equ A_WS,   8
.equ A_AQ,   16
.equ A_AS,   24
.equ A_OUT,  32
.equ A_ROWS, 40
.equ A_NG,   48
.equ A_STR,  56
.equ A_NB,   64
.equ A_AQS,  72
.equ A_ASS,  80
.equ A_OUTS, 88
.section .text
// Two sdot per 16 weight bytes: \lo / \hi are the sign-extended nibbles of \w (element 2j and 2j+1).
.macro UNPACK w, lo, hi
    shl     \lo\().16b, \w\().16b, #4
    sshr    \lo\().16b, \lo\().16b, #4
    sshr    \hi\().16b, \w\().16b, #4
.endm
.macro SDOT_HI acc, a, b
#if defined(DOT_MUTATE) && DOT_MUTATE == 1
    // mutant: high nibbles ignored
#else
    sdot    \acc, \a, \b
#endif
.endm
quantize_act_g64:
    lsr     x2, x2, #6
    cbz     x2, 9f
    adr     x4, qg_consts
    ld1r    {v28.4s}, [x4]              // 1e-20
    ldr     s29, [x4, #4]               // 127.0
1:  ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x0], #64
    fabs    v24.4s, v0.4s
    fabs    v25.4s, v1.4s
    fabs    v26.4s, v2.4s
    fabs    v27.4s, v3.4s
    fmax    v24.4s, v24.4s, v25.4s
    fmax    v26.4s, v26.4s, v27.4s
    fmax    v24.4s, v24.4s, v26.4s
    fabs    v25.4s, v4.4s
    fabs    v26.4s, v5.4s
    fabs    v27.4s, v6.4s
    fmax    v25.4s, v25.4s, v26.4s
    fabs    v26.4s, v7.4s
    fmax    v27.4s, v27.4s, v26.4s
    fmax    v25.4s, v25.4s, v27.4s
    fmax    v24.4s, v24.4s, v25.4s
    fabs    v25.4s, v16.4s
    fabs    v26.4s, v17.4s
    fabs    v27.4s, v18.4s
    fmax    v25.4s, v25.4s, v26.4s
    fabs    v26.4s, v19.4s
    fmax    v27.4s, v27.4s, v26.4s
    fmax    v25.4s, v25.4s, v27.4s
    fmax    v24.4s, v24.4s, v25.4s
    fabs    v25.4s, v20.4s
    fabs    v26.4s, v21.4s
    fabs    v27.4s, v22.4s
    fmax    v25.4s, v25.4s, v26.4s
    fabs    v26.4s, v23.4s
    fmax    v27.4s, v27.4s, v26.4s
    fmax    v25.4s, v25.4s, v27.4s
    fmax    v24.4s, v24.4s, v25.4s
    fmaxv   s24, v24.4s                 // amax of the group
    fmax    s24, s24, s28               // at least 1e-20
    fdiv    s25, s29, s24               // inv = 127 / amax
    fdiv    s26, s24, s29               // scale = amax / 127
    str     s26, [x3], #4
    fmul    v0.4s, v0.4s, v25.s[0]
    fmul    v1.4s, v1.4s, v25.s[0]
    fmul    v2.4s, v2.4s, v25.s[0]
    fmul    v3.4s, v3.4s, v25.s[0]
    fmul    v4.4s, v4.4s, v25.s[0]
    fmul    v5.4s, v5.4s, v25.s[0]
    fmul    v6.4s, v6.4s, v25.s[0]
    fmul    v7.4s, v7.4s, v25.s[0]
    fmul    v16.4s, v16.4s, v25.s[0]
    fmul    v17.4s, v17.4s, v25.s[0]
    fmul    v18.4s, v18.4s, v25.s[0]
    fmul    v19.4s, v19.4s, v25.s[0]
    fmul    v20.4s, v20.4s, v25.s[0]
    fmul    v21.4s, v21.4s, v25.s[0]
    fmul    v22.4s, v22.4s, v25.s[0]
    fmul    v23.4s, v23.4s, v25.s[0]
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    fcvtns  v16.4s, v16.4s
    fcvtns  v17.4s, v17.4s
    fcvtns  v18.4s, v18.4s
    fcvtns  v19.4s, v19.4s
    fcvtns  v20.4s, v20.4s
    fcvtns  v21.4s, v21.4s
    fcvtns  v22.4s, v22.4s
    fcvtns  v23.4s, v23.4s
    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s
    sqxtn   v16.4h, v16.4s
    sqxtn2  v16.8h, v17.4s
    sqxtn   v18.4h, v18.4s
    sqxtn2  v18.8h, v19.4s
    sqxtn   v20.4h, v20.4s
    sqxtn2  v20.8h, v21.4s
    sqxtn   v22.4h, v22.4s
    sqxtn2  v22.8h, v23.4s
    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h
    sqxtn   v16.8b, v16.8h
    sqxtn2  v16.16b, v18.8h
    sqxtn   v20.8b, v20.8h
    sqxtn2  v20.16b, v22.8h
    st1     {v0.16b}, [x1], #16
    st1     {v4.16b}, [x1], #16
    st1     {v16.16b}, [x1], #16
    st1     {v20.16b}, [x1], #16
    subs    x2, x2, #1
    b.ne    1b
9:  ret
.balign 4
qg_consts:
    .float  1.0e-20
    .float  127.0
// One weight group (32 bytes) unpacked into v18/v19 (chunk 0 low/high nibbles) and v20/v21
// (chunk 1), then the four sdot with the activations v0..v3 (ld2 of 64 bytes) into \acc.
.macro GROUP_DOT acc
    movi    \acc\().4s, #0
    sdot    \acc\().4s, v0.16b, v18.16b
    SDOT_HI \acc\().4s, v1.16b, v19.16b
    sdot    \acc\().4s, v2.16b, v20.16b
    SDOT_HI \acc\().4s, v3.16b, v21.16b
.endm
i4_dot_g64:
    movi    v7.4s, #0
    cbz     x4, 2f
1:  ld1     {v16.16b, v17.16b}, [x0], #32
    ld2     {v0.16b, v1.16b}, [x1], #32
    ld2     {v2.16b, v3.16b}, [x1], #32
    UNPACK  v16, v18, v19
    UNPACK  v17, v20, v21
    GROUP_DOT v4
    scvtf   v4.4s, v4.4s
    ldr     s5, [x2], #4
    ldr     s6, [x3], #4
    fmul    s5, s5, s6                  // t = a_scale * w_scale
    fmul    v4.4s, v4.4s, v5.s[0]
    fadd    v7.4s, v7.4s, v4.4s
    subs    x4, x4, #1
    b.ne    1b
2:  faddp   v7.4s, v7.4s, v7.4s
    faddp   s0, v7.2s
    ret
// i4mv_job(x0 = core, x1 = mm_args)
i4mv_job:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x1
    ldr     x1, [x19, #A_ROWS]
    mov     x2, x0
    mov     x0, x1
    mov     x1, x2
    bl      smp_range               // x0 = lo, x1 = hi
    mov     x20, x0                 // r
    mov     x21, x1                 // hi
    cmp     x20, x21
    b.hs    9f
    ldr     x22, [x19, #A_NG]
    ldr     x9, [x19, #A_STR]
    ldr     x23, [x19, #A_W]
    madd    x23, x20, x9, x23       // weight row pointer
    ldr     x9, [x19, #A_WS]
    lsl     x10, x22, #2            // scale bytes per row
    madd    x24, x20, x10, x9       // this row's scales
1:  mov     x0, x23
    ldr     x1, [x19, #A_AQ]
    ldr     x2, [x19, #A_AS]
    mov     x3, x24
    mov     x4, x22
    bl      i4_dot_g64
    ldr     x9, [x19, #A_OUT]
    str     s0, [x9, x20, lsl #2]
    ldr     x9, [x19, #A_STR]
    add     x23, x23, x9
    add     x24, x24, x22, lsl #2
    add     x20, x20, #1
    cmp     x20, x21
    b.lo    1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// i4mm_job(x0 = core, x1 = mm_args)
i4mm_job:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    sub     sp, sp, #128            // 8 accumulator vectors
    mov     x19, x1
    ldr     x1, [x19, #A_ROWS]
    mov     x2, x0
    mov     x0, x1
    mov     x1, x2
    bl      smp_range
    mov     x20, x0                 // r
    mov     x21, x1                 // hi
    cmp     x20, x21
    b.hs    9f
    ldr     x22, [x19, #A_NG]
    ldr     x9, [x19, #A_STR]
    ldr     x23, [x19, #A_W]
    madd    x23, x20, x9, x23       // weight row pointer
    ldr     x9, [x19, #A_WS]
    lsl     x10, x22, #2
    madd    x24, x20, x10, x9       // row scale pointer
1:  mov     x0, x23
    mov     x1, x24
    mov     x2, x19
    mov     x3, sp
    mov     x4, x20
    bl      i4_row_mm
    ldr     x9, [x19, #A_STR]
    add     x23, x23, x9
    add     x24, x24, x22, lsl #2
    add     x20, x20, #1
    cmp     x20, x21
    b.lo    1b
9:  add     sp, sp, #128
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// i4_row_mm(x0 = weight row, x1 = row scales, x2 = mm_args, x3 = 128-byte accumulator area,
// x4 = row index): stores out[b * outs + r] for every vector b. Clobbers x0-x17, v0-v7, v16-v31.
i4_row_mm:
    ldp     x5, x6, [x2, #A_AQ]     // aq base, as base
    ldr     x7, [x2, #A_NG]
    ldr     x8, [x2, #A_NB]
    ldr     x9, [x2, #A_AQS]
    ldr     x10, [x2, #A_ASS]
    movi    v7.4s, #0
    mov     x11, x3
    mov     x12, #8
1:  str     q7, [x11], #16          // zero the accumulators
    subs    x12, x12, #1
    b.ne    1b
    cbz     x7, 8f
2:  ld1     {v16.16b, v17.16b}, [x0], #32
    UNPACK  v16, v18, v19
    UNPACK  v17, v20, v21
    ldr     s22, [x1], #4           // this group's weight scale
    mov     x11, x5                 // activation cursor (vector 0, this group)
    mov     x12, x6                 // scale cursor
    mov     x13, x3                 // accumulator cursor
    mov     x14, x8                 // vectors left
3:  ld2     {v0.16b, v1.16b}, [x11]
    add     x15, x11, #32
    ld2     {v2.16b, v3.16b}, [x15]
    GROUP_DOT v4
    scvtf   v4.4s, v4.4s
    ldr     s5, [x12]
    fmul    s5, s5, s22
    fmul    v4.4s, v4.4s, v5.s[0]
    ldr     q7, [x13]
    fadd    v7.4s, v7.4s, v4.4s
    str     q7, [x13], #16
    add     x11, x11, x9
    add     x12, x12, x10
    subs    x14, x14, #1
    b.ne    3b
    add     x5, x5, #64
    add     x6, x6, #4
    subs    x7, x7, #1
    b.ne    2b
8:  ldr     x11, [x2, #A_OUT]
    add     x11, x11, x4, lsl #2    // out + r * 4
    ldr     x12, [x2, #A_OUTS]
    mov     x13, x3
    mov     x14, x8
4:  ldr     q7, [x13], #16
    faddp   v7.4s, v7.4s, v7.4s
    faddp   s7, v7.2s
    str     s7, [x11]
    add     x11, x11, x12
    subs    x14, x14, #1
    b.ne    4b
    ret
// tmm_job(x0 = core, x1 = mm_args): ternary rows, nb int8 vectors (see the header).
tmm_job:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x1
    ldr     x1, [x19, #A_ROWS]
    mov     x2, x0
    mov     x0, x1
    mov     x1, x2
    bl      smp_range
    mov     x20, x0                 // r
    mov     x21, x1                 // hi
    cmp     x20, x21
    b.hs    9f
    ldr     x9, [x19, #A_STR]
    ldr     x22, [x19, #A_W]
    madd    x22, x20, x9, x22       // weight row pointer
1:  ldr     x23, [x19, #A_NB]
    ldr     x24, [x19, #A_AQ]
    ldr     x25, [x19, #A_AS]
    ldr     x26, [x19, #A_OUT]
    add     x26, x26, x20, lsl #2   // out + r * 4
2:  mov     x0, x24
    mov     x1, x22
    ldr     x2, [x19, #A_NG]
    bl      ternary_dot_packed2
    scvtf   s0, w0
    ldr     s1, [x19, #A_WS]        // f32 wscale (low word)
    ldr     s2, [x25]
    fdiv    s1, s1, s2              // wscale / ascale_b
    fmul    s0, s0, s1
    str     s0, [x26]
    ldr     x9, [x19, #A_OUTS]
    add     x26, x26, x9
    ldr     x9, [x19, #A_AQS]
    add     x24, x24, x9
    ldr     x9, [x19, #A_ASS]
    add     x25, x25, x9
    subs    x23, x23, #1
    b.ne    2b
    ldr     x9, [x19, #A_STR]
    add     x22, x22, x9
    add     x20, x20, #1
    cmp     x20, x21
    b.lo    1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret
.macro SERIAL_MM name, job
\name:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, #0
1:  mov     x0, x20
    mov     x1, x19
    bl      \job
    add     x20, x20, #1
    cmp     x20, #4
    b.lo    1b
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
.endm
SERIAL_MM ternary_matvec_mm, tmm_job
SERIAL_MM i4_matvec_mm, i4mm_job
.section .bss
.balign 64
mm_args: .skip 128
