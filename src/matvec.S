// Matrix-vector primitives for the ternary engine (AArch64 NEON, no multiply in the
// ternary path). All sizes are runtime arguments. AAPCS64: v8-v15 (low halves) and
// x19-x28 are preserved; everything else may be clobbered.
//
// void ternary_matvec(const uint8_t *w /*x0, TERN2 rows*/, const int8_t *act /*x1*/,
//                     float *out /*x2*/, uint64_t rows /*x3*/, uint64_t nblocks /*x4,
//                     cols/16*/, float wscale /*s0*/, float ascale /*s1*/);
//   Row r starts at w + r * stride with stride = ceil(ceil(nblocks/4)*16 / 64) * 64
//   (docs/model-format.md). Each row is one ternary_dot_packed2 call, so only
//   ceil(nblocks/4)*16 bytes of a row are read, the padding is never touched.
//   out[r] = float(dot) * (wscale / ascale), where ascale is the value quantize_act
//   returned (x_q = round(x * ascale)). The division is done once. rows == 0 is a no-op.
//
// float quantize_act(const float *in /*x0*/, int8_t *out /*x1*/, uint64_t n /*x2*/);
//   -> s0 = ascale = 127 / max(absmax, 1e-5). out[i] = clamp(round(in[i] * ascale),
//   -128, 127) with round half away from zero (FCVTAS), the rule of llama.cpp
//   quantize_row_i8_s and tools/ref_engine.py (docs/model-notes.md). Writes exactly n
//   bytes and reads exactly n floats. A zero vector gives all zeros.
//
// void int8_matvec(const int8_t *w /*x0*/, const int8_t *act /*x1*/, float *out /*x2*/,
//                  uint64_t rows /*x3*/, uint64_t cols /*x4, any value*/,
//                  uint64_t stride /*x5, bytes*/, const float *rscale /*x6*/,
//                  float ascale /*s0*/);
//   For the INT8 embedding/head tensor. out[r] = float(dot(w_row, act)) * rscale[r] /
//   ascale, dot in int32 using widening multiplies (smull/sadalp). Reads exactly cols
//   bytes per row (a scalar tail handles cols % 16), so a row never over-reads.
.global ternary_matvec
.global quantize_act
.global int8_matvec
.section .text
ternary_matvec:
    cbz     x3, 9f
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     d8, [sp, #64]
    mov     x19, x0                 // weight row pointer
    mov     x20, x1                 // act
    mov     x21, x2                 // out
    mov     x22, x3                 // rows left
    mov     x23, x4                 // nblocks
    add     x24, x4, #3
    lsr     x24, x24, #2
    lsl     x24, x24, #4            // ceil(nblocks/4)*16
    add     x24, x24, #63
    and     x24, x24, #-64          // row stride
    fdiv    s8, s0, s1
1:  mov     x0, x20
    mov     x1, x19
    mov     x2, x23
    bl      ternary_dot_packed2
    scvtf   s0, w0
    fmul    s0, s0, s8
    str     s0, [x21], #4
    add     x19, x19, x24
    subs    x22, x22, #1
    b.ne    1b
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldr     d8, [sp, #64]
    ldp     x29, x30, [sp], #80
9:  ret
quantize_act:
    movi    v0.4s, #0
    mov     x3, x0
    lsr     x5, x2, #2
    cbz     x5, 2f
1:  ldr     q1, [x3], #16
    fabs    v1.4s, v1.4s
    fmax    v0.4s, v0.4s, v1.4s
    subs    x5, x5, #1
    b.ne    1b
2:  fmaxv   s0, v0.4s
    and     x5, x2, #3
    cbz     x5, 4f
3:  ldr     s1, [x3], #4
    fabs    s1, s1
    fmax    s0, s0, s1
    subs    x5, x5, #1
    b.ne    3b
4:  adr     x5, qa_consts
    ldr     s1, [x5]                // 1e-5
    fmax    s0, s0, s1
    ldr     s2, [x5, #4]            // 127.0
    fdiv    s2, s2, s0              // ascale
    dup     v3.4s, v2.s[0]
    mov     x3, x0
    mov     x5, x1
    lsr     x6, x2, #2
    cbz     x6, 6f
5:  ldr     q1, [x3], #16
    fmul    v1.4s, v1.4s, v3.4s
    fcvtas  v1.4s, v1.4s
    sqxtn   v1.4h, v1.4s
    sqxtn   v1.8b, v1.8h            // saturates to [-128, 127]
    str     s1, [x5], #4
    subs    x6, x6, #1
    b.ne    5b
6:  and     x6, x2, #3
    cbz     x6, 8f
    mov     w7, #127
    mov     w8, #-128
7:  ldr     s1, [x3], #4
    fmul    s1, s1, s2
    fcvtas  w9, s1
    cmp     w9, w7
    csel    w9, w9, w7, lt
    cmp     w9, w8
    csel    w9, w9, w8, gt
    strb    w9, [x5], #1
    subs    x6, x6, #1
    b.ne    7b
8:  fmov    s0, s2
    ret
.balign 4
qa_consts:
    .float  1.0e-5
    .float  127.0
int8_matvec:
    cbz     x3, 9f
    fmov    s6, s0
    lsr     x7, x4, #4              // 16-byte blocks
    and     x8, x4, #15             // tail bytes
1:  mov     x9, x1
    mov     x10, x0
    movi    v16.4s, #0
    mov     x11, x7
    cbz     x11, 3f
2:  ldr     q17, [x9], #16
    ldr     q18, [x10], #16
    smull   v19.8h, v17.8b, v18.8b
    smull2  v20.8h, v17.16b, v18.16b
    sadalp  v16.4s, v19.8h
    sadalp  v16.4s, v20.8h
    subs    x11, x11, #1
    b.ne    2b
3:  addv    s16, v16.4s
    fmov    w12, s16
    cbz     x8, 5f
    mov     x11, x8
4:  ldrsb   w13, [x9], #1
    ldrsb   w14, [x10], #1
    madd    w12, w13, w14, w12
    subs    x11, x11, #1
    b.ne    4b
5:  scvtf   s16, w12
    ldr     s17, [x6], #4
    fmul    s16, s16, s17
    fdiv    s16, s16, s6
    str     s16, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    1b
9:  ret
