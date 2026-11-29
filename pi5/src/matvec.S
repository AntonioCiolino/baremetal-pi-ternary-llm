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
//
// Row-split jobs for smp_run (smp.S), kernels above unchanged. Each share computes rows
// [lo, hi) = smp_range(rows, core) with the same kernel, so the result is bit-identical to
// one call over all rows.
//   tmv_job(core, w, act, out, rows, nblocks, scales) scales = f32 wscale | f32 ascale << 32
//   tmvf_job(core, w, act, out, rows, nblocks, scales) scales = f32 wscale
//
// void ternary_matvec_f32(const uint8_t *w /*x0*/, const float *act /*x1*/, float *out /*x2*/,
//                         uint64_t rows /*x3*/, uint64_t nblocks /*x4*/, float wscale /*s0*/);
//   Float activations (act_bits 0 models such as TriLM): out[r] = wscale * sum_i w_ri * act[i].
//   No multiply in the dot: each code selects the activation (and with a lane mask) and
//   -1 flips its sign bit (eor), then adds. Same row layout and read bounds as
//   ternary_matvec; reads exactly nblocks*16 floats. Reserved code 10 counts as 0.
//
// void int8_matvec_f32(const int8_t *w /*x0*/, const float *act /*x1*/, float *out /*x2*/,
//                      uint64_t rows /*x3*/, uint64_t cols /*x4, any value*/,
//                      const float *rscale /*x5*/);
//   INT8 layer tensors of conventional models (act_bits 0): out[r] = rscale[r] *
//   sum_i float(w[r,i]) * act[i]. Row stride is cols rounded up to 64 bytes
//   (docs/model-format.md). Reads exactly cols bytes per row and cols floats, so neither
//   the row padding nor anything past the activation is touched. rows == 0 is a no-op.
//   i8mvf_job(core, w, act, out, rows, cols, rscale) is the smp_run row-split wrapper.
.global ternary_matvec
.global quantize_act
.global int8_matvec
.global ternary_matvec_f32
.global tmv_job
.global tmvf_job
.global int8_matvec_f32
.global i8mvf_job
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
ternary_matvec_f32:
    cbz     x3, 9f
    fmov    s26, s0                 // wscale (v0 holds the codes below)
    add     x5, x4, #3
    lsr     x5, x5, #2
    lsl     x5, x5, #4
    add     x5, x5, #63
    and     x5, x5, #-64            // row stride
    movi    v28.16b, #1
    movi    v29.16b, #3
    movi    v30.4s, #0x80, lsl #24  // float sign bit
    movi    v31.16b, #0xFE          // -2: ushl by it shifts right by 2
1:  mov     x6, x4                  // blocks left in this row
    mov     x7, x0
    mov     x8, x1
    movi    v20.4s, #0
    movi    v21.4s, #0
    cbz     x6, 5f
2:  ldr     q0, [x7], #16           // one group: 4 blocks of 16 weights
    movi    v27.16b, #0             // shift for block k is -2k
    mov     x9, #4
3:  ushl    v1.16b, v0.16b, v27.16b
    and     v1.16b, v1.16b, v29.16b
    cmeq    v2.16b, v1.16b, v28.16b // +1
    cmeq    v3.16b, v1.16b, v29.16b // -1
    orr     v2.16b, v2.16b, v3.16b  // nonzero
    sxtl    v4.8h, v2.8b
    sxtl2   v5.8h, v2.16b
    sxtl    v16.4s, v4.4h
    sxtl2   v17.4s, v4.8h
    sxtl    v18.4s, v5.4h
    sxtl2   v19.4s, v5.8h
    sxtl    v4.8h, v3.8b
    sxtl2   v5.8h, v3.16b
    sxtl    v22.4s, v4.4h
    sxtl2   v23.4s, v4.8h
    sxtl    v24.4s, v5.4h
    sxtl2   v25.4s, v5.8h
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x8], #64
    and     v4.16b, v4.16b, v16.16b
    and     v5.16b, v5.16b, v17.16b
    and     v6.16b, v6.16b, v18.16b
    and     v7.16b, v7.16b, v19.16b
    and     v22.16b, v22.16b, v30.16b
    and     v23.16b, v23.16b, v30.16b
    and     v24.16b, v24.16b, v30.16b
    and     v25.16b, v25.16b, v30.16b
    eor     v4.16b, v4.16b, v22.16b
    eor     v5.16b, v5.16b, v23.16b
    eor     v6.16b, v6.16b, v24.16b
    eor     v7.16b, v7.16b, v25.16b
    fadd    v20.4s, v20.4s, v4.4s
    fadd    v21.4s, v21.4s, v5.4s
    fadd    v20.4s, v20.4s, v6.4s
    fadd    v21.4s, v21.4s, v7.4s
    add     v27.16b, v27.16b, v31.16b
    subs    x6, x6, #1
    b.eq    5f
    subs    x9, x9, #1
    b.ne    3b
    b       2b
5:  fadd    v20.4s, v20.4s, v21.4s
    faddp   v20.4s, v20.4s, v20.4s
    faddp   s20, v20.2s
    fmul    s20, s20, s26
    str     s20, [x2], #4
    add     x0, x0, x5
    subs    x3, x3, #1
    b.ne    1b
9:  ret
// tmv_job / tmvf_job: x0 = core, x1 = w, x2 = act, x3 = out, x4 = rows, x5 = nblocks, x6 = scales.
tmv_job:
    mov     x7, #1
    b       1f
tmvf_job:
    mov     x7, #0
1:  stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    mov     x22, x5
    mov     x23, x6
    mov     x24, x7
    mov     x1, x0
    mov     x0, x4
    bl      smp_range
    sub     x3, x1, x0              // rows in this share
    cbz     x3, 2f
    add     x4, x22, #3
    lsr     x4, x4, #2
    lsl     x4, x4, #4
    add     x4, x4, #63
    and     x4, x4, #-64            // row stride
    madd    x19, x0, x4, x19        // w + lo * stride
    add     x2, x21, x0, lsl #2     // out + lo * 4
    mov     x0, x19
    mov     x1, x20
    mov     x4, x22
    fmov    s0, w23
    lsr     x5, x23, #32
    fmov    s1, w5
    cbz     x24, 3f
    bl      ternary_matvec
    b       2f
3:  bl      ternary_matvec_f32
2:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
int8_matvec_f32:
    cbz     x3, 9f
    and     x6, x4, #15             // tail elements
    lsr     x7, x4, #4              // 16-element blocks
    add     x8, x4, #63
    and     x8, x8, #-64            // row stride
1:  mov     x9, x0                  // weight cursor
    mov     x10, x1                 // act cursor
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x11, x7
    cbz     x11, 3f
2:  ldr     q0, [x9], #16
    sxtl    v1.8h, v0.8b
    sxtl2   v2.8h, v0.16b
    sxtl    v4.4s, v1.4h
    sxtl2   v5.4s, v1.8h
    sxtl    v6.4s, v2.4h
    sxtl2   v7.4s, v2.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x10], #64
    fmla    v16.4s, v4.4s, v20.4s
    fmla    v17.4s, v5.4s, v21.4s
    fmla    v18.4s, v6.4s, v22.4s
    fmla    v19.4s, v7.4s, v23.4s
    subs    x11, x11, #1
    b.ne    2b
3:  fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    cbz     x6, 5f
    mov     x11, x6
4:  ldrsb   w12, [x9], #1
    scvtf   s17, w12
    ldr     s18, [x10], #4
    fmadd   s16, s17, s18, s16
    subs    x11, x11, #1
    b.ne    4b
5:  ldr     s17, [x5], #4
    fmul    s16, s16, s17
    str     s16, [x2], #4
    add     x0, x0, x8
    subs    x3, x3, #1
    b.ne    1b
9:  ret
// i8mvf_job: x0 = core, x1 = w, x2 = act, x3 = out, x4 = rows, x5 = cols, x6 = rscale.
i8mvf_job:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    mov     x22, x5
    mov     x23, x6
    mov     x1, x0
    mov     x0, x4
    bl      smp_range
    sub     x3, x1, x0              // rows in this share
    cbz     x3, 2f
    add     x4, x22, #63
    and     x4, x4, #-64            // row stride
    madd    x19, x0, x4, x19        // w + lo * stride
    add     x2, x21, x0, lsl #2     // out + lo * 4
    add     x5, x23, x0, lsl #2     // rscale + lo * 4
    mov     x4, x22
    mov     x0, x19
    mov     x1, x20
    bl      int8_matvec_f32
2:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
