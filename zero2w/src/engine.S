// Generic transformer engine. Every dimension comes from model_state (filled by model_load
// from the file header and tensor table); nothing about a particular model is a constant
// here. The order of operations follows docs/model-notes.md and tools/ref_engine.py:
//
//   x = embedding[tok] (int8 row * row scale, or INT4 row * per-group scales)
//   per layer:  n = rmsnorm(x, attn_norm)
//               q, k, v = BitLinear(n)       (act_bits 8: int8 per-token activations and
//                                             ternary_matvec; act_bits 0: float activations
//                                             and ternary_matvec_f32)
//               RoPE (NEOX split halves, host table) on q and k
//               K, V -> int8 cache, one absmax scale per token and per kv head
//               attention over 0..pos: score = (q . k_int8) / k_scale / sqrt(head_dim),
//               softmax, out = sum p_t * v_int8 / v_scale. GQA: head h uses kv head
//               h / (n_heads / n_kv_heads); MHA when equal.
//               sub-LN (flag) before o; x += o(...)
//               n = rmsnorm(x, ffn_norm); h = silu(gate(n)) * up(n) (gated) or silu(up(n))
//               sub-LN (flag) before down; x += down(h)
//   logits = head (int8 rows times row scale, or INT4 rows with per-group scales via
//            dot_f32_i4; tied = embedding) . rmsnorm(x, final_norm).
//   The embedding and head tensors are TT_INT8 or TT_INT4 (checked in engine_init).
//
// Memory: engine_init carves everything from the heap, which starts at the first 2MB block
// above the model (heap_start from mmu.S, or above the model's real end when a model is
// loaded higher), up to RAM_END. Bump allocation, 64-byte aligned, nothing else allocates.
// If the int8 KV cache for the header ctx_len does not fit, the engine context is clamped
// to what fits and "ENGINE ctx clamped" is printed.
//
// API
//   engine_init(x0 = model_state) -> w0 0 ok, 1 unusable model (dims/tensors/rope table),
//                                       2 out of memory. Needs a loaded model.
//   engine_reset()   position and sampler state to 0, engine not ready (model_unload
//                    calls it). Clobbers x3-x5 only.
//   engine_forward(w0 = token, w1 = pos) -> x0 = logits (vocab floats), 0 on error
//                    (not ready, pos >= ctx, token >= vocab). Sets model_state.S_POS.
//   engine_argmax()  -> x0 = greedy token (first maximum, ties to the lowest id)
//   engine_debug(w0) bit0: print x statistics after layer 0, bit1: after every layer
//   engine_info()    -> x0 = engine_state (read-only use: E_* below)
//
// Build-time mutation hooks for tests/run-llmtests.sh (never set in normal builds):
//   -DENGINE_MUTATE=1 RoPE pairs (2i, 2i+1) instead of (i, i + hd/2)
//   -DENGINE_MUTATE=2 drop the attention residual (x = o(...) instead of x += o(...))
//   -DENGINE_MUTATE=3 INT4 embedding lookup reads its group scales shifted by one group
#include "model.inc"
.equ E_READY,   0
.equ E_L,       8
.equ E_H,       16
.equ E_F,       24
.equ E_NH,      32
.equ E_NKV,     40
.equ E_HD,      48
.equ E_V,       56
.equ E_CTX,     64              // engine context (header ctx_len, or clamped)
.equ E_QD,      72              // n_heads * head_dim
.equ E_KVD,     80              // n_kv_heads * head_dim
.equ E_FLAGS,   88
.equ E_ACTB,    96
.equ E_EPS,     104             // f32
.equ E_SQRTHD,  108             // f32 sqrt(head_dim)
.equ E_LTAB,    112             // [n_layers][16] tensor entry pointers, by role
.equ E_X,       120
.equ E_XB,      128
.equ E_Q,       136
.equ E_K,       144
.equ E_VB,      152
.equ E_ATT,     160
.equ E_HB,      168
.equ E_HB2,     176
.equ E_TMP,     184
.equ E_XQ,      192
.equ E_SC,      200
.equ E_LOG,     208
.equ E_KQ,      216             // int8 K [n_layers][ctx][kv_dim]
.equ E_VQ,      224             // int8 V [n_layers][ctx][kv_dim]
.equ E_KS,      232             // f32 K scales [n_layers][ctx][n_kv_heads]
.equ E_VS,      240             // f32 V scales
.equ E_HBASE,   248
.equ E_HEND,    256
.equ E_COS,     264
.equ E_SIN,     272
.equ E_EMB,     280
.equ E_HEAD,    288
.equ E_FNORM,   296
.equ E_GRP,     304
.equ E_DBG,     312
.equ E_MBASE,   320
.equ E_ASC,     328             // f32 activation scale of the last prep_act
.equ E_AIN,     336             // float activation pointer (act_bits 0)
.equ E_HCTX,    344             // header ctx_len
.equ E_SYM,     352             // dims by symbol: 1, H, QD, KVD, F, V
.equ E_KVSZ,    400
.equ E_TOKW,    408             // tokenizer work area (TOK_WORK bytes)
.equ E_EMB4,    448             // 1 when the embedding is INT4 (else INT8)
.equ E_HEAD4,   456             // 1 when the head is INT4
.equ E_ATB,     464             // 1: attention runs 4 heads of one kv head together (attn4)
.equ E_IHEAD,   472             // 1: integer head (act_bits 8 and no FLAG_HEADF)
.equ E_PFR,     480             // bytes from E_X to the end of E_XQ (one token's buffers)
.equ E_PF,      488             // 3 more copies of them for engine_prefill4 (0: act_bits 0, none)
.equ E_SKIPH,   496             // 1: engine_forward skips the final norm and head (prompt tokens)
.equ E_SIZE,    512
.global engine_init
.global engine_reset
.global engine_forward
.global engine_prefill4
.global engine_argmax
.global engine_debug
.global engine_info
.section .text
// Data pointer of tensor entry xe: xd = model base + offset. xt is a temp.
.macro TDATA xd, xe, xt
    ldr     \xd, [\xe, #T_OFF]
    ldr     \xt, [x19, #E_MBASE]
    add     \xd, \xd, \xt
.endm
// Bump allocation of x0 bytes at x21 into engine_state field \off (x20 = engine_state).
.macro ALLOC off
    str     x21, [x20, #\off]
    add     x21, x21, x0
    add     x21, x21, #63
    and     x21, x21, #-64
.endm
engine_info:
    ldr     x0, =engine_state
    ret
engine_debug:
    ldr     x1, =engine_state
    str     x0, [x1, #E_DBG]
    ret
engine_reset:
    ldr     x3, =model_state
    str     xzr, [x3, #S_POS]
    str     xzr, [x3, #S_RNG]
    ldr     x3, =engine_state
    mov     x4, #(E_SIZE / 16)
1:  stp     xzr, xzr, [x3], #16
    subs    x4, x4, #1
    b.ne    1b
    ret
engine_argmax:
    ldr     x2, =engine_state
    ldr     x0, [x2, #E_LOG]
    ldr     x1, [x2, #E_V]
    b       argmax_f32
// chk(x8 = entry, w1 = type, x2 = row symbol, x3 = col symbol) -> w0 0 ok / 1 bad.
// Checks type, shape, row stride and that the data covers rows * stride. Uses x20.
chk:
    ldr     w4, [x8, #T_TYPE]
    cmp     w4, w1
    b.ne    8f
    add     x6, x20, #E_SYM
    ldr     x2, [x6, x2, lsl #3]
    ldr     x3, [x6, x3, lsl #3]
    ldr     w4, [x8, #T_ROWS]
    cmp     x4, x2
    b.ne    8f
    ldr     w5, [x8, #T_COLS]
    cmp     x5, x3
    b.ne    8f
    ldr     x7, [x8, #T_BYTES]
    ldr     w6, [x8, #T_STRIDE]
    cmp     w1, #TT_TERN2
    b.ne    2f
    lsr     x2, x5, #4
    add     x2, x2, #3
    lsr     x2, x2, #2
    lsl     x2, x2, #4
    add     x2, x2, #63
    and     x2, x2, #-64
    cmp     x6, x2
    b.ne    8f
    b       3f
2:  cmp     w1, #TT_INT4
    b.ne    5f
    add     x2, x5, #1              // INT4: stride >= ceil(cols/2), multiple of 64,
    lsr     x2, x2, #1              // group a nonzero multiple of 16, scale table present
    cmp     x6, x2
    b.lo    8f
    tst     x6, #63
    b.ne    8f
    ldr     w2, [x8, #T_GROUP]
    cbz     w2, 8f
    tst     w2, #15
    b.ne    8f
    ldr     x2, [x8, #T_RSCALE]
    cbz     x2, 8f
    b       3f
5:  cmp     w1, #TT_INT8
    b.ne    4f
    cmp     x6, x5
    b.lo    8f
    ldr     x2, [x8, #T_RSCALE]
    cbz     x2, 8f
3:  mul     x4, x4, x6
    cmp     x7, x4
    b.lo    8f
    mov     w0, #0
    ret
4:  lsl     x5, x5, #2              // F32 vector
    cmp     x7, x5
    b.lo    8f
    mov     w0, #0
    ret
8:  mov     w0, #1
    ret
engine_init:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    bl      engine_reset
    ldr     x20, =engine_state
    ldr     w0, [x19, #S_LOADED]
    cbz     w0, 91f
    ldr     w0, [x19, #S_LAYERS]
    str     x0, [x20, #E_L]
    ldr     w0, [x19, #S_HIDDEN]
    str     x0, [x20, #E_H]
    ldr     w0, [x19, #S_FFN]
    str     x0, [x20, #E_F]
    ldr     w0, [x19, #S_HEADS]
    str     x0, [x20, #E_NH]
    ldr     w0, [x19, #S_KVHEADS]
    str     x0, [x20, #E_NKV]
    ldr     w0, [x19, #S_HEADDIM]
    str     x0, [x20, #E_HD]
    ldr     w0, [x19, #S_VOCAB]
    str     x0, [x20, #E_V]
    ldr     w0, [x19, #S_CTX]
    str     x0, [x20, #E_HCTX]
    ldr     w0, [x19, #S_FLAGS]
    str     x0, [x20, #E_FLAGS]
    ldr     w0, [x19, #S_ACTBITS]
    str     x0, [x20, #E_ACTB]
    str     xzr, [x20, #E_IHEAD]
    cmp     w0, #8
    b.eq    2f
    cbnz    w0, 91f
    b       1f
2:  ldr     w1, [x19, #S_FLAGS]
    tbnz    w1, #6, 1f              // FLAG_HEADF (64): int8 activations, float head
    mov     x1, #1
    str     x1, [x20, #E_IHEAD]
1:  ldr     w0, [x19, #S_EPS]
    str     w0, [x20, #E_EPS]
    ldr     x0, [x19, #S_BASE]
    str     x0, [x20, #E_MBASE]
    ldr     x1, [x20, #E_NH]
    ldr     x2, [x20, #E_NKV]
    ldr     x3, [x20, #E_HD]
    mul     x4, x1, x3
    str     x4, [x20, #E_QD]
    mul     x5, x2, x3
    str     x5, [x20, #E_KVD]
    udiv    x6, x1, x2
    str     x6, [x20, #E_GRP]
    ucvtf   s0, x3
    fsqrt   s0, s0
    str     s0, [x20, #E_SQRTHD]
    ldr     x0, [x20, #E_H]
    ldr     x1, [x20, #E_F]
    orr     x2, x0, x1
    orr     x2, x2, x4
    tst     x2, #15                 // hidden, ffn and q dim must be multiples of 16
    b.ne    91f
    mov     x2, #1
    str     x2, [x20, #E_SYM]
    str     x0, [x20, #E_SYM + 8]
    str     x4, [x20, #E_SYM + 16]
    str     x5, [x20, #E_SYM + 24]
    str     x1, [x20, #E_SYM + 32]
    ldr     x0, [x20, #E_V]
    str     x0, [x20, #E_SYM + 40]
    // Global tensors.
    ldr     x8, [x19, #S_EMBD]
    cbz     x8, 91f
    ldr     w1, [x8, #T_TYPE]
    cmp     w1, #TT_INT4
    mov     w2, #TT_INT8
    csel    w1, w1, w2, eq          // INT4 or INT8; chk rejects anything else
    cset    x24, eq
    str     x24, [x20, #E_EMB4]
    mov     x2, #5
    mov     x3, #1
    bl      chk
    cbnz    w0, 91f
    str     x8, [x20, #E_EMB]
    str     x24, [x20, #E_HEAD4]    // tied: head = embedding
    ldr     x0, [x20, #E_FLAGS]
    tbnz    x0, #0, 2f              // tied: head = embedding
    ldr     x8, [x19, #S_OUT]
    cbz     x8, 91f
    ldr     w1, [x8, #T_TYPE]
    cmp     w1, #TT_INT4
    mov     w2, #TT_INT8
    csel    w1, w1, w2, eq
    cset    x24, eq
    str     x24, [x20, #E_HEAD4]
    mov     x2, #5
    mov     x3, #1
    bl      chk
    cbnz    w0, 91f
2:  str     x8, [x20, #E_HEAD]
    ldr     x8, [x19, #S_FNORM]
    cbz     x8, 91f
    mov     w1, #TT_F32
    mov     x2, #0
    mov     x3, #1
    bl      chk
    cbnz    w0, 91f
    str     x8, [x20, #E_FNORM]
    // RoPE table: cos block then sin block, each [ctx_len][head_dim/2] f32.
    ldr     x0, [x19, #S_ROPE]
    cbz     x0, 91f
    ldr     x1, [x19, #S_ROPESZ]
    ldr     x2, [x20, #E_HCTX]
    ldr     x3, [x20, #E_HD]
    mul     x2, x2, x3
    lsl     x4, x2, #2
    cmp     x1, x4
    b.lo    91f
    str     x0, [x20, #E_COS]
    add     x0, x0, x2, lsl #1
    str     x0, [x20, #E_SIN]
    // Heap base: heap_start, or above the model if it was loaded higher.
    ldr     x0, =heap_start
    ldr     x21, [x0]
    ldr     x1, [x19, #S_BASE]
    ldr     x2, [x19, #S_SIZE]
    add     x1, x1, x2
    ldr     x2, =0x1FFFFF
    add     x1, x1, x2
    bic     x1, x1, x2
    cmp     x1, x21
    csel    x21, x1, x21, hi
    str     x21, [x20, #E_HBASE]
    // Per-layer tensor pointers.
    ldr     x0, [x20, #E_L]
    lsl     x0, x0, #7
    mov     x22, x0
    ALLOC   E_LTAB
    ldr     x1, =RAM_END
    cmp     x21, x1
    b.hs    92f
    ldr     x0, [x20, #E_LTAB]
3:  stp     xzr, xzr, [x0], #16
    subs    x22, x22, #16
    b.ne    3b
    ldr     w5, [x19, #S_NTENSORS]
    ldr     x6, [x19, #S_TABLE]
    ldr     x7, [x20, #E_LTAB]
    ldr     x9, [x20, #E_L]
4:  ldr     w0, [x6, #T_ID]
    lsr     w1, w0, #8
    and     w2, w0, #0xFF
    cmp     x1, x9
    b.hs    5f
    cmp     w2, #R_ANORM
    b.lo    5f
    cmp     w2, #R_FSUBNORM
    b.hi    5f
    add     x3, x2, x1, lsl #4
    str     x6, [x7, x3, lsl #3]
5:  add     x6, x6, #T_SIZE_ENT
    subs    w5, w5, #1
    b.ne    4b
    // Check every layer tensor the flags require.
    mov     x22, #0                 // layer
6:  adr     x23, req_tab
    adr     x24, req_end
7:  cmp     x23, x24
    b.hs    9f
    ldrb    w25, [x23]              // role
    ldrb    w1, [x23, #1]           // type
    ldrb    w2, [x23, #2]           // row symbol
    ldrb    w3, [x23, #3]           // col symbol
    ldrb    w4, [x23, #4]           // flag mask needed (0 = always)
    add     x23, x23, #5
    cbz     w4, 8f
    ldr     x0, [x20, #E_FLAGS]
    tst     x0, x4
    b.eq    7b
8:  ldr     x0, [x20, #E_LTAB]
    add     x5, x25, x22, lsl #4
    ldr     x8, [x0, x5, lsl #3]
    cbz     x8, 91f
    bl      chk
    cbnz    w0, 91f
    b       7b
9:  add     x22, x22, #1
    ldr     x0, [x20, #E_L]
    cmp     x22, x0
    b.lo    6b
    // Activation scratch.
    ldr     x22, [x20, #E_H]
    ldr     x0, [x20, #E_QD]
    cmp     x0, x22
    csel    x22, x0, x22, hi
    ldr     x0, [x20, #E_F]
    cmp     x0, x22
    csel    x22, x0, x22, hi        // x22 = max(hidden, q dim, ffn)
    ldr     x0, [x20, #E_H]
    lsl     x0, x0, #2
    ALLOC   E_X
    ldr     x0, [x20, #E_H]
    lsl     x0, x0, #2
    ALLOC   E_TMP
    lsl     x0, x22, #2
    ALLOC   E_XB
    ldr     x0, [x20, #E_QD]
    lsl     x0, x0, #2
    ALLOC   E_Q
    ldr     x0, [x20, #E_QD]
    lsl     x0, x0, #2
    ALLOC   E_ATT
    ldr     x0, [x20, #E_KVD]
    lsl     x0, x0, #2
    ALLOC   E_K
    ldr     x0, [x20, #E_KVD]
    lsl     x0, x0, #2
    ALLOC   E_VB
    ldr     x0, [x20, #E_F]
    lsl     x0, x0, #2
    ALLOC   E_HB
    ldr     x0, [x20, #E_F]
    lsl     x0, x0, #2
    ALLOC   E_HB2
    mov     x0, x22
    ALLOC   E_XQ
    // engine_prefill4: three more copies of E_X..E_XQ right behind them (token slots 1-3), only
    // for int8-activation models (the batched kernel is the integer one).
    ldr     x0, [x20, #E_X]
    sub     x1, x21, x0
    str     x1, [x20, #E_PFR]
    str     xzr, [x20, #E_PF]
    ldr     x2, [x20, #E_ACTB]
    cbz     x2, 14f
    add     x0, x1, x1, lsl #1
    ALLOC   E_PF
14:
    ldr     x0, [x20, #E_HCTX]
    lsl     x0, x0, #2
    add     x0, x0, #63
    and     x0, x0, #-64
    // attention scores: one ctx-float buffer per core; with E_ATB (heads per kv head >= 4 and
    // head_dim % 16 == 0) eight per core: four heads' scores and their interleaved weights.
    ldr     x1, [x20, #E_GRP]
    ldr     x2, [x20, #E_HD]
    mov     x3, #0
    cmp     x1, #4
    b.lo    11f
    tst     x2, #15
    b.ne    11f
    mov     x3, #1
11: str     x3, [x20, #E_ATB]
    lsl     x0, x0, #2
    lsl     x0, x0, x3
    lsl     x0, x0, x3
    lsl     x0, x0, x3
    ALLOC   E_SC
    ldr     x0, [x20, #E_V]
    lsl     x0, x0, #2
    ALLOC   E_LOG
    ldr     x0, =TOK_WORK
    ALLOC   E_TOKW
    // KV cache: per token n_layers * (2 * kv_dim bytes + 2 * n_kv_heads * 4 bytes).
    ldr     x0, =RAM_END
    cmp     x21, x0
    b.hs    92f
    sub     x1, x0, x21
    subs    x1, x1, #256            // alignment slack for the four arrays
    b.ls    92f
    ldr     x2, [x20, #E_KVD]
    ldr     x3, [x20, #E_NKV]
    lsl     x2, x2, #1
    add     x2, x2, x3, lsl #3
    ldr     x3, [x20, #E_L]
    mul     x2, x2, x3
    udiv    x3, x1, x2
    ldr     x4, [x20, #E_HCTX]
    cmp     x3, x4
    csel    x24, x3, x4, lo         // engine ctx
    cbz     x24, 92f
    str     x24, [x20, #E_CTX]
    b.hs    10f
    adr     x0, m_clamp
    bl      uart_puts
10: mov     x23, x21                // KV start
    ldr     x1, [x20, #E_L]
    mul     x25, x1, x24            // n_layers * ctx
    ldr     x0, [x20, #E_KVD]
    mul     x0, x0, x25
    ALLOC   E_KQ
    ldr     x0, [x20, #E_KVD]
    mul     x0, x0, x25
    ALLOC   E_VQ
    ldr     x0, [x20, #E_NKV]
    mul     x0, x0, x25
    lsl     x0, x0, #2
    ALLOC   E_KS
    ldr     x0, [x20, #E_NKV]
    mul     x0, x0, x25
    lsl     x0, x0, #2
    ALLOC   E_VS
    ldr     x0, =RAM_END
    cmp     x21, x0
    b.hi    92f
    str     x21, [x20, #E_HEND]
    sub     x0, x21, x23
    str     x0, [x20, #E_KVSZ]
    str     x23, [x19, #S_KV]
    str     x0, [x19, #S_KVSZ]
    ldr     x1, [x20, #E_TOKW]
    str     x1, [x19, #S_TOKW]
    ldr     x1, =TOK_WORK
    str     x1, [x19, #S_TOKWSZ]
    ldr     x1, [x20, #E_HBASE]
    str     x1, [x19, #S_SCRATCH]
    sub     x0, x23, x1
    str     x0, [x19, #S_SCRATCHSZ]
    mov     x0, #1
    str     x0, [x20, #E_READY]
    mov     w0, #0
    b       99f
91: bl      engine_reset
    mov     w0, #1
    b       99f
92: bl      engine_reset
    mov     w0, #2
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// prep_act(x0 = float input, x1 = n): act_bits 8 quantises into E_XQ and keeps the scale,
// act_bits 0 keeps the float pointer. x19 = engine_state.
prep_act:
    ldr     x2, [x19, #E_ACTB]
    cbnz    x2, 1f
    str     x0, [x19, #E_AIN]
    ret
1:  stp     x29, x30, [sp, #-16]!
    mov     x2, x1
    ldr     x1, [x19, #E_XQ]
    bl      quantize_act
    str     s0, [x19, #E_ASC]
    ldp     x29, x30, [sp], #16
    ret
// Profile (printed by /time in chat.S): eng_prof holds cntvct_el0 ticks summed since the last
// engine_prof_reset: [0] whole engine_forward calls, [1] ternary matvecs (bitlin, all cores),
// [2] attention (attn_job), [3] head (head_job), [4] forward calls, [6] scratch for bitlin.
// Core 0 only; each probe is an isb + mrs, about 220 per token.
.macro PROF_T reg
    isb
    mrs     \reg, cntvct_el0
.endm
.macro PROF_ADD start, slot          // eng_prof[slot] += now - start. Clobbers x9-x11.
    isb
    mrs     x9, cntvct_el0
    sub     x9, x9, \start
    ldr     x10, =eng_prof
    ldr     x11, [x10, #(\slot * 8)]
    add     x11, x11, x9
    str     x11, [x10, #(\slot * 8)]
.endm
.global engine_prof_reset
.global eng_prof
engine_prof_reset:
    ldr     x0, =eng_prof
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    stp     xzr, xzr, [x0, #32]
    ret
// bitlin(x0 = ternary tensor entry, x1 = float out): out = W . act (from prep_act) * scale.
bitlin:
    stp     x29, x30, [sp, #-16]!
    PROF_T  x9
    ldr     x10, =eng_prof
    str     x9, [x10, #48]
    ldr     w4, [x0, #T_ROWS]
    ldr     w5, [x0, #T_COLS]
    lsr     x5, x5, #4
    ldr     w6, [x0, #T_SCALE]      // f32 weight scale (bits)
    mov     x3, x1
    ldr     x7, [x0, #T_OFF]
    ldr     x8, [x19, #E_MBASE]
    add     x1, x7, x8
    ldr     x9, [x19, #E_ACTB]
    cbz     x9, 1f
    ldr     x2, [x19, #E_XQ]
    ldr     w9, [x19, #E_ASC]
    orr     x6, x6, x9, lsl #32
    adr     x0, tmv_job
    b       2f
1:  ldr     x2, [x19, #E_AIN]
    adr     x0, tmvf_job
2:  bl      smp_run
    ldr     x10, =eng_prof
    ldr     x12, [x10, #48]
    PROF_ADD x12, 1
    ldp     x29, x30, [sp], #16
    ret
// zero_f32(x0 = ptr, x1 = n floats)
zero_f32:
    cbz     x1, 2f
1:  str     wzr, [x0], #4
    subs    x1, x1, #1
    b.ne    1b
2:  ret
// rope(x0 = vector of heads, x1 = n heads) at position x20, in place.
rope:
    ldr     x2, [x19, #E_HD]
    lsr     x3, x2, #1              // head_dim / 2
    ldr     x4, [x19, #E_COS]
    ldr     x5, [x19, #E_SIN]
    mul     x6, x20, x3
    add     x4, x4, x6, lsl #2
    add     x5, x5, x6, lsl #2
1:  mov     x7, #0
2:
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 1
    add     x8, x0, x7, lsl #3      // mutation: adjacent pairs
    add     x9, x8, #4
#else
    add     x8, x0, x7, lsl #2
    add     x9, x8, x3, lsl #2
#endif
    ldr     s0, [x8]
    ldr     s1, [x9]
    ldr     s2, [x4, x7, lsl #2]
    ldr     s3, [x5, x7, lsl #2]
    fmul    s4, s0, s2
    fmul    s5, s1, s3
    fsub    s4, s4, s5              // a1*cos - a2*sin
    fmul    s6, s1, s2
    fmul    s7, s0, s3
    fadd    s6, s6, s7              // a2*cos + a1*sin
    str     s4, [x8]
    str     s6, [x9]
    add     x7, x7, #1
    cmp     x7, x3
    b.lo    2b
    add     x0, x0, x2, lsl #2
    subs    x1, x1, #1
    b.ne    1b
    ret
// norm(x0 = in, x1 = F32 norm entry, x2 = out, x3 = n)
norm:
    ldr     x4, [x1, #T_OFF]
    ldr     x5, [x19, #E_MBASE]
    add     x1, x4, x5
    ldr     s0, [x19, #E_EPS]
    b       rmsnorm
// kv_store(x0 = float K or V of all kv heads, x1 = int8 cache base, x2 = scale base):
// quantises each kv head of token row x25 (= layer * ctx + pos).
kv_store:
    stp     x29, x30, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x21, x0
    ldr     x3, [x19, #E_KVD]
    madd    x22, x25, x3, x1        // int8 row
    ldr     x3, [x19, #E_NKV]
    mul     x3, x25, x3
    add     x23, x2, x3, lsl #2     // scale row
    ldr     x24, [x19, #E_NKV]
1:  mov     x0, x21
    mov     x1, x22
    ldr     x2, [x19, #E_HD]
    bl      quantize_act
    str     s0, [x23], #4
    ldr     x2, [x19, #E_HD]
    add     x21, x21, x2, lsl #2
    add     x22, x22, x2
    subs    x24, x24, #1
    b.ne    1b
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// pr_stat(x0 = layer): "LLM l=<layer> p=<pos> sum=<f32 hex> ss=<f32 hex>" for x.
pr_stat:
    stp     x29, x30, [sp, #-32]!
    stp     x21, x22, [sp, #16]
    mov     x21, x0
    adr     x0, m_l
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    adr     x0, m_p
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_dec
    adr     x0, m_sum
    bl      uart_puts
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_H]
    movi    d0, #0
1:  ldr     s1, [x0], #4
    fadd    s0, s0, s1
    subs    x1, x1, #1
    b.ne    1b
    fmov    w0, s0
    bl      uart_put_hex32
    adr     x0, m_ss
    bl      uart_puts
    ldr     x0, [x19, #E_X]
    mov     x1, x0
    ldr     x2, [x19, #E_H]
    bl      dot_f32
    fmov    w0, s0
    bl      uart_put_hex32
    adr     x0, m_nl
    bl      uart_puts
    ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
engine_forward:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x19, =engine_state
    uxtw    x21, w0                 // token (32-bit id from the caller)
    uxtw    x20, w1                 // pos
    ldr     x0, [x19, #E_READY]
    cbz     x0, 90f
    ldr     x1, [x19, #E_CTX]
    cmp     x20, x1
    b.hs    90f
    ldr     x1, [x19, #E_V]
    cmp     x21, x1
    b.hs    90f
    PROF_T  x26                     // profile: whole forward
    mov     x0, x21
    bl      eng_embed               // x = embedding row of the token
    mov     x21, #0                 // layer
20: ldr     x22, [x19, #E_LTAB]
    add     x22, x22, x21, lsl #7   // this layer's 16 entry pointers
    // Attention block.
    ldr     x0, [x19, #E_X]
    ldr     x1, [x22, #(R_ANORM * 8)]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_H]
    bl      prep_act
    ldr     x0, [x22, #(R_Q * 8)]
    ldr     x1, [x19, #E_Q]
    bl      bitlin
    ldr     x0, [x22, #(R_K * 8)]
    ldr     x1, [x19, #E_K]
    bl      bitlin
    ldr     x0, [x22, #(R_V * 8)]
    ldr     x1, [x19, #E_VB]
    bl      bitlin
    ldr     x0, [x19, #E_Q]
    ldr     x1, [x19, #E_NH]
    bl      rope
    ldr     x0, [x19, #E_K]
    ldr     x1, [x19, #E_NKV]
    bl      rope
    ldr     x0, [x19, #E_CTX]
    madd    x25, x21, x0, x20       // KV row = layer * ctx + pos
    ldr     x0, [x19, #E_K]
    ldr     x1, [x19, #E_KQ]
    ldr     x2, [x19, #E_KS]
    bl      kv_store
    ldr     x0, [x19, #E_VB]
    ldr     x1, [x19, #E_VQ]
    ldr     x2, [x19, #E_VS]
    bl      kv_store
    PROF_T  x27
    adr     x0, attn_job
    mov     x1, x21
    mov     x2, x20
    bl      smp_run
    PROF_ADD x27, 2
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 33f             // sub-LN before o
    ldr     x0, [x19, #E_ATT]
    ldr     x1, [x22, #(R_ASUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_QD]
    bl      norm
33: ldr     x0, [x19, #E_ATT]
    ldr     x1, [x19, #E_QD]
    bl      prep_act
    ldr     x0, [x22, #(R_O * 8)]
    ldr     x1, [x19, #E_TMP]
    bl      bitlin
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 2
    ldr     x0, [x19, #E_X]         // mutation: no residual
    bl      zero_f32_h
#endif
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_TMP]
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    // MLP block.
    ldr     x0, [x19, #E_X]
    ldr     x1, [x22, #(R_FFNNORM * 8)]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_H]
    bl      prep_act
    ldr     x0, [x22, #(R_UP * 8)]
    ldr     x1, [x19, #E_HB2]
    bl      bitlin
    ldr     x23, [x19, #E_HB2]      // silu source: up, or gate when gated
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 40f
    ldr     x0, [x22, #(R_GATE * 8)]
    ldr     x1, [x19, #E_HB]
    bl      bitlin
    ldr     x23, [x19, #E_HB]
40: adr     x0, silu_job            // HB = silu(src), times up (HB2) when gated; four cores
    mov     x1, x23
    ldr     x2, [x19, #E_HB]
    mov     x3, #0
    ldr     x4, [x19, #E_FLAGS]
    tbz     x4, #2, 41f
    ldr     x3, [x19, #E_HB2]
41: ldr     x4, [x19, #E_F]
    bl      smp_run
42: ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 43f             // sub-LN before down
    ldr     x0, [x19, #E_HB]
    ldr     x1, [x22, #(R_FSUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_F]
    bl      norm
43: ldr     x0, [x19, #E_HB]
    ldr     x1, [x19, #E_F]
    bl      prep_act
    ldr     x0, [x22, #(R_DOWN * 8)]
    ldr     x1, [x19, #E_TMP]
    bl      bitlin
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_TMP]
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    ldr     x0, [x19, #E_DBG]
    tbnz    x0, #1, 44f
    tbz     x0, #0, 45f
    cbnz    x21, 45f
44: mov     x0, x21
    bl      pr_stat
45: add     x21, x21, #1
    ldr     x0, [x19, #E_L]
    cmp     x21, x0
    b.lo    20b
    // Final norm and head (skipped for prompt tokens whose logits are not used: E_SKIPH).
    ldr     x0, [x19, #E_SKIPH]
    cbnz    x0, 47f
    bl      eng_head
47: PROF_ADD x26, 0
    ldr     x10, =eng_prof
    ldr     x11, [x10, #32]
    add     x11, x11, #1
    str     x11, [x10, #32]
    ldr     x0, =model_state
    add     x1, x20, #1
    str     x1, [x0, #S_POS]
    ldr     x0, [x19, #E_LOG]
    b       99f
// engine_prefill4(x0 = 4 u32 tokens, x1 = pos0, x2 = 1 if the logits of the last token are
// wanted) -> x0 = logits (E_LOG), 1 when not wanted, 0 when it cannot run (then the caller uses
// engine_forward): needs an int8-activation model (E_PF), no debug output, pos0 + 4 <= ctx.
// The same as engine_forward on the four tokens at pos0..pos0+3 one after another, bit for bit:
// each token has its own buffers (slot b = E_X..E_XQ + b * E_PFR; slot 0 the normal ones), every
// per-token step runs as in engine_forward on the current slot (norm, quantize, RoPE, KV store,
// attention at its own position, silu, residuals), and each ternary projection runs once for all
// four (bitlin4: tmv4_job, weights decoded once). K/V of all four tokens of a layer are stored
// before their attention; each token only reads positions up to its own. The head runs only for
// the last token (when wanted).
engine_prefill4:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x19, =engine_state
    mov     x24, x0
    uxtw    x23, w1                 // pos0
    mov     x27, x2
    ldr     x0, [x19, #E_READY]
    cbz     x0, 190f
    ldr     x0, [x19, #E_PF]
    cbz     x0, 190f
    ldr     x0, [x19, #E_DBG]
    cbnz    x0, 190f
    add     x0, x23, #4
    ldr     x1, [x19, #E_CTX]
    cmp     x0, x1
    b.hi    190f
    ldr     x1, [x19, #E_V]
    mov     x2, #0
2:  ldr     w0, [x24, x2, lsl #2]
    cmp     x0, x1
    b.hs    190f
    add     x2, x2, #1
    cmp     x2, #4
    b.lo    2b
    PROF_T  x26
    ldr     x2, =pf_orig            // slot 0 = the normal buffers
    ldr     x3, [x19, #E_X]
    str     x3, [x2, #0]
    ldr     x3, [x19, #E_TMP]
    str     x3, [x2, #8]
    ldr     x3, [x19, #E_XB]
    str     x3, [x2, #16]
    ldr     x3, [x19, #E_Q]
    str     x3, [x2, #24]
    ldr     x3, [x19, #E_ATT]
    str     x3, [x2, #32]
    ldr     x3, [x19, #E_K]
    str     x3, [x2, #40]
    ldr     x3, [x19, #E_VB]
    str     x3, [x2, #48]
    ldr     x3, [x19, #E_HB]
    str     x3, [x2, #56]
    ldr     x3, [x19, #E_HB2]
    str     x3, [x2, #64]
    ldr     x3, [x19, #E_XQ]
    str     x3, [x2, #72]
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    ldr     w0, [x24, x28, lsl #2]
    bl      eng_embed
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    mov     x21, #0                 // layer
20: ldr     x22, [x19, #E_LTAB]
    add     x22, x22, x21, lsl #7
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    ldr     x0, [x19, #E_X]
    ldr     x1, [x22, #(R_ANORM * 8)]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_H]
    bl      prep_act
    ldr     x0, =pf_asc
    ldr     w1, [x19, #E_ASC]
    str     w1, [x0, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    ldr     x0, [x22, #(R_Q * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #24]
    bl      bitlin4
    ldr     x0, [x22, #(R_K * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #40]
    bl      bitlin4
    ldr     x0, [x22, #(R_V * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #48]
    bl      bitlin4
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    add     x20, x23, x28
    ldr     x0, [x19, #E_Q]
    ldr     x1, [x19, #E_NH]
    bl      rope
    ldr     x0, [x19, #E_K]
    ldr     x1, [x19, #E_NKV]
    bl      rope
    ldr     x0, [x19, #E_CTX]
    madd    x25, x21, x0, x20
    ldr     x0, [x19, #E_K]
    ldr     x1, [x19, #E_KQ]
    ldr     x2, [x19, #E_KS]
    bl      kv_store
    ldr     x0, [x19, #E_VB]
    ldr     x1, [x19, #E_VQ]
    ldr     x2, [x19, #E_VS]
    bl      kv_store
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    add     x20, x23, x28
    PROF_T  x0
    str     x0, [sp, #96]
    adr     x0, attn_job
    mov     x1, x21
    mov     x2, x20
    bl      smp_run
    ldr     x12, [sp, #96]
    PROF_ADD x12, 2
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 3f
    ldr     x0, [x19, #E_ATT]
    ldr     x1, [x22, #(R_ASUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_QD]
    bl      norm
3:
    ldr     x0, [x19, #E_ATT]
    ldr     x1, [x19, #E_QD]
    bl      prep_act
    ldr     x0, =pf_asc
    ldr     w1, [x19, #E_ASC]
    str     w1, [x0, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    ldr     x0, [x22, #(R_O * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #8]
    bl      bitlin4
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 2
    ldr     x0, [x19, #E_X]         // mutation: no residual
    bl      zero_f32_h
#endif
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_TMP]
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    ldr     x0, [x19, #E_X]
    ldr     x1, [x22, #(R_FFNNORM * 8)]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_H]
    bl      prep_act
    ldr     x0, =pf_asc
    ldr     w1, [x19, #E_ASC]
    str     w1, [x0, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    ldr     x0, [x22, #(R_UP * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #64]
    bl      bitlin4
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 21f
    ldr     x0, [x22, #(R_GATE * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #56]
    bl      bitlin4
21:
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    ldr     x1, [x19, #E_HB2]       // silu source: up, or gate when gated
    mov     x3, #0
    ldr     x4, [x19, #E_FLAGS]
    tbz     x4, #2, 4f
    ldr     x1, [x19, #E_HB]
    ldr     x3, [x19, #E_HB2]
4:  adr     x0, silu_job
    ldr     x2, [x19, #E_HB]
    ldr     x4, [x19, #E_F]
    bl      smp_run
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 5f
    ldr     x0, [x19, #E_HB]
    ldr     x1, [x22, #(R_FSUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_F]
    bl      norm
5:
    ldr     x0, [x19, #E_HB]
    ldr     x1, [x19, #E_F]
    bl      prep_act
    ldr     x0, =pf_asc
    ldr     w1, [x19, #E_ASC]
    str     w1, [x0, x28, lsl #2]
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    ldr     x0, [x22, #(R_DOWN * 8)]
    ldr     x1, =pf_orig
    ldr     x1, [x1, #8]
    bl      bitlin4
    mov     x28, #0
1:  mov     x0, x28
    bl      pf_slot
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_TMP]
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    add     x28, x28, #1
    cmp     x28, #4
    b.lo    1b
    add     x21, x21, #1
    ldr     x0, [x19, #E_L]
    cmp     x21, x0
    b.lo    20b
    mov     x0, #3
    bl      pf_slot
    cbz     x27, 22f
    bl      eng_head
22: mov     x0, #0
    bl      pf_slot                 // back to the normal buffers
    PROF_ADD x26, 0
    ldr     x10, =eng_prof
    ldr     x11, [x10, #32]
    add     x11, x11, #4
    str     x11, [x10, #32]
    ldr     x0, =model_state
    add     x1, x23, #4
    str     x1, [x0, #S_POS]
    mov     x0, #1
    cbz     x27, 199f
    ldr     x0, [x19, #E_LOG]
    b       199f
190: mov    x0, #0
199: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// pf_slot(x0 = b): point the engine_state buffer fields at token slot b. Clobbers x1-x3.
pf_slot:
    ldr     x1, [x19, #E_PFR]
    mul     x1, x1, x0
    ldr     x2, =pf_orig
    ldr     x3, [x2, #0]
    add     x3, x3, x1
    str     x3, [x19, #E_X]
    ldr     x3, [x2, #8]
    add     x3, x3, x1
    str     x3, [x19, #E_TMP]
    ldr     x3, [x2, #16]
    add     x3, x3, x1
    str     x3, [x19, #E_XB]
    ldr     x3, [x2, #24]
    add     x3, x3, x1
    str     x3, [x19, #E_Q]
    ldr     x3, [x2, #32]
    add     x3, x3, x1
    str     x3, [x19, #E_ATT]
    ldr     x3, [x2, #40]
    add     x3, x3, x1
    str     x3, [x19, #E_K]
    ldr     x3, [x2, #48]
    add     x3, x3, x1
    str     x3, [x19, #E_VB]
    ldr     x3, [x2, #56]
    add     x3, x3, x1
    str     x3, [x19, #E_HB]
    ldr     x3, [x2, #64]
    add     x3, x3, x1
    str     x3, [x19, #E_HB2]
    ldr     x3, [x2, #72]
    add     x3, x3, x1
    str     x3, [x19, #E_XQ]
    ret
// bitlin4(x0 = tensor entry, x1 = slot-0 output buffer): bitlin for the four prefill slots
// (activations at pf_orig E_XQ + b * E_PFR, scales pf_asc[b], outputs x1 + b * E_PFR).
bitlin4:
    stp     x29, x30, [sp, #-16]!
    PROF_T  x9
    ldr     x10, =eng_prof
    str     x9, [x10, #48]
    ldr     x12, =pf_mv
    ldr     x2, =pf_orig
    ldr     x3, [x2, #72]
    ldr     x4, [x19, #E_PFR]
    stp     x3, x4, [x12]           // act0, stride
    add     x5, x1, x4
    stp     x1, x5, [x12, #16]
    add     x6, x5, x4
    add     x7, x6, x4
    stp     x6, x7, [x12, #32]
    ldr     s0, [x0, #T_SCALE]      // wscale
    ldr     x2, =pf_asc
    mov     x3, #0
1:  ldr     s1, [x2, x3, lsl #2]
    fdiv    s2, s0, s1              // as ternary_matvec: wscale / ascale
    add     x4, x12, #48
    str     s2, [x4, x3, lsl #2]
    add     x3, x3, #1
    cmp     x3, #4
    b.lo    1b
    ldr     w2, [x0, #T_ROWS]
    ldr     w3, [x0, #T_COLS]
    lsr     x3, x3, #4
    ldr     x7, [x0, #T_OFF]
    ldr     x8, [x19, #E_MBASE]
    add     x1, x7, x8
    mov     x4, x12
    adr     x0, tmv4_job
    bl      smp_run
    ldr     x10, =eng_prof
    ldr     x12, [x10, #48]
    PROF_ADD x12, 1
    ldp     x29, x30, [sp], #16
    ret
// eng_embed(x0 = token): E_X = embedding row * row scale (INT8) or INT4 row * group scales.
// Uses x19; keeps x19-x28.
eng_embed:
    stp     x29, x30, [sp, #-32]!
    str     x21, [sp, #16]
    mov     x21, x0
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_H]
    bl      zero_f32
    ldr     x9, [x19, #E_EMB]
    TDATA   x1, x9, x10
    ldr     w2, [x9, #T_STRIDE]
    madd    x1, x21, x2, x1
    ldr     x3, [x9, #T_RSCALE]
    ldr     x4, [x19, #E_MBASE]
    add     x3, x3, x4
    ldr     x2, [x19, #E_EMB4]
    cbnz    x2, 12f
    ldr     s0, [x3, x21, lsl #2]
    ldr     x0, [x19, #E_X]
    ldr     x2, [x19, #E_H]
    bl      axpy_i8
    b       13f
12: ldr     w5, [x9, #T_GROUP]      // INT4: this row's scales start at row * ceil(H/group)
    ldr     x2, [x19, #E_H]
    add     x6, x2, x5
    sub     x6, x6, #1
    udiv    x6, x6, x5
    madd    x4, x21, x6, xzr
    add     x4, x3, x4, lsl #2
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 3
    add     x4, x4, #4              // mutant: scales shifted by one group
#endif
    mov     x3, x5
    fmov    s0, #1.0
    ldr     x0, [x19, #E_X]
    bl      axpy_i4
13: ldr     x21, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// eng_head: final norm of E_X into E_XB and the head into E_LOG (profile slot 3). Uses x19.
eng_head:
    stp     x29, x30, [sp, #-32]!
    str     x27, [sp, #16]
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_FNORM]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    PROF_T  x27
#ifndef HEAD_F32
    // Head input quantised once to int8 (quantize_act, per-token absmax), so head_job can use
    // integer dot products (int8 x int4 / int8 x int8). Only for act_bits 8 models (bitnet,
    // Falcon); float-activation models (TriLM) keep the float head, which their greedy matches
    // need (slow tier: TriLM 560M 5 -> 4, 830M 5 -> 3 with the integer head). -DHEAD_F32 keeps
    // the float head for every model.
    ldr     x0, [x19, #E_IHEAD]
    cbz     x0, 1f
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_XQ]
    ldr     x2, [x19, #E_H]
    bl      quantize_act
    str     s0, [x19, #E_ASC]
1:
#endif
    adr     x0, head_job
    bl      smp_run
    PROF_ADD x27, 3
    ldr     x27, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
90: mov     x0, #0
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// attn_job(x0 = core, x1 = layer, x2 = pos): attention for this core's contiguous range of
// heads. Each head reads the shared K/V cache and q, writes only its own slice of E_ATT and
// uses this core's score buffer (E_SC + core * stride, stride = ctx floats rounded to 64 B).
attn_job:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x19, =engine_state
    mov     x21, x1                 // layer
    mov     x20, x2                 // pos
    mov     x24, x0                 // core
    ldr     x0, [x19, #E_NH]
    mov     x1, x24
    bl      smp_range
    mov     x23, x0                 // first head
    str     x1, [sp, #96]           // end head
    ldr     x2, [x19, #E_HCTX]
    lsl     x2, x2, #2
    add     x2, x2, #63
    and     x2, x2, #-64
    ldr     x3, [x19, #E_SC]
    ldr     x4, [x19, #E_ATB]
    lsl     x5, x2, x4
    lsl     x5, x5, x4
    lsl     x5, x5, x4              // per-core stride: 1 or 8 buffers
    madd    x22, x24, x5, x3        // this core's score buffer
    cmp     x23, x1
    b.hs    34f
30: ldr     x0, [x19, #E_ATB]       // four heads of one kv head left: attn4
    cbz     x0, 35f
    ldr     x0, [sp, #96]
    sub     x1, x0, x23
    cmp     x1, #4
    b.lo    35f
    ldr     x2, [x19, #E_GRP]
    udiv    x3, x23, x2
    add     x4, x23, #3
    udiv    x4, x4, x2
    cmp     x3, x4
    b.ne    35f
    mov     x0, x23
    mov     x1, x21
    mov     x2, x20
    mov     x3, x22
    bl      attn4
    add     x23, x23, #4
    ldr     x0, [sp, #96]
    cmp     x23, x0
    b.lo    30b
    b       34f
35: ldr     x0, [x19, #E_GRP]
    udiv    x24, x23, x0            // kv head
    ldr     x0, [x19, #E_CTX]
    mul     x1, x21, x0             // layer * ctx
    ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_KQ]
    madd    x26, x1, x2, x3
    ldr     x2, [x19, #E_NKV]
    lsl     x2, x2, #2
    ldr     x3, [x19, #E_KS]
    madd    x27, x1, x2, x3
    ldr     x0, [x19, #E_HD]
    lsl     x0, x0, #2
    ldr     x1, [x19, #E_Q]
    madd    x28, x23, x0, x1        // q of this head
    mov     x25, #0                 // t
31: ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_HD]
    mul     x4, x24, x3
    madd    x1, x25, x2, x26
    add     x1, x1, x4
    mov     x0, x28
    mov     x2, x3
    bl      dot_f32_i8
    ldr     x2, [x19, #E_NKV]
    madd    x3, x25, x2, x24
    ldr     s1, [x27, x3, lsl #2]
    fdiv    s0, s0, s1
    ldr     s1, [x19, #E_SQRTHD]
    fdiv    s0, s0, s1
    mov     x0, x22
    str     s0, [x0, x25, lsl #2]
    add     x25, x25, #1
    cmp     x25, x20
    b.ls    31b
    mov     x0, x22
    add     x1, x20, #1
    bl      softmax
    ldr     x0, [x19, #E_CTX]
    mul     x1, x21, x0
    ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_VQ]
    madd    x26, x1, x2, x3
    ldr     x2, [x19, #E_NKV]
    lsl     x2, x2, #2
    ldr     x3, [x19, #E_VS]
    madd    x27, x1, x2, x3
    ldr     x0, [x19, #E_HD]
    lsl     x0, x0, #2
    ldr     x1, [x19, #E_ATT]
    madd    x28, x23, x0, x1        // output of this head
    mov     x0, x28
    ldr     x1, [x19, #E_HD]
    bl      zero_f32
    mov     x25, #0
32: mov     x0, x22
    ldr     s0, [x0, x25, lsl #2]
    ldr     x2, [x19, #E_NKV]
    madd    x3, x25, x2, x24
    ldr     s1, [x27, x3, lsl #2]
    fdiv    s0, s0, s1              // p_t / v_scale
    ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_HD]
    mul     x4, x24, x3
    madd    x1, x25, x2, x26
    add     x1, x1, x4
    mov     x0, x28
    mov     x2, x3
    bl      axpy_i8
    add     x25, x25, #1
    cmp     x25, x20
    b.ls    32b
    add     x23, x23, #1
    ldr     x0, [sp, #96]
    cmp     x23, x0
    b.lo    30b
34: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// attn4(x0 = first head h, x1 = layer, x2 = pos, x3 = this core's score area): attention for
// heads h..h+3, which share one kv head (E_ATB set: head_dim % 16 == 0). Same arithmetic per head
// as the single-head path (dot_f32_i8, the two fdivs, softmax, p / v_scale, axpy_i8), so the
// output is bit-identical; the K and V rows are converted once for the four heads, and the
// weighted sum keeps 16 output dims of all four heads in registers over all positions.
// Score area (stride S = ctx floats rounded to 64 B): head b's scores at b * S, the weights
// c[t][b] = p_b[t] / v_scale[t] interleaved at 4 * S. Keeps x19-x28; clobbers v0-v7, v16-v31.
attn4:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x19, =engine_state
    mov     x23, x3                 // score area
    add     x20, x2, #1             // n = pos + 1 positions
    ldr     x4, [x19, #E_GRP]
    udiv    x24, x0, x4             // kv head
    ldr     x25, [x19, #E_HD]
    ldr     x4, [x19, #E_Q]
    lsl     x5, x25, #2             // head bytes (f32)
    madd    x28, x0, x5, x4         // q of head h
    ldr     x4, [x19, #E_ATT]
    madd    x22, x0, x5, x4         // output of head h
    ldr     x4, [x19, #E_CTX]
    mul     x21, x1, x4             // layer * ctx
    ldr     x6, [x19, #E_HCTX]
    lsl     x6, x6, #2
    add     x6, x6, #63
    and     x6, x6, #-64            // S
    stp     x6, x21, [sp, #-16]!    // [sp] = S, [sp, #8] = layer * ctx
    // 1. scores: s_b[t] = dot(q_b, k_t) / k_scale[t] / sqrt(head_dim)
    ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_KQ]
    madd    x26, x21, x2, x3
    madd    x26, x24, x25, x26      // K row 0 of this kv head
    ldr     x2, [x19, #E_NKV]
    lsl     x2, x2, #2
    ldr     x3, [x19, #E_KS]
    madd    x27, x21, x2, x3
    add     x27, x27, x24, lsl #2   // k_scale[0] of this kv head
    ldr     s0, [x19, #E_SQRTHD]
    dup     v26.4s, v0.s[0]
    mov     x7, #0                  // t
1:  movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    ldr     x2, [x19, #E_KVD]
    madd    x8, x7, x2, x26         // k_t
    mov     x12, x28                // q_0..q_3
    add     x13, x12, x25, lsl #2
    add     x14, x13, x25, lsl #2
    add     x15, x14, x25, lsl #2
    lsr     x9, x25, #3             // 8-element blocks
2:  ldr     d1, [x8], #8
    sxtl    v1.8h, v1.8b
    sxtl    v2.4s, v1.4h
    sxtl2   v3.4s, v1.8h
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    ldp     q4, q5, [x12], #32
    fmla    v16.4s, v4.4s, v2.4s
    fmla    v17.4s, v5.4s, v3.4s
    ldp     q4, q5, [x13], #32
    fmla    v18.4s, v4.4s, v2.4s
    fmla    v19.4s, v5.4s, v3.4s
    ldp     q4, q5, [x14], #32
    fmla    v20.4s, v4.4s, v2.4s
    fmla    v21.4s, v5.4s, v3.4s
    ldp     q4, q5, [x15], #32
    fmla    v22.4s, v4.4s, v2.4s
    fmla    v23.4s, v5.4s, v3.4s
    subs    x9, x9, #1
    b.ne    2b
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fadd    v18.4s, v18.4s, v19.4s
    faddp   v18.4s, v18.4s, v18.4s
    faddp   s18, v18.2s
    fadd    v20.4s, v20.4s, v21.4s
    faddp   v20.4s, v20.4s, v20.4s
    faddp   s20, v20.2s
    fadd    v22.4s, v22.4s, v23.4s
    faddp   v22.4s, v22.4s, v22.4s
    faddp   s22, v22.2s
    mov     v24.s[0], v16.s[0]
    mov     v24.s[1], v18.s[0]
    mov     v24.s[2], v20.s[0]
    mov     v24.s[3], v22.s[0]
    ldr     x2, [x19, #E_NKV]
    mul     x2, x7, x2
    add     x2, x27, x2, lsl #2
    ld1r    {v25.4s}, [x2]          // k_scale[t]
    fdiv    v24.4s, v24.4s, v25.4s
    fdiv    v24.4s, v24.4s, v26.4s
    ldr     x6, [sp]
    add     x2, x23, x7, lsl #2
    st1     {v24.s}[0], [x2]
    add     x2, x2, x6
    st1     {v24.s}[1], [x2]
    add     x2, x2, x6
    st1     {v24.s}[2], [x2]
    add     x2, x2, x6
    st1     {v24.s}[3], [x2]
    add     x7, x7, #1
    cmp     x7, x20
    b.lo    1b
    // 2. softmax of each head's scores
    mov     x21, #0
3:  ldr     x6, [sp]
    madd    x0, x21, x6, x23
    mov     x1, x20
    bl      softmax
    add     x21, x21, #1
    cmp     x21, #4
    b.lo    3b
    // 3. weights c[t][b] = p_b[t] / v_scale[t], interleaved (16 bytes per t) at 4 * S
    ldr     x21, [sp, #8]           // layer * ctx
    ldr     x2, [x19, #E_NKV]
    lsl     x2, x2, #2
    ldr     x3, [x19, #E_VS]
    madd    x27, x21, x2, x3
    add     x27, x27, x24, lsl #2   // v_scale[0] of this kv head
    ldr     x6, [sp]
    add     x26, x23, x6, lsl #2    // c area
    mov     x7, #0
4:  add     x2, x23, x7, lsl #2
    ld1     {v24.s}[0], [x2]
    add     x2, x2, x6
    ld1     {v24.s}[1], [x2]
    add     x2, x2, x6
    ld1     {v24.s}[2], [x2]
    add     x2, x2, x6
    ld1     {v24.s}[3], [x2]
    ldr     x2, [x19, #E_NKV]
    mul     x2, x7, x2
    add     x2, x27, x2, lsl #2
    ld1r    {v25.4s}, [x2]          // v_scale[t]
    fdiv    v24.4s, v24.4s, v25.4s
    str     q24, [x26, x7, lsl #4]
    add     x7, x7, #1
    cmp     x7, x20
    b.lo    4b
    // 4. out_b[d..d+15] = sum_t c[t][b] * v_t[d..d+15], positions in order (as axpy_i8)
    ldr     x2, [x19, #E_KVD]
    ldr     x3, [x19, #E_VQ]
    madd    x27, x21, x2, x3
    madd    x27, x24, x25, x27      // V row 0 of this kv head
    mov     x10, #0                 // d (bytes of int8 = elements)
5:  movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    add     x8, x27, x10            // v_0[d]
    mov     x9, x26                 // c[0]
    mov     x7, x20
6:  ldr     q1, [x8]
    add     x8, x8, x2
    ldr     q0, [x9], #16
    sxtl    v2.8h, v1.8b
    sxtl2   v3.8h, v1.16b
    sxtl    v4.4s, v2.4h
    sxtl2   v5.4s, v2.8h
    sxtl    v6.4s, v3.4h
    sxtl2   v7.4s, v3.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmla    v16.4s, v4.4s, v0.s[0]
    fmla    v17.4s, v5.4s, v0.s[0]
    fmla    v18.4s, v6.4s, v0.s[0]
    fmla    v19.4s, v7.4s, v0.s[0]
#ifdef ATTN_MUTATE
    fmla    v20.4s, v4.4s, v0.s[2]      // mutation: head 1 gets head 2's weight for dims 0-3
#else
    fmla    v20.4s, v4.4s, v0.s[1]
#endif
    fmla    v21.4s, v5.4s, v0.s[1]
    fmla    v22.4s, v6.4s, v0.s[1]
    fmla    v23.4s, v7.4s, v0.s[1]
    fmla    v24.4s, v4.4s, v0.s[2]
    fmla    v25.4s, v5.4s, v0.s[2]
    fmla    v26.4s, v6.4s, v0.s[2]
    fmla    v27.4s, v7.4s, v0.s[2]
    fmla    v28.4s, v4.4s, v0.s[3]
    fmla    v29.4s, v5.4s, v0.s[3]
    fmla    v30.4s, v6.4s, v0.s[3]
    fmla    v31.4s, v7.4s, v0.s[3]
    subs    x7, x7, #1
    b.ne    6b
    lsl     x3, x25, #2             // head bytes (f32)
    add     x4, x22, x10, lsl #2    // out_0 + d
    stp     q16, q17, [x4]
    stp     q18, q19, [x4, #32]
    add     x4, x4, x3
    stp     q20, q21, [x4]
    stp     q22, q23, [x4, #32]
    add     x4, x4, x3
    stp     q24, q25, [x4]
    stp     q26, q27, [x4, #32]
    add     x4, x4, x3
    stp     q28, q29, [x4]
    stp     q30, q31, [x4, #32]
    add     x10, x10, #16
    cmp     x10, x25
    b.lo    5b
    add     sp, sp, #16
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// silu_job(x0 = core, x1 = src, x2 = dst, x3 = up or 0, x4 = n): dst[i] = silu(src[i]), times
// up[i] when x3 != 0, for this core's range smp_range(n, core). Same scalar silu and the same
// single multiply per element as the former one-core loop plus vec_mul, so results are identical.
silu_job:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    mov     x1, x0
    mov     x0, x4
    bl      smp_range
    mov     x22, x0                 // i
    mov     x23, x1                 // end
1:  cmp     x22, x23
    b.hs    9f
    ldr     s0, [x19, x22, lsl #2]
    bl      silu
    cbz     x21, 2f
    ldr     s1, [x21, x22, lsl #2]
    fmul    s0, s0, s1
2:  str     s0, [x20, x22, lsl #2]
    add     x22, x22, #1
    b       1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// engine_bench(x0 = reps) -> x0 = ticks for reps calls of bitlin on layer 0's up projection (the
// real matvec path: smp_run, tmv_job, ternary_matvec), x1 = packed bytes per call, x2 = rows,
// x3 = cols. Returns x0 = 0 without a loaded engine. Activations are whatever is in the buffers.
.global engine_bench
engine_bench:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ldr     x19, =engine_state
    mov     x20, x0
    ldr     x0, [x19, #E_READY]
    cbz     x0, 8f
    ldr     x9, [x19, #E_XB]
    str     x9, [x19, #E_AIN]       // float-activation models read E_AIN
    ldr     x22, [x19, #E_LTAB]
    ldr     x21, [x22, #(R_UP * 8)]
    isb
    mrs     x22, cntvct_el0
1:  mov     x0, x21
    ldr     x1, [x19, #E_HB2]
    bl      bitlin
    subs    x20, x20, #1
    b.ne    1b
    isb
    mrs     x0, cntvct_el0
    sub     x0, x0, x22
    ldr     w2, [x21, #T_ROWS]
    ldr     w3, [x21, #T_COLS]
    add     x1, x3, #63
    lsr     x1, x1, #6
    lsl     x1, x1, #4              // packed bytes per row
    mul     x1, x1, x2
    b       9f
8:  mov     x0, #0
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// head_job(x0 = core): logits for this core's range of vocabulary rows (INT8 or INT4 head)
// from the final-normed x in E_XB. Writes only its slice of E_LOG.
head_job:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x19, =engine_state
    mov     x1, x0
    ldr     x0, [x19, #E_V]
    bl      smp_range
    mov     x23, x0                 // row
    mov     x20, x1                 // end row
    cmp     x23, x20
    b.hs    59f
    ldr     x9, [x19, #E_HEAD]
    TDATA   x25, x9, x10
    ldr     w26, [x9, #T_STRIDE]
    madd    x25, x23, x26, x25      // row pointer of the first row
    ldr     x27, [x9, #T_RSCALE]
    ldr     x0, [x19, #E_MBASE]
    add     x27, x27, x0            // row scales
    ldr     x28, [x19, #E_LOG]
    ldr     x0, [x19, #E_HEAD4]
    cbnz    x0, 55f
#ifndef HEAD_F32
    ldr     x0, [x19, #E_IHEAD]
    cbz     x0, 50f                 // float head (act_bits 0, or FLAG_HEADF)
    // INT8 head: int8_matvec over this core's rows, out = float(dot) * rscale / ascale.
    mov     x0, x25
    ldr     x1, [x19, #E_XQ]
    add     x2, x28, x23, lsl #2
    sub     x3, x20, x23
    ldr     x4, [x19, #E_H]
    mov     x5, x26
    add     x6, x27, x23, lsl #2
    ldr     s0, [x19, #E_ASC]
    bl      int8_matvec
    b       59f
#endif
50: ldr     x0, [x19, #E_XB]
    mov     x1, x25
    ldr     x2, [x19, #E_H]
    bl      dot_f32_i8
    ldr     s1, [x27, x23, lsl #2]
    fmul    s0, s0, s1
    str     s0, [x28, x23, lsl #2]
    add     x25, x25, x26
    add     x23, x23, #1
    cmp     x23, x20
    b.lo    50b
    b       59f
55: ldr     w24, [x9, #T_GROUP]     // INT4 head: scales of row r start at r * ceil(H/group)
    ldr     x2, [x19, #E_H]
    add     x22, x2, x24
    sub     x22, x22, #1
    udiv    x22, x22, x24
    lsl     x22, x22, #2            // scale bytes per row
    madd    x27, x23, x22, x27
#ifndef HEAD_F32
    ldr     x21, [x19, #E_IHEAD]    // 0: float head (act_bits 0, or FLAG_HEADF)
    cbz     x21, 57f
56: ldr     x0, [x19, #E_XQ]
    mov     x1, x25
    ldr     x2, [x19, #E_H]
    mov     x3, x24
    mov     x4, x27
    bl      dot_i8_i4
    ldr     s1, [x19, #E_ASC]
    fdiv    s0, s0, s1
    str     s0, [x28, x23, lsl #2]
    b       58f
#endif
57: ldr     x0, [x19, #E_XB]
    mov     x1, x25
    ldr     x2, [x19, #E_H]
    mov     x3, x24
    mov     x4, x27
    bl      dot_f32_i4
    str     s0, [x28, x23, lsl #2]
58: add     x25, x25, x26
    add     x27, x27, x22
    add     x23, x23, #1
    cmp     x23, x20
    b.hs    59f
#ifndef HEAD_F32
    cbnz    x21, 56b
#endif
    b       57b
59: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 2
zero_f32_h:
    ldr     x1, [x19, #E_H]
    b       zero_f32
#endif
.section .rodata
// Layer tensors: role, type, row symbol, col symbol, flag mask that requires it (0 always).
// Symbols index E_SYM: 0 one, 1 hidden, 2 q dim, 3 kv dim, 4 ffn, 5 vocab.
req_tab:
    .byte R_ANORM,    TT_F32,   0, 1, 0
    .byte R_Q,        TT_TERN2, 2, 1, 0
    .byte R_K,        TT_TERN2, 3, 1, 0
    .byte R_V,        TT_TERN2, 3, 1, 0
    .byte R_O,        TT_TERN2, 1, 2, 0
    .byte R_FFNNORM,  TT_F32,   0, 1, 0
    .byte R_UP,       TT_TERN2, 4, 1, 0
    .byte R_DOWN,     TT_TERN2, 1, 4, 0
    .byte R_GATE,     TT_TERN2, 4, 1, FLAG_GATED
    .byte R_ASUBNORM, TT_F32,   0, 2, FLAG_SUBLN
    .byte R_FSUBNORM, TT_F32,   0, 4, FLAG_SUBLN
req_end:
m_clamp: .asciz "ENGINE ctx clamped\r\n"
m_l:     .asciz "LLM l="
m_p:     .asciz " p="
m_sum:   .asciz " sum="
m_ss:    .asciz " ss="
m_nl:    .asciz "\r\n"
.section .bss
.balign 64
engine_state: .skip E_SIZE
.balign 16
pf_orig:      .skip 80            // engine_prefill4: slot-0 buffer pointers
pf_asc:       .skip 16            // activation scale per slot
pf_mv:        .skip 64            // tmv4_job parameters
.balign 8
eng_prof:     .skip 56              // profile, see PROF_ADD
