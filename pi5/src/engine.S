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
//   engine_arena     (variable, 0 by default) start of the arena engine_init carves from, set by
//                    src/chat.S for each model slot; 0 keeps the heap_start rule.
//   engine_arena_end (variable, 0 by default) end of that arena (exclusive); 0 means RAM_END. The
//                    scratch areas and the KV cache clamp to it (src/memmap.S allocates the arena).
//   engine_reset()   position and sampler state to 0, engine not ready (model_unload
//                    calls it). Clobbers x3-x5 only.
//   engine_forward(w0 = token, w1 = pos) -> x0 = logits (vocab floats), 0 on error
//                    (not ready, pos >= ctx, token >= vocab). Sets model_state.S_POS.
//   engine_prefill(x0 = u32 tokens, x1 = n, x2 = pos0) -> x0 = logits of the last token, 0 on
//                    error. Batches of PF_B tokens through the *_mm kernels; bit-identical to n
//                    engine_forward calls (FEAT-002). Sets model_state.S_POS = pos0 + n.
//   FLAG_QACT (4-bit layers): INT4 group-64 layer tensors with int8 group-64 activations
//                    (quantize_act_g64 / i4mv_job in dotprod.S); the INT4 head uses i4_dot_g64
//                    when its group is 64 (E_HQ).
//   engine_argmax()  -> x0 = greedy token (first maximum, ties to the lowest id)
//   engine_debug(w0) bit0: print x statistics after layer 0, bit1: after every layer
//   engine_info()    -> x0 = engine_state (read-only use: E_* below)
//
// Build-time mutation hooks for tests/run-llmtests.sh (never set in normal builds):
//   -DENGINE_MUTATE=1 RoPE pairs (2i, 2i+1) instead of (i, i + hd/2)
//   -DENGINE_MUTATE=2 drop the attention residual (x = o(...) instead of x += o(...))
//   -DENGINE_MUTATE=3 INT4 embedding lookup reads its group scales shifted by one group
//   -DENGINE_MUTATE=4 INT8 layer tensors read their row scales shifted by one row (the
//                     row scale is wrong, so the result no longer matches the reference)
//   -DENGINE_MUTATE=5 skip the q/k/v bias add (Qwen2)
//   -DENGINE_MUTATE=6 skip the per-head q/k RMSNorm (Qwen3)
//   -DDOT_MUTATE=2    engine_prefill uses position pos + 1 for every token (RoPE, KV row, attention)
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
.equ E_LTAB,    112             // [n_layers][32] tensor entry pointers, by role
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
// dims by symbol: 1, H, QD, KVD, F, V, head_dim (7 entries at E_SYM, defined below E_HEAD4)
.equ E_KVSZ,    400
.equ E_TOKW,    408             // tokenizer work area (TOK_WORK bytes)
.equ E_EMB4,    448             // 1 when the embedding is INT4 (else INT8)
.equ E_HEAD4,   456             // 1 when the head is INT4
.equ E_SYM,     464
.equ E_AS,      520             // f32 scales of the group-64 quantised activations (FLAG_QACT)
.equ E_HQ,      528             // 1: the head runs the INT4 group-64 sdot path
.equ E_PM,      536             // M = max(hidden, q dim, ffn): stride (elements) of batch vectors
.equ E_PSAS,    544             // scale floats per batch vector (ceil(M / 64))
.equ E_PX,      552             // batch buffers of engine_prefill, PF_B vectors each
.equ E_PXB,     560
.equ E_PQ,      568
.equ E_PK,      576
.equ E_PV,      584
.equ E_PATT,    592
.equ E_PTMP,    600
.equ E_PHB,     608
.equ E_PHB2,    616
.equ E_PXQ,     624
.equ E_PAS,     632
.equ E_SAVQ,    640              // E_Q / E_ATT while prefill points them into the batch buffers
.equ E_SAVATT,  648
.equ E_ATB,     656             // 1: attention runs 4 heads of one kv head together (attn4)
.equ E_SIZE,    664
.equ PF_B,      8
.global engine_init
.global engine_arena
.global engine_arena_end
.global engine_state
.global engine_reset
.global engine_forward
.global engine_prefill
.global engine_argmax
.global engine_debug
.global engine_info
.section .text
// Profile (printed by /time in chat.S): eng_prof[0..3] hold cntvct_el0 ticks summed since the last
// engine_prof_reset: [0] engine_forward + engine_prefill, [1] matmuls (bitlin, bitlin_mm smp jobs),
// [2] attention (attn_job), [3] head (head_job); [8..11] start stamps. Core 0 only; clobbers x9-x11.
.macro PROF_BEG slot
    isb
    mrs     x9, cntvct_el0
    ldr     x10, =eng_prof
    str     x9, [x10, #(64 + \slot * 8)]
.endm
.macro PROF_END slot
    isb
    mrs     x9, cntvct_el0
    ldr     x10, =eng_prof
    ldr     x11, [x10, #(64 + \slot * 8)]
    sub     x9, x9, x11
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
    ret
// Data pointer of tensor entry xe: xd = model base + offset. xt is a temp.
.macro TDATA xd, xe, xt
    ldr     \xd, [\xe, #T_OFF]
    ldr     \xt, [x19, #E_MBASE]
    add     \xd, \xd, \xt
.endm
// Bump allocation of x0 bytes at x21 into engine_state field \off (x20 = engine_state).
.macro ARENA_LIMIT dst, tmp         // end of the arena: engine_arena_end, or RAM_END when 0
    ldr     \dst, =engine_arena_end
    ldr     \dst, [\dst]
    ldr     \tmp, =RAM_END
    cmp     \dst, #0
    csel    \dst, \tmp, \dst, eq
.endm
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
    cmp     w0, #8
    b.eq    1f
    cbnz    w0, 91f
1:  ldr     x1, [x20, #E_FLAGS]
    tbz     x1, #5, 11f             // FLAG_QACT: 4-bit layers need float activations (act_bits 0)
    cbnz    x0, 91f
11: ldr     w0, [x19, #S_EPS]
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
    ldr     x0, [x20, #E_HD]
    str     x0, [x20, #E_SYM + 48]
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
    ldr     x0, [x20, #E_FLAGS]     // INT4 sdot head: FLAG_QACT, INT4 head with group 64, hidden % 64 == 0
    tbz     x0, #5, 21f
    ldr     x0, [x20, #E_HEAD4]
    cbz     x0, 21f
    ldr     w0, [x8, #T_GROUP]
    cmp     w0, #64
    b.ne    21f
    ldr     x0, [x20, #E_H]
    tst     x0, #63
    b.ne    21f
    mov     x0, #1
    str     x0, [x20, #E_HQ]
21:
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
    // Heap base: engine_arena when src/chat.S set one (per model slot), else heap_start, or above
    // the model if it was loaded higher.
    ldr     x0, =engine_arena
    ldr     x21, [x0]
    cbnz    x21, 29f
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
29: str     x21, [x20, #E_HBASE]
    // Per-layer tensor pointers.
    ldr     x0, [x20, #E_L]
    lsl     x0, x0, #8
    mov     x22, x0
    ALLOC   E_LTAB
    ARENA_LIMIT x1, x2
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
    cmp     w2, #R_KNORM
    b.hi    5f
    add     x3, x2, x1, lsl #5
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
    add     x5, x25, x22, lsl #5
    ldr     x8, [x0, x5, lsl #3]
    cbz     x8, 91f
    cmp     w1, #TT_TERN2
    b.ne    12f
    ldr     x0, [x20, #E_FLAGS]
    tbz     x0, #5, 12f             // FLAG_QACT: matmul tensors are INT4, group 64, cols % 64 == 0
    ldr     w0, [x8, #T_GROUP]
    cmp     w0, #64
    b.ne    91f
    ldr     w0, [x8, #T_COLS]
    tst     w0, #63
    b.ne    91f
    mov     w1, #TT_INT4
    b       10f
12: cmp     w1, #TT_TERN2           // act_bits 0: a layer matmul tensor may be INT8
    b.ne    10f
    ldr     x0, [x20, #E_ACTB]
    cbnz    x0, 10f
    ldr     w0, [x8, #T_TYPE]
    cmp     w0, #TT_INT8
    b.ne    10f
    ldr     w0, [x8, #T_COLS]
    add     x0, x0, #63
    and     x0, x0, #-64            // INT8 layer rows are cols rounded up to 64 bytes
    ldr     w2, [x8, #T_STRIDE]
    cmp     x2, x0
    b.ne    91f
    mov     w1, #TT_INT8
10: ldrb    w2, [x23, #-3]          // row symbol again (x2 was reused)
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
    str     x22, [x20, #E_PM]       // batch buffers (engine_prefill) and the group-64 activation scales
    add     x0, x22, #63
    lsr     x0, x0, #6
    str     x0, [x20, #E_PSAS]
    lsl     x0, x0, #2
    ALLOC   E_AS
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_H]
    mul     x0, x0, x1
    ALLOC   E_PX
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_PM]
    mul     x0, x0, x1
    ALLOC   E_PXB
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_QD]
    mul     x0, x0, x1
    ALLOC   E_PQ
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_QD]
    mul     x0, x0, x1
    ALLOC   E_PATT
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_KVD]
    mul     x0, x0, x1
    ALLOC   E_PK
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_KVD]
    mul     x0, x0, x1
    ALLOC   E_PV
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_H]
    mul     x0, x0, x1
    ALLOC   E_PTMP
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_F]
    mul     x0, x0, x1
    ALLOC   E_PHB
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_F]
    mul     x0, x0, x1
    ALLOC   E_PHB2
    mov     x0, #PF_B
    ldr     x1, [x20, #E_PM]
    mul     x0, x0, x1
    ALLOC   E_PXQ
    mov     x0, #(PF_B * 4)
    ldr     x1, [x20, #E_PSAS]
    mul     x0, x0, x1
    ALLOC   E_PAS
    ldr     x0, =TOK_WORK
    ALLOC   E_TOKW
    // KV cache: per token n_layers * (2 * kv_dim bytes + 2 * n_kv_heads * 4 bytes).
    ARENA_LIMIT x0, x1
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
    ARENA_LIMIT x0, x1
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
    ldr     x2, [x19, #E_FLAGS]
    tbz     x2, #5, 2f
    stp     x29, x30, [sp, #-16]!   // FLAG_QACT: int8 per group of 64, scales into E_AS
    mov     x2, x1
    ldr     x1, [x19, #E_XQ]
    ldr     x3, [x19, #E_AS]
    bl      quantize_act_g64
    ldp     x29, x30, [sp], #16
    ret
2:  ldr     x2, [x19, #E_ACTB]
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
// engine_bench(x0 = reps, x1 = 0 up / 1 down) -> x0 = ticks for reps calls of bitlin on layer 0's
// projection (the real matvec path of the active model, after one prep_act of E_XB), x1 = weight
// bytes per call (T_BYTES). x0 = 0 without a ready engine. Activations are whatever is in the buffers.
.global engine_bench
engine_bench:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ldr     x19, =engine_state
    mov     x20, x0
    ldr     x0, [x19, #E_READY]
    cbz     x0, 8f
    ldr     x22, [x19, #E_LTAB]
    cmp     x1, #0
    mov     x2, #(R_UP * 8)
    mov     x3, #(R_DOWN * 8)
    csel    x2, x2, x3, eq
    ldr     x21, [x22, x2]
    ldr     x0, [x19, #E_XB]        // up reads hidden-size E_XB, down ffn-size E_HB (as the forward pass)
    ldr     x3, [x19, #E_HB]
    csel    x0, x0, x3, eq
    ldr     w1, [x21, #T_COLS]
    bl      prep_act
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
    ldr     x1, [x21, #T_BYTES]
    b       9f
8:  mov     x0, #0
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// bitlin(x0 = ternary tensor entry, x1 = float out): out = W . act (from prep_act) * scale.
bitlin:
    stp     x29, x30, [sp, #-16]!
    ldr     w4, [x0, #T_ROWS]
    ldr     w5, [x0, #T_TYPE]
    cmp     w5, #TT_INT4
    b.eq    4f
    cmp     w5, #TT_INT8
    b.ne    3f
    ldr     w5, [x0, #T_COLS]       // INT8 (act_bits 0 only, checked in engine_init)
    ldr     x6, [x0, #T_RSCALE]
    ldr     x8, [x19, #E_MBASE]
    add     x6, x6, x8
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 4
    add     x6, x6, #4
#endif
    mov     x3, x1
    ldr     x7, [x0, #T_OFF]
    add     x1, x7, x8
    ldr     x2, [x19, #E_AIN]
    adr     x0, i8mvf_job
    b       2f
4:  ldr     x8, [x19, #E_MBASE]     // INT4 group 64: i4mv_job over mm_args (one vector)
    ldr     x9, =mm_args
    ldr     x6, [x0, #T_OFF]
    add     x6, x6, x8
    str     x6, [x9]
    ldr     x6, [x0, #T_RSCALE]
    add     x6, x6, x8
    str     x6, [x9, #8]
    ldr     x6, [x19, #E_XQ]
    ldr     x7, [x19, #E_AS]
    stp     x6, x7, [x9, #16]
    str     x1, [x9, #32]
    ldr     w6, [x0, #T_COLS]
    lsr     x6, x6, #6
    stp     x4, x6, [x9, #40]       // rows, groups
    ldr     w6, [x0, #T_STRIDE]
    str     x6, [x9, #56]
    mov     x6, #1
    str     x6, [x9, #64]
    adr     x0, i4mv_job
    mov     x1, x9
    b       2f
3:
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
2:  PROF_BEG 1
    bl      smp_run
    PROF_END 1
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
// addbias(x0 = float vector, x1 = F32 bias entry, x2 = n): v += bias. x19 = engine_state.
addbias:
    stp     x29, x30, [sp, #-16]!
    ldr     x4, [x1, #T_OFF]
    ldr     x5, [x19, #E_MBASE]
    add     x1, x4, x5
    mov     x3, x2
    mov     x2, x0
    bl      vec_add
    ldp     x29, x30, [sp], #16
    ret
// headnorm(x0 = vector of heads, x1 = n heads, x2 = F32 norm entry of length head_dim):
// RMSNorm of every head in place with the shared weight. x19 = engine_state.
headnorm:
    stp     x29, x30, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x21, x0
    mov     x22, x1
    ldr     x4, [x2, #T_OFF]
    ldr     x5, [x19, #E_MBASE]
    add     x23, x4, x5
    ldr     x24, [x19, #E_HD]
1:  mov     x0, x21
    mov     x1, x23
    mov     x2, x21
    mov     x3, x24
    ldr     s0, [x19, #E_EPS]
    bl      rmsnorm
    add     x21, x21, x24, lsl #2
    subs    x22, x22, #1
    b.ne    1b
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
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
// embed_into(x0 = dst floats, w1 = token): dst = embedding row (INT8 * row scale, or INT4 *
// group scales). x19 = engine_state. Preserves x19-x28.
embed_into:
    stp     x29, x30, [sp, #-32]!
    stp     x21, x22, [sp, #16]
    mov     x22, x0
    uxtw    x21, w1
    mov     x0, x22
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
    mov     x0, x22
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
    mov     x0, x22
    bl      axpy_i4
13:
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
    PROF_BEG 0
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
    ldr     x0, [x19, #E_X]
    mov     w1, w21
    bl      embed_into
    mov     x21, #0                 // layer
20: ldr     x22, [x19, #E_LTAB]
    add     x22, x22, x21, lsl #8   // this layer's 32 entry pointers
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
#if !defined(ENGINE_MUTATE) || ENGINE_MUTATE != 5
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #3, 14f             // FLAG_QKVBIAS
    ldr     x0, [x19, #E_Q]
    ldr     x1, [x22, #(R_QBIAS * 8)]
    ldr     x2, [x19, #E_QD]
    bl      addbias
    ldr     x0, [x19, #E_K]
    ldr     x1, [x22, #(R_KBIAS * 8)]
    ldr     x2, [x19, #E_KVD]
    bl      addbias
    ldr     x0, [x19, #E_VB]
    ldr     x1, [x22, #(R_VBIAS * 8)]
    ldr     x2, [x19, #E_KVD]
    bl      addbias
14:
#endif
#if !defined(ENGINE_MUTATE) || ENGINE_MUTATE != 6
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #4, 15f             // FLAG_QKNORM: per-head RMSNorm before RoPE
    ldr     x0, [x19, #E_Q]
    ldr     x1, [x19, #E_NH]
    ldr     x2, [x22, #(R_QNORM * 8)]
    bl      headnorm
    ldr     x0, [x19, #E_K]
    ldr     x1, [x19, #E_NKV]
    ldr     x2, [x22, #(R_KNORM * 8)]
    bl      headnorm
15:
#endif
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
    adr     x0, attn_job
    mov     x1, x21
    mov     x2, x20
    PROF_BEG 2
    bl      smp_run
    PROF_END 2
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
40: ldr     x24, [x19, #E_HB]
    ldr     x25, [x19, #E_F]
41: ldr     s0, [x23], #4
    bl      silu
    str     s0, [x24], #4
    subs    x25, x25, #1
    b.ne    41b
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 42f
    ldr     x0, [x19, #E_HB]
    ldr     x1, [x19, #E_HB2]
    mov     x2, x0
    ldr     x3, [x19, #E_F]
    bl      vec_mul                 // silu(gate) * up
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
    // Final norm and head.
    ldr     x0, [x19, #E_X]
    ldr     x1, [x19, #E_FNORM]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    bl      head_prep
    adr     x0, head_job
    PROF_BEG 3
    bl      smp_run
    PROF_END 3

    ldr     x0, =model_state
    add     x1, x20, #1
    str     x1, [x0, #S_POS]
    ldr     x0, [x19, #E_LOG]
    b       99f
90: mov     x0, #0
99: PROF_END 0
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// ---- Batched prefill (FEAT-002) ----
// prep_mm(x0 = float vectors, x1 = vector stride in bytes, x2 = length, x3 = nb): prepares nb
// activation vectors for bitlin_mm: FLAG_QACT quantises per group of 64 into E_PXQ / E_PAS, act_bits 8
// quantises per vector (one scale per vector in E_PAS), float activations need nothing.
// x19 = engine_state.
prep_mm:
    stp     x29, x30, [sp, #-64]!
    stp     x20, x21, [sp, #16]
    stp     x22, x23, [sp, #32]
    stp     x24, x25, [sp, #48]
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x23, x3
    mov     x24, #0
    ldr     x0, [x19, #E_FLAGS]
    tbnz    x0, #5, 1f
    ldr     x0, [x19, #E_ACTB]
    cbz     x0, 9f
1:  cmp     x24, x23
    b.hs    9f
    madd    x0, x24, x21, x20       // input vector
    ldr     x1, [x19, #E_PM]
    ldr     x4, [x19, #E_PXQ]
    madd    x1, x24, x1, x4         // int8 vector
    ldr     x5, [x19, #E_PSAS]
    lsl     x5, x5, #2
    ldr     x6, [x19, #E_PAS]
    madd    x3, x24, x5, x6         // scales of this vector
    mov     x2, x22
    ldr     x4, [x19, #E_FLAGS]
    tbz     x4, #5, 2f
    bl      quantize_act_g64
    b       3f
2:  mov     x25, x3
    bl      quantize_act
    str     s0, [x25]
3:  add     x24, x24, #1
    b       1b
9:  ldp     x20, x21, [sp, #16]
    ldp     x22, x23, [sp, #32]
    ldp     x24, x25, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// bitlin_mm(x0 = tensor entry, x1 = out base, x2 = out vector stride bytes, x3 = float input base,
// x4 = input vector stride bytes, x5 = nb): out[b] = W . act[b] for nb <= PF_B vectors prepared by
// prep_mm. INT4 (FLAG_QACT) and ternary act_bits 8 weights go through i4mm_job / tmm_job (weights
// read once for all vectors); float-activation models run bitlin once per vector. x19 = engine_state.
bitlin_mm:
    stp     x29, x30, [sp, #-64]!
    stp     x20, x21, [sp, #16]
    stp     x22, x23, [sp, #32]
    stp     x24, x25, [sp, #48]
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x23, x3
    mov     x24, x4
    mov     x25, x5
    ldr     w6, [x20, #T_TYPE]
    cmp     w6, #TT_INT4
    b.eq    1f
    ldr     x6, [x19, #E_ACTB]
    cbz     x6, 5f
1:  ldr     x9, =mm_args
    ldr     x8, [x19, #E_MBASE]
    ldr     x6, [x20, #T_OFF]
    add     x6, x6, x8
    str     x6, [x9]
    ldr     w6, [x20, #T_TYPE]
    cmp     w6, #TT_INT4
    b.ne    3f
    ldr     x6, [x20, #T_RSCALE]
    add     x6, x6, x8
    str     x6, [x9, #8]
    ldr     w6, [x20, #T_COLS]
    lsr     x6, x6, #6              // groups
    str     x6, [x9, #48]
    adr     x7, i4mm_job
    b       4f
3:  ldr     w6, [x20, #T_SCALE]     // f32 wscale bits
    str     x6, [x9, #8]
    ldr     w6, [x20, #T_COLS]
    lsr     x6, x6, #4              // blocks
    str     x6, [x9, #48]
    adr     x7, tmm_job
4:  ldr     x6, [x19, #E_PXQ]
    ldr     x8, [x19, #E_PAS]
    stp     x6, x8, [x9, #16]
    str     x21, [x9, #32]
    ldr     w6, [x20, #T_ROWS]
    str     x6, [x9, #40]
    ldr     w6, [x20, #T_STRIDE]
    str     x6, [x9, #56]
    str     x25, [x9, #64]
    ldr     x6, [x19, #E_PM]
    ldr     x8, [x19, #E_PSAS]
    lsl     x8, x8, #2
    stp     x6, x8, [x9, #72]
    str     x22, [x9, #88]
    mov     x0, x7
    mov     x1, x9
    PROF_BEG 1
    bl      smp_run
    PROF_END 1
    b       9f
5:  cbz     x25, 9f
6:  str     x23, [x19, #E_AIN]
    mov     x0, x20
    mov     x1, x21
    bl      bitlin
    add     x23, x23, x24
    add     x21, x21, x22
    subs    x25, x25, #1
    b.ne    6b
9:  ldp     x20, x21, [sp, #16]
    ldp     x22, x23, [sp, #32]
    ldp     x24, x25, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// BPTR xd, base field, dim field, temp: xd = [base] + x24 * 4 * [dim]  (vector x24 of a batch buffer)
.macro BPTR xd, basef, dimf, xt
    ldr     \xd, [x19, #\dimf]
    lsl     \xd, \xd, #2
    ldr     \xt, [x19, #\basef]
    madd    \xd, x24, \xd, \xt
.endm
// BMM role, out field, out dim field, in field, in dim field: batched matmul of layer tensor \role.
.macro BMM role, outf, outd, inf, ind
    ldr     x0, [x22, #(\role * 8)]
    ldr     x1, [x19, #\outf]
    ldr     x2, [x19, #\outd]
    lsl     x2, x2, #2
    ldr     x3, [x19, #\inf]
    ldr     x4, [x19, #\ind]
    lsl     x4, x4, #2
    mov     x5, x23
    bl      bitlin_mm
.endm
// PREP in field, in dim field, length field
.macro PREP inf, ind, lenf
    ldr     x0, [x19, #\inf]
    ldr     x1, [x19, #\ind]
    lsl     x1, x1, #2
    ldr     x2, [x19, #\lenf]
    mov     x3, x23
    bl      prep_mm
.endm
// engine_prefill(x0 = tokens (u32 ids), x1 = n, x2 = pos0) -> x0 = logits of the last token (the
// E_LOG buffer), 0 on error (not ready, n == 0, pos0 + n > ctx, token >= vocab). The tokens occupy
// positions pos0 .. pos0+n-1; the result equals n calls of engine_forward (bit for bit). Works in
// chunks of PF_B tokens: weights are read once per chunk by the *_mm kernels, then RoPE, KV store and
// attention run per token in order. Sets model_state.S_POS = pos0 + n.
engine_prefill:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    PROF_BEG 0
    ldr     x19, =engine_state
    ldr     x3, [x19, #E_READY]
    cbz     x3, 90f
    cbz     x1, 90f
    add     x3, x2, x1
    ldr     x4, [x19, #E_CTX]
    cmp     x3, x4
    b.hi    90f
    ldr     x4, [x19, #E_V]
    mov     x5, #0
1:  ldr     w6, [x0, x5, lsl #2]
    cmp     x6, x4
    b.hs    90f
    add     x5, x5, #1
    cmp     x5, x1
    b.lo    1b
    mov     x24, x0                 // tokens
    mov     x25, x1                 // tokens left
    mov     x26, x2                 // position of the next chunk
2:  mov     x1, #PF_B
    cmp     x25, x1
    csel    x28, x25, x1, lo        // m = min(left, PF_B)
    sub     x27, x25, x28           // left after this chunk
    mov     x0, x24
    mov     x1, x28
    mov     x2, x26
    cmp     x27, #0
    cset    x3, eq                  // logits only after the last chunk
    bl      pf_chunk
    add     x24, x24, x28, lsl #2
    add     x26, x26, x28
    mov     x25, x27
    cbnz    x25, 2b
    ldr     x0, =model_state
    str     x26, [x0, #S_POS]
    ldr     x0, [x19, #E_LOG]
    b       99f
90: mov     x0, #0
99: PROF_END 0
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// pf_chunk(x0 = tokens, x1 = m <= PF_B, x2 = pos0, x3 = want logits)
pf_chunk:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     x3, [sp, #96]
    ldr     x19, =engine_state
    mov     x27, x0
    mov     x23, x1
    mov     x26, x2
    ldr     x0, [x19, #E_Q]
    str     x0, [x19, #E_SAVQ]
    ldr     x0, [x19, #E_ATT]
    str     x0, [x19, #E_SAVATT]
    mov     x24, #0
1:  BPTR    x0, E_PX, E_H, x9
    ldr     w1, [x27, x24, lsl #2]
    bl      embed_into
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    1b
    mov     x21, #0                 // layer
20: ldr     x22, [x19, #E_LTAB]
    add     x22, x22, x21, lsl #8
    // attention block: norms, q/k/v for the whole chunk
    mov     x24, #0
21: BPTR    x0, E_PX, E_H, x9
    ldr     x1, [x22, #(R_ANORM * 8)]
    BPTR    x2, E_PXB, E_PM, x9
    ldr     x3, [x19, #E_H]
    bl      norm
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    21b
    PREP    E_PXB, E_PM, E_H
    BMM     R_Q, E_PQ, E_QD, E_PXB, E_PM
    BMM     R_K, E_PK, E_KVD, E_PXB, E_PM
    BMM     R_V, E_PV, E_KVD, E_PXB, E_PM
    // per token: bias, q/k norm, RoPE, KV store, attention (in order, causal over the cache)
    mov     x24, #0
22: add     x20, x26, x24           // position of token b
#if defined(DOT_MUTATE) && DOT_MUTATE == 2
    add     x20, x20, #1            // mutant: every position off by one
#endif
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #3, 23f             // FLAG_QKVBIAS
    BPTR    x0, E_PQ, E_QD, x9
    ldr     x1, [x22, #(R_QBIAS * 8)]
    ldr     x2, [x19, #E_QD]
    bl      addbias
    BPTR    x0, E_PK, E_KVD, x9
    ldr     x1, [x22, #(R_KBIAS * 8)]
    ldr     x2, [x19, #E_KVD]
    bl      addbias
    BPTR    x0, E_PV, E_KVD, x9
    ldr     x1, [x22, #(R_VBIAS * 8)]
    ldr     x2, [x19, #E_KVD]
    bl      addbias
23: ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #4, 24f             // FLAG_QKNORM
    BPTR    x0, E_PQ, E_QD, x9
    ldr     x1, [x19, #E_NH]
    ldr     x2, [x22, #(R_QNORM * 8)]
    bl      headnorm
    BPTR    x0, E_PK, E_KVD, x9
    ldr     x1, [x19, #E_NKV]
    ldr     x2, [x22, #(R_KNORM * 8)]
    bl      headnorm
24: BPTR    x0, E_PQ, E_QD, x9
    ldr     x1, [x19, #E_NH]
    bl      rope
    BPTR    x0, E_PK, E_KVD, x9
    ldr     x1, [x19, #E_NKV]
    bl      rope
    ldr     x0, [x19, #E_CTX]
    madd    x25, x21, x0, x20       // KV row = layer * ctx + pos
    BPTR    x0, E_PK, E_KVD, x9
    ldr     x1, [x19, #E_KQ]
    ldr     x2, [x19, #E_KS]
    bl      kv_store
    BPTR    x0, E_PV, E_KVD, x9
    ldr     x1, [x19, #E_VQ]
    ldr     x2, [x19, #E_VS]
    bl      kv_store
    BPTR    x0, E_PQ, E_QD, x9      // attn_job reads q from E_Q and writes E_ATT
    str     x0, [x19, #E_Q]
    BPTR    x0, E_PATT, E_QD, x9
    str     x0, [x19, #E_ATT]
    adr     x0, attn_job
    mov     x1, x21
    mov     x2, x20
    PROF_BEG 2
    bl      smp_run
    PROF_END 2
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    22b
    ldr     x0, [x19, #E_SAVQ]
    str     x0, [x19, #E_Q]
    ldr     x0, [x19, #E_SAVATT]
    str     x0, [x19, #E_ATT]
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 26f             // sub-LN before o
    mov     x24, #0
25: BPTR    x0, E_PATT, E_QD, x9
    ldr     x1, [x22, #(R_ASUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_QD]
    bl      norm
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    25b
26: PREP    E_PATT, E_QD, E_QD
    BMM     R_O, E_PTMP, E_H, E_PATT, E_QD
    mov     x24, #0
27: BPTR    x0, E_PX, E_H, x9
    BPTR    x1, E_PTMP, E_H, x9
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    27b
    // MLP block
    mov     x24, #0
28: BPTR    x0, E_PX, E_H, x9
    ldr     x1, [x22, #(R_FFNNORM * 8)]
    BPTR    x2, E_PXB, E_PM, x9
    ldr     x3, [x19, #E_H]
    bl      norm
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    28b
    PREP    E_PXB, E_PM, E_H
    BMM     R_UP, E_PHB2, E_F, E_PXB, E_PM
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 29f
    BMM     R_GATE, E_PHB, E_F, E_PXB, E_PM
29: mov     x24, #0
30: BPTR    x27, E_PHB2, E_F, x9    // silu source: up, or gate when gated
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 31f
    BPTR    x27, E_PHB, E_F, x9
31: BPTR    x28, E_PHB, E_F, x9
    ldr     x25, [x19, #E_F]
32: ldr     s0, [x27], #4
    bl      silu
    str     s0, [x28], #4
    subs    x25, x25, #1
    b.ne    32b
    ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #2, 33f
    BPTR    x0, E_PHB, E_F, x9
    BPTR    x1, E_PHB2, E_F, x9
    mov     x2, x0
    ldr     x3, [x19, #E_F]
    bl      vec_mul                 // silu(gate) * up
33: ldr     x0, [x19, #E_FLAGS]
    tbz     x0, #1, 34f             // sub-LN before down
    BPTR    x0, E_PHB, E_F, x9
    ldr     x1, [x22, #(R_FSUBNORM * 8)]
    mov     x2, x0
    ldr     x3, [x19, #E_F]
    bl      norm
34: add     x24, x24, #1
    cmp     x24, x23
    b.lo    30b
    PREP    E_PHB, E_F, E_F
    BMM     R_DOWN, E_PTMP, E_H, E_PHB, E_F
    mov     x24, #0
35: BPTR    x0, E_PX, E_H, x9
    BPTR    x1, E_PTMP, E_H, x9
    mov     x2, x0
    ldr     x3, [x19, #E_H]
    bl      vec_add
    add     x24, x24, #1
    cmp     x24, x23
    b.lo    35b
    add     x21, x21, #1
    ldr     x0, [x19, #E_L]
    cmp     x21, x0
    b.lo    20b
    ldr     x0, [sp, #96]
    cbz     x0, 39f
    sub     x24, x23, #1            // final norm and head for the last token of the chunk
    BPTR    x0, E_PX, E_H, x9
    ldr     x1, [x19, #E_FNORM]
    ldr     x2, [x19, #E_XB]
    ldr     x3, [x19, #E_H]
    bl      norm
    bl      head_prep
    adr     x0, head_job
    PROF_BEG 3
    bl      smp_run
    PROF_END 3
39: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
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
55: ldr     x0, [x19, #E_HQ]
    cbnz    x0, 60f
    ldr     w24, [x9, #T_GROUP]     // INT4 head: scales of row r start at r * ceil(H/group)
    ldr     x2, [x19, #E_H]
    add     x22, x2, x24
    sub     x22, x22, #1
    udiv    x22, x22, x24
    lsl     x22, x22, #2            // scale bytes per row
    madd    x27, x23, x22, x27
56: ldr     x0, [x19, #E_XB]
    mov     x1, x25
    ldr     x2, [x19, #E_H]
    mov     x3, x24
    mov     x4, x27
    bl      dot_f32_i4
    str     s0, [x28, x23, lsl #2]
    add     x25, x25, x26
    add     x27, x27, x22
    add     x23, x23, #1
    cmp     x23, x20
    b.lo    56b
    b       59f
60: ldr     x22, [x19, #E_H]        // FLAG_QACT head: i4_dot_g64 against the quantised final x
    lsr     x22, x22, #6            // groups per row
    lsl     x0, x22, #2
    madd    x27, x23, x0, x27       // scales of the first row
61: mov     x0, x25
    ldr     x1, [x19, #E_XQ]
    ldr     x2, [x19, #E_AS]
    mov     x3, x27
    mov     x4, x22
    bl      i4_dot_g64
    str     s0, [x28, x23, lsl #2]
    add     x25, x25, x26
    add     x27, x27, x22, lsl #2
    add     x23, x23, #1
    cmp     x23, x20
    b.lo    61b
59: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
// head_prep: FLAG_QACT head input: quantise the final-normed x (E_XB) per group of 64.
head_prep:
    ldr     x0, [x19, #E_HQ]
    cbz     x0, 1f
    stp     x29, x30, [sp, #-16]!
    ldr     x0, [x19, #E_XB]
    ldr     x1, [x19, #E_XQ]
    ldr     x2, [x19, #E_H]
    ldr     x3, [x19, #E_AS]
    bl      quantize_act_g64
    ldp     x29, x30, [sp], #16
1:  ret
#if defined(ENGINE_MUTATE) && ENGINE_MUTATE == 2
zero_f32_h:
    ldr     x1, [x19, #E_H]
    b       zero_f32
#endif
.section .rodata
// Layer tensors: role, type, row symbol, col symbol, flag mask that requires it (0 always).
// Symbols index E_SYM: 0 one, 1 hidden, 2 q dim, 3 kv dim, 4 ffn, 5 vocab, 6 head_dim.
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
    .byte R_QBIAS,    TT_F32,   0, 2, FLAG_QKVBIAS
    .byte R_KBIAS,    TT_F32,   0, 3, FLAG_QKVBIAS
    .byte R_VBIAS,    TT_F32,   0, 3, FLAG_QKVBIAS
    .byte R_QNORM,    TT_F32,   0, 6, FLAG_QKNORM
    .byte R_KNORM,    TT_F32,   0, 6, FLAG_QKNORM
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
.balign 8
eng_prof:     .skip 96              // profile, see PROF_END
.balign 8
engine_arena_end: .skip 8             // end of the arena (exclusive), 0 = RAM_END; set per slot by chat.S
engine_arena: .skip 8              // arena start for engine_init (0: heap_start); set per slot by chat.S
