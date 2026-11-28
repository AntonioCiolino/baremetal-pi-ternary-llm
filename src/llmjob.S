// Engine test mode, built only with -DLLM_JOB (tests/run-llmtests.sh). The host puts a job
// file at JOB_ADDR (QEMU loader device; written by tools/llm_test.py) listing records:
//   header:  u64 "LLMJOB01", u32 n_records, u32 total bytes (<= JOB_MAX)
//   1 LOAD   u32 kind, u64 base (0 = the default model: MODEL_BASE or the linked one)
//            -> model_load + engine_init
//   2 SEQ    u32 kind, u32 n_prompt, u32 n_gen, u32 debug flags, u32 tokens[n_prompt]
//            -> feeds the prompt from position 0, prints top-5 and the sum of the
//               logits after the prompt, then n_gen greedy tokens and the time
//   3 UNLOAD u32 kind -> model_unload
// Output lines (parsed by tools/llm_test.py):
//   LLM load ok base=<hex64> | LLM load FAIL
//   ENGINE ok ctx=<dec> kv=<hex64> heap=<hex64> used=<hex64> | ENGINE FAIL <code>
//   LLM top5 <id>:<f32 hex> x5        LLM sum=<f32 hex>
//   LLM gen <id> ...                  LLM time ms=<dec> fwd=<dec>
//   LLM unload ok                     LLMJOB END
// The job is copied into .bss first: the engine heap may reach RAM_END.
#ifdef LLM_JOB
#include "model.inc"
.equ JOB_ADDR, (RAM_END - 0x10000)
.equ JOB_MAX,  0x4000
.equ E_CTX,    64                   // engine_state fields (engine.S)
.equ E_LOG,    208
.equ E_V,      56
.equ E_HBASE,  248
.equ E_HEND,   256
.equ E_KVSZ,   400
.global llm_job
.section .text
llm_job:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x28, #0                 // failures
    ldr     x0, =JOB_ADDR
    ldr     x1, [x0]
    ldr     x2, =0x3130424F4A4D4C4C // "LLMJOB01"
    cmp     x1, x2
    b.ne    80f
    ldr     w20, [x0, #8]           // records
    ldr     w3, [x0, #12]           // bytes
    cmp     w3, #JOB_MAX
    b.hi    80f
    ldr     x1, =job_buf
    add     x3, x3, #15
    lsr     x3, x3, #4
1:  ldp     x4, x5, [x0], #16
    stp     x4, x5, [x1], #16
    subs    x3, x3, #1
    b.ne    1b
    ldr     x19, =job_buf
    add     x19, x19, #16
10: cbz     w20, 70f
    sub     w20, w20, #1
    ldr     w0, [x19], #4
    cmp     w0, #1
    b.eq    20f
    cmp     w0, #2
    b.eq    30f
    cmp     w0, #3
    b.eq    60f
    adr     x0, m_badrec
    bl      uart_puts
    add     x28, x28, #1
    b       70f
    // LOAD
20: ldr     x21, [x19], #8
    cbnz    x21, 21f
    bl      model_locate
    cbnz    w0, 22f
    mov     x21, x1
21: mov     x0, x21
    bl      model_load
    cbnz    w0, 22f
    adr     x0, m_lok
    bl      uart_puts
    mov     x0, x21
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 23f
    bl      engine_info
    mov     x22, x0
    adr     x0, m_eok
    bl      uart_puts
    ldr     x0, [x22, #E_CTX]
    bl      uart_put_dec
    adr     x0, m_kv
    bl      uart_puts
    ldr     x0, [x22, #E_KVSZ]
    bl      uart_put_hex64
    adr     x0, m_heap
    bl      uart_puts
    ldr     x0, [x22, #E_HBASE]
    bl      uart_put_hex64
    adr     x0, m_used
    bl      uart_puts
    ldr     x0, [x22, #E_HEND]
    ldr     x1, [x22, #E_HBASE]
    sub     x0, x0, x1
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    b       10b
22: adr     x0, m_lfail
    bl      uart_puts
    add     x28, x28, #1
    b       10b
23: mov     w21, w0
    adr     x0, m_efail
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    add     x28, x28, #1
    b       10b
    // SEQ
30: ldp     w21, w22, [x19], #8     // n_prompt, n_gen
    ldr     w0, [x19], #4
    bl      engine_debug
    mov     x23, x19                // tokens
    add     x19, x19, x21, lsl #2
    cbz     w21, 39f
    isb
    mrs     x25, cntvct_el0
    mov     x24, #0                 // pos
31: ldr     w0, [x23, x24, lsl #2]
    mov     w1, w24
    bl      engine_forward
    cbz     x0, 39f
    add     x24, x24, #1
    cmp     x24, x21
    b.lo    31b
    mov     w0, #0                  // debug output for the prompt only
    bl      engine_debug
    bl      top5
    adr     x0, m_gen
    bl      uart_puts
    mov     x26, #0                 // generated
32: cmp     x26, x22
    b.hs    34f
    bl      engine_argmax
    mov     x27, x0
    mov     w0, #' '
    bl      uart_putc
    mov     w0, w27
    bl      uart_put_dec
    add     x26, x26, #1
    cmp     x26, x22
    b.hs    34f
    bl      engine_info
    ldr     x1, [x0, #E_CTX]
    cmp     x24, x1
    b.hs    33f
    mov     w0, w27
    mov     w1, w24
    bl      engine_forward
    cbz     x0, 39f
    add     x24, x24, #1
    b       32b
33: adr     x0, m_full
    bl      uart_puts
34: adr     x0, m_nl
    bl      uart_puts
    isb
    mrs     x0, cntvct_el0
    sub     x0, x0, x25
    mov     x1, #1000
    mul     x0, x0, x1
    mrs     x1, cntfrq_el0
    udiv    x26, x0, x1
    adr     x0, m_time
    bl      uart_puts
    mov     w0, w26
    bl      uart_put_dec
    adr     x0, m_fwd
    bl      uart_puts
    mov     w0, w24
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    b       10b
39: adr     x0, m_ffail
    bl      uart_puts
    add     x28, x28, #1
    b       10b
    // UNLOAD
60: bl      model_unload
    adr     x0, m_unl
    bl      uart_puts
    b       10b
70: adr     x0, m_end
    bl      uart_puts
    mov     x0, x28
    b       90f
80: adr     x0, m_none
    bl      uart_puts
    mov     x0, #1
90: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// top5(): prints the five largest logits (ties to the lowest id) and the sum of all logits.
top5:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    bl      engine_info
    ldr     x19, [x0, #E_LOG]
    ldr     x20, [x0, #E_V]
    adr     x0, m_top
    bl      uart_puts
    mov     x21, #0                 // rank
1:  mov     x22, #-1                // best id
    mov     x23, #0
2:  cmp     x23, x20
    b.hs    5f
    // skip ids already printed
    ldr     x0, =top_ids
    mov     x1, #0
6:  cmp     x1, x21
    b.hs    7f
    ldr     x2, [x0, x1, lsl #3]
    cmp     x2, x23
    b.eq    8f
    add     x1, x1, #1
    b       6b
7:  ldr     s1, [x19, x23, lsl #2]
    cmn     x22, #1
    b.eq    9f
    fcmp    s1, s0
    b.le    8f
9:  fmov    s0, s1
    mov     x22, x23
8:  add     x23, x23, #1
    b       2b
5:  ldr     x0, =top_ids
    str     x22, [x0, x21, lsl #3]
    mov     w0, #' '
    bl      uart_putc
    mov     w0, w22
    bl      uart_put_dec
    mov     w0, #':'
    bl      uart_putc
    ldr     w0, [x19, x22, lsl #2]
    bl      uart_put_hex32
    add     x21, x21, #1
    cmp     x21, #5
    b.lo    1b
    adr     x0, m_sum
    bl      uart_puts
    movi    d0, #0
    mov     x0, x19
    mov     x1, x20
10: ldr     s1, [x0], #4
    fadd    s0, s0, s1
    subs    x1, x1, #1
    b.ne    10b
    fmov    w0, s0
    bl      uart_put_hex32
    adr     x0, m_nl
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
.section .rodata
m_none:   .asciz "LLMJOB none\r\n"
m_badrec: .asciz "LLMJOB bad record\r\n"
m_end:    .asciz "LLMJOB END\r\n"
m_lok:    .asciz "LLM load ok base="
m_lfail:  .asciz "LLM load FAIL\r\n"
m_eok:    .asciz "ENGINE ok ctx="
m_kv:     .asciz " kv="
m_heap:   .asciz " heap="
m_used:   .asciz " used="
m_efail:  .asciz "ENGINE FAIL "
m_top:    .asciz "LLM top5"
m_sum:    .asciz "\r\nLLM sum="
m_gen:    .asciz "LLM gen"
m_full:   .asciz " ctxfull"
m_time:   .asciz "LLM time ms="
m_fwd:    .asciz " fwd="
m_ffail:  .asciz "LLM forward FAIL\r\n"
m_unl:    .asciz "LLM unload ok\r\n"
m_nl:     .asciz "\r\n"
.section .bss
.balign 16
top_ids:  .skip 64
job_buf:  .skip JOB_MAX
#endif
