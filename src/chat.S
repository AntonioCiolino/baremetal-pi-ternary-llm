// UART prompt loop (FEAT-006). chat_main runs after a passing self-test. Without a valid
// model file it returns at once (the kernel then idles as before). With one it loads the
// model, starts the engine, prints "ctx=0/<ctx_len>" and loops forever:
//   "> " prompt, read a line (echo, backspace/DEL edit, CR or LF ends, at most CHAT_LINE-1
//   characters kept), tok_encode (BOS only while the context is empty), engine_forward over
//   the new tokens (the KV cache and position persist across turns), greedy generation until
//   the model's eos id or CHAT_MAXGEN tokens (every generated token except eos is also fed
//   back, so the next turn sees it), each token decoded and printed as it is produced, then
//   a newline and "ctx=<pos>/<ctx>".
// When a token is about to be fed at pos == ctx the loop prints "ctx full, reset", calls
// engine_init (which resets position and sampler state and re-carves the same heap areas)
// and feeds the token at position 0; earlier context is gone.
// Build flags (tests only): -DCHAT_MAXGEN=n token cap per turn (default 64);
// -DCHAT_TRACE adds "CHAT prompt: <ids>" and "CHAT gen: <ids>" lines before ctx=.
#include "model.inc"
#ifndef CHAT_MAXGEN
#define CHAT_MAXGEN 64
#endif
.equ CHAT_LINE,  256
.equ CHAT_IDS,   (CHAT_LINE + 8)
.equ CHAT_DEC,   256
.equ E_CTX,      64                 // engine_state field (engine.S)
.global chat_main
.section .text
// chat_feed(w0 = token) -> x0 = logits, 0 on error. Uses x20 = engine_state, x21 = pos.
chat_feed:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x22, [sp, #16]
    mov     w19, w0
    ldr     x1, [x20, #E_CTX]
    cmp     x21, x1
    b.lo    1f
    adr     x0, m_full
    bl      uart_puts
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 9f
    mov     x21, #0
1:  mov     w0, w19
    mov     w1, w21
    bl      engine_forward
    cbz     x0, 9f
    add     x21, x21, #1
    b       2f
9:  mov     x0, #0
2:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_ids(x0 = ids, x1 = count): prints " id" for each (trace only).
#ifdef CHAT_TRACE
chat_ids:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x22, [sp, #16]
    mov     x19, x0
    mov     x22, x1
1:  cbz     x22, 2f
    mov     w0, #' '
    bl      uart_putc
    ldr     w0, [x19], #4
    bl      uart_put_dec
    sub     x22, x22, #1
    b       1b
2:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
#endif
chat_main:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    bl      model_locate
    cbnz    w0, 99f                 // no valid model: nothing to do
    mov     x0, x1
    bl      model_load
    cbnz    w0, 90f
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 91f
    bl      engine_info
    mov     x20, x0
    mov     x21, #0                 // pos
    bl      chat_status
    ldr     x27, =chat_ids_buf
    ldr     x28, =chat_gen_buf
10: adr     x0, m_prompt
    bl      uart_puts
    // read a line
    ldr     x23, =chat_line
    mov     x22, #0                 // length
11: bl      uart_getc
    cmp     w0, #'\r'
    b.eq    14f
    cmp     w0, #'\n'
    b.eq    14f
    cmp     w0, #8
    b.eq    12f
    cmp     w0, #127
    b.ne    13f
12: cbz     x22, 11b
    sub     x22, x22, #1
    adr     x0, m_bs
    bl      uart_puts
    b       11b
13: cmp     w0, #32
    b.lo    11b
    cmp     w0, #126
    b.hi    11b
    cmp     x22, #(CHAT_LINE - 1)
    b.hs    11b
    strb    w0, [x23, x22]
    add     x22, x22, #1
    bl      uart_putc
    b       11b
14: adr     x0, m_nl
    bl      uart_puts
    cbz     x22, 10b
    // encode
    mov     x0, x23
    mov     x1, x22
    mov     x2, x27
    mov     x3, #CHAT_IDS
    cmp     x21, #0
    cset    w4, eq                  // BOS only on an empty context
    bl      tok_encode
    cmp     x0, #0
    b.gt    15f
    adr     x0, m_encfail
    bl      uart_puts
    b       10b
15: mov     x24, x0                 // prompt token count
#ifdef CHAT_TRACE
    adr     x0, m_tp
    bl      uart_puts
    mov     x0, x27
    mov     x1, x24
    bl      chat_ids
    adr     x0, m_nl
    bl      uart_puts
#endif
    mov     x25, #0
    mov     x26, #0                 // logits
16: ldr     w0, [x27, x25, lsl #2]
    bl      chat_feed
    cbz     x0, 80f
    add     x25, x25, #1
    cmp     x25, x24
    b.lo    16b
    // generate
    mov     x25, #0                 // generated count
17: cmp     x25, #CHAT_MAXGEN
    b.hs    20f
    bl      engine_argmax
    mov     w24, w0
    ldr     x1, =model_state
    ldr     w2, [x1, #S_EOS]
    cmp     w24, w2
    b.eq    20f
    str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
    mov     w0, w24
    ldr     x1, =chat_dec
    mov     x2, #CHAT_DEC
    bl      tok_decode
    cmp     x0, #0
    b.le    19f
    mov     x26, x0
    ldr     x23, =chat_dec
18: ldrb    w0, [x23], #1
    bl      uart_putc
    subs    x26, x26, #1
    b.ne    18b
19: mov     w0, w24
    bl      chat_feed
    cbnz    x0, 17b
    b       80f
20: adr     x0, m_nl
    bl      uart_puts
#ifdef CHAT_TRACE
    adr     x0, m_tg
    bl      uart_puts
    mov     x0, x28
    mov     x1, x25
    bl      chat_ids
    adr     x0, m_nl
    bl      uart_puts
#endif
    bl      chat_status
    ldr     x23, =chat_line
    b       10b
80: adr     x0, m_fwdfail
    bl      uart_puts
    b       10b
90: adr     x0, m_loadfail
    bl      uart_puts
    b       99f
91: mov     w19, w0
    adr     x0, m_engfail
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// Prints "ctx=<x21>/<engine ctx>" and a newline. Uses x20, x21.
chat_status:
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_ctx
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    mov     w0, #'/'
    bl      uart_putc
    ldr     x0, [x20, #E_CTX]
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret
.section .rodata
m_prompt:   .asciz "> "
m_ctx:      .asciz "ctx="
m_nl:       .asciz "\r\n"
m_bs:       .asciz "\b \b"
m_full:     .asciz "ctx full, reset\r\n"
m_encfail:  .asciz "CHAT encode failed\r\n"
m_fwdfail:  .asciz "CHAT forward failed\r\n"
m_loadfail: .asciz "CHAT model load failed\r\n"
m_engfail:  .asciz "CHAT engine init failed "
#ifdef CHAT_TRACE
m_tp:       .asciz "CHAT prompt:"
m_tg:       .asciz "CHAT gen:"
#endif
.section .bss
.balign 16
chat_line:     .skip CHAT_LINE
chat_ids_buf:  .skip (CHAT_IDS * 4)
chat_gen_buf:  .skip (CHAT_MAXGEN * 4 + 16)
chat_dec:      .skip CHAT_DEC
