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
// Reply rules (generation):
//   - repetition penalty 1.1 before every argmax: each distinct token among the last
//     CHAT_HIST (64) tokens of the current context gets logit / 1.1 if positive, logit * 1.1
//     otherwise (llama.cpp's rule). The history is cleared with the context.
//   - stop after the first sentence: once a printed token ends in '.', '!' or '?', the next
//     token stops the reply if it starts with a space; a token containing a newline stops
//     it once anything other than spaces has been printed. The stopping token is neither
//     printed nor fed, so the context ends with the reply. CHAT_MAXGEN is still a hard cap.
//   - line editing: Backspace/DEL; the up arrow recalls the previous line, other escape sequences
//     (arrow keys, function keys) are dropped.
//   - "/help" and "/reboot" are handled by cli_dispatch in helper.S before the lines below.
//   - "/context" on its own line prints the whole current context as text (decoded token by token,
//     control tokens that decode to nothing as <id>) from the token log chat_ctxlog, then ctx=.
//     It changes nothing.
//   - "/clear" on its own line empties the context (KV cache, position, history) and
//     prints "context cleared" and "ctx=0/<ctx>". Otherwise the context persists.
//     Instruct models keep the system turn's KV rows (chat_sys_check): the next turn skips
//     feeding them, with the same result.
//   - "/time" toggles a per-reply line "time: prompt P tok A ms, reply G tok B ms, T.t tok/s"
//     after ctx= (ARM generic timer). Off at boot.
//   - "/temp X" (0..2, two decimals) sets top-k sampling at temperature X (default 0.70, SAMP_TDEF;
//     "/temp 0" is greedy and calls engine_argmax exactly as before); "/topk N" (1..64, default 40)
//     sets k; "/seed N" restarts the xorshift64* sequence (seeded from cntvct_el0 at start), so a
//     seed plus the same context repeats a reply. "/temp" or "/topk" alone prints
//     "sampling temp=T topk=K" (plus " (greedy)" at 0). None of them touch the context.
//     Sampling runs after the repetition penalty (chat_pick); top-k 1 always equals greedy.
//   - "/system" prints the system prompt; "/system <text>" sets it and "/system off" removes it,
//     both empty the context (the system turn belongs at the start) and print "system prompt
//     set|off, context cleared" and ctx=0/N. Only instruct models whose template blob carries a
//     system turn (strings 4-6: system prefix, system suffix, default prompt) support it; the
//     default prompt is loaded with the model. Otherwise: "system prompt not supported by this
//     model". The prompt is fed as system prefix + text + system suffix before the first user
//     turn of a context (pos == 0); a context-full reset mid-conversation does not re-add it.
// Instruct models (header H_CHAT == 1, FEAT-005, e.g. Falcon-E-1B-Instruct): continuation models
// (H_CHAT == 0) take exactly the code path above. For an instruct model the turn text is
//   [separator, only when pos > 0] + user prefix + line + user suffix
// with the three NUL-terminated strings read from the model's template blob (H_TMPL; order
// prefix, suffix, separator; Falcon: '<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n',
// '\n'). It is encoded in one tok_encode call (added tokens are matched literally, BOS only when
// pos == 0 and the model has one), all ids are fed, then the reply is generated greedily with the
// same repetition penalty (template tokens are in the history) and NO sentence or newline stop.
// It ends when the argmax equals the eos id (neither printed nor fed) or the stop id H_STOP
// (<|im_end|>: not printed, but fed, so the context ends with it as in the chat template; the
// separator of the next turn supplies the '\n'), or after CHAT_MAXGEN_I (default 1024) tokens.
// When the cap is reached instead, the stop id is fed and listed too (-DCHAT_CAPNOSTOP: not).
// Loop guard (instruct and continuation replies): after each printed and fed token, when the last
// LOOP_N (16) generated ids equal LOOP_N consecutive ids starting earlier in the same reply, the
// reply ends as at the cap (instruct: stop id fed; -DCHAT_NOLOOP turns it off, mutation test). Esc received while a reply is generated ends it
// before the next token (continuation: as a stop; instruct: as the cap); other keys and arrow-key
// sequences are dropped (chat_escpoll).
// "CHAT gen:" lists the generated ids including that stop id. A context-full reset in the
// middle of an instruct turn drops everything before it, including the BOS and the first
// '<|im_start|>' of an earlier turn; the turn continues at position 0.
// Build flags: -DCHAT_MAXGEN=n token cap per turn (default 64); -DCHAT_MAXGEN_I=n the cap for
// instruct models (default 1024); -DCHAT_NOPEN disables the penalty, -DCHAT_NOSTOP the sentence
// stop (both for experiments); -DCHAT_NOTMPL (mutation test) sends instruct turns without the
// template; -DSAMP_MUTATE (mutation test) samples from the k least likely tokens; -DCHAT_TRACE (tests) adds "CHAT prompt: <ids>" and "CHAT gen: <ids>" lines before ctx=.
#include "model.inc"
#ifndef CHAT_MAXGEN
#define CHAT_MAXGEN 64
#endif
#ifndef CHAT_MAXGEN_I
#define CHAT_MAXGEN_I 1024
#endif
#if CHAT_MAXGEN_I > CHAT_MAXGEN
#define CHAT_GENMAX CHAT_MAXGEN_I
#else
#define CHAT_GENMAX CHAT_MAXGEN
#endif
.equ CHAT_LINE,  256
.equ CHAT_IDS,   (CHAT_LINE + 8)
.equ CHAT_TMPL_MAX, 512             // longest sum of the three template strings accepted
.equ CHAT_TEXT,  (2 * CHAT_LINE + CHAT_TMPL_MAX)   // system text + user line + template
.equ CHAT_IDS_I, (CHAT_TEXT + 8)    // ids buffer size: at most one id per text byte
.equ CHAT_DEC,   256
.equ E_V,        56                 // engine_state fields (engine.S)
.equ E_CTX,      64
.equ E_LOG,      208
.equ E_SKIPH,    496                // engine_forward skips the head (prompt tokens)
.equ CHAT_LOGMAX, 4096              // token log for /context, entries (one per context position)
.equ SAMP_KMAX,  64                 // largest /topk
.equ SAMP_KDEF,  40                 // default /topk
// Default temperature in hundredths: 70 (top-k 40 sampling, as llama.cpp-style front ends) on the
// card kernel; 0 (greedy) in -DCHAT_TRACE test kernels, whose replies are compared with the greedy
// simulation. -DSAMP_TDEF=N overrides it (0 = greedy).
#ifndef SAMP_TDEF
#ifdef CHAT_TRACE
#define SAMP_TDEF 0
#else
#define SAMP_TDEF 70
#endif
#endif
.equ CHAT_HIST,  64                 // repetition penalty window, tokens (power of two)
.equ LOOP_N,     16                 // loop guard: a reply ends when its last LOOP_N ids repeat
.equ PEN_1_1,    0x3F8CCCCD         // 1.1f
.equ SYS_IDS,    512                // longest system part kept in the system-turn cache, ids
.global chat_main
.section .text
#ifdef CHAT_TRACE
// Test kernels read the two generation caps at run time: a block at RAM_END - 0x10000 put there
// by the QEMU loader (tools/chat_test.py): u64 "CHATCFG1", u32 maxgen, u32 maxgen_i. Without the
// magic the compile-time CHAT_MAXGEN / CHAT_MAXGEN_I apply. Values are clamped to CHAT_GENMAX.
.equ CHATCFG_ADDR, (RAM_END - 0x10000)
chat_cfg:
    ldr     x1, =chat_maxgen
    mov     x2, #CHAT_MAXGEN
    mov     x3, #CHAT_MAXGEN_I
    ldr     x0, =CHATCFG_ADDR
    ldr     x4, [x0]
    ldr     x5, =0x3147464354414843 // "CHATCFG1"
    cmp     x4, x5
    b.ne    1f
    ldp     w2, w3, [x0, #8]
    mov     x6, #CHAT_GENMAX
    cmp     x2, x6
    csel    x2, x2, x6, ls
    cmp     x3, x6
    csel    x3, x3, x6, ls
1:  stp     x2, x3, [x1]            // chat_maxgen, chat_maxgen_i
    ret
#endif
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
    ldr     x0, =chat_sys_pos       // position 0 is overwritten: system-turn cache gone
    stp     xzr, xzr, [x0]          // chat_sys_pos, chat_sys_pend
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 9f
    mov     x21, #0
    ldr     x1, =chat_hist_n
    str     xzr, [x1]
1:  mov     w0, w19
    mov     w1, w21
    bl      engine_forward
    cbz     x0, 9f
    cmp     x21, #CHAT_LOGMAX       // token log for /context, indexed by position
    b.hs    3f
    ldr     x5, =chat_ctxlog
    str     w19, [x5, x21, lsl #2]
3:  add     x21, x21, #1
    ldr     x1, =chat_hist_n        // history ring: last CHAT_HIST fed tokens
    ldr     x2, [x1]
    and     x3, x2, #(CHAT_HIST - 1)
    ldr     x4, =chat_hist
    str     w19, [x4, x3, lsl #2]
    add     x2, x2, #1
    str     x2, [x1]
    b       2f
9:  mov     x0, #0
2:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_feed4(x0 = 4 ids, x1 = 1 if the logits of the last are wanted) -> x0 = logits (or 1), 0 on
// error, -1 when engine_prefill4 cannot take them (the context would fill inside the chunk, or the
// model has float activations): then the caller feeds them one by one with chat_feed. Same effect
// on x21 (pos), the token log and the history as four chat_feed calls. Uses x20, x21.
chat_feed4:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x22, [sp, #16]
    mov     x19, x0
    ldr     x2, [x20, #E_CTX]
    add     x3, x21, #4
    cmp     x3, x2
    b.hi    8f
    mov     x2, x1
    mov     w1, w21
    bl      engine_prefill4
    cbz     x0, 8f
    mov     x22, x0
    mov     x4, #0
1:  ldr     w5, [x19, x4, lsl #2]
    cmp     x21, #CHAT_LOGMAX       // token log for /context, indexed by position
    b.hs    2f
    ldr     x6, =chat_ctxlog
    str     w5, [x6, x21, lsl #2]
2:  add     x21, x21, #1
    ldr     x1, =chat_hist_n        // history ring: last CHAT_HIST fed tokens
    ldr     x2, [x1]
    and     x3, x2, #(CHAT_HIST - 1)
    ldr     x6, =chat_hist
    str     w5, [x6, x3, lsl #2]
    add     x2, x2, #1
    str     x2, [x1]
    add     x4, x4, #1
    cmp     x4, #4
    b.lo    1b
    mov     x0, x22
    b       9f
8:  mov     x0, #-1
9:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_cat(x0 = dst, x1 = src, x2 = len) -> x0 = dst + len. Clobbers x1-x3.
chat_cat:
1:  cbz     x2, 2f
    ldrb    w3, [x1], #1
    strb    w3, [x0], #1
    sub     x2, x2, #1
    b       1b
2:  ret
// chat_penalize(): applies the repetition penalty to the current logits, once per distinct
// token in the history. Uses x20 = engine_state. Clobbers x0-x7, s0, s1.
chat_penalize:
    ldr     x0, [x20, #E_LOG]
    ldr     x1, [x20, #E_V]
    ldr     x2, =chat_hist
    ldr     x3, =chat_hist_n
    ldr     x3, [x3]
    mov     x4, #CHAT_HIST
    cmp     x3, x4
    csel    x3, x3, x4, lo          // valid entries = min(fed, CHAT_HIST)
    ldr     w5, =PEN_1_1
    fmov    s1, w5
    mov     x4, #0
1:  cmp     x4, x3
    b.hs    9f
    ldr     w5, [x2, x4, lsl #2]
    mov     x6, #0
2:  cmp     x6, x4                  // already handled earlier in the window?
    b.hs    3f
    ldr     w7, [x2, x6, lsl #2]
    cmp     w7, w5
    b.eq    5f
    add     x6, x6, #1
    b       2b
3:  cmp     x5, x1
    b.hs    5f
    ldr     s0, [x0, x5, lsl #2]
    fcmp    s0, #0.0
    b.gt    4f
    fmul    s0, s0, s1
    b       6f
4:  fdiv    s0, s0, s1
6:  str     s0, [x0, x5, lsl #2]
5:  add     x4, x4, #1
    b       1b
9:  ret
// chat_escpoll -> w0 = 1 when Esc on its own was received since the last call. Reads every waiting
// byte (other keys are dropped). After an Esc it waits up to 10 ms for a following byte: '[' or
// 'O' starts an arrow or function key sequence (ESC [ A ...), which is read to its final byte
// (0x40..0x7E) and ignored. Clobbers x0-x5.
chat_escpoll:
    stp     x29, x30, [sp, #-16]!
    mov     x5, #0                  // result
1:  bl      uart_poll
    tbnz    w0, #31, 9f             // nothing (more) waiting
    cmp     w0, #27
    b.ne    1b
    mrs     x3, cntfrq_el0
    mov     x4, #100
    udiv    x3, x3, x4              // 10 ms in ticks
    isb
    mrs     x4, cntvct_el0
    add     x4, x4, x3              // deadline
2:  bl      uart_poll
    tbz     w0, #31, 3f
    isb
    mrs     x3, cntvct_el0
    cmp     x3, x4
    b.lo    2b
    mov     x5, #1                  // Esc alone
    b       1b
3:  cmp     w0, #'['
    b.eq    4f
    cmp     w0, #'O'
    b.eq    4f
    mov     x5, #1                  // Esc, then some other key: still an Esc
    cmp     w0, #27
    b.ne    1b
    b       2b                      // another Esc: look at what follows it
4:  isb                             // sequence: read up to the final byte (or 10 ms of silence)
    mrs     x4, cntvct_el0
    mrs     x3, cntfrq_el0
    lsr     x3, x3, #7
    add     x4, x4, x3
5:  bl      uart_poll
    tbz     w0, #31, 6f
    isb
    mrs     x3, cntvct_el0
    cmp     x3, x4
    b.lo    5b
    b       1b
6:  cmp     w0, #0x40
    b.lo    5b
    b       1b
9:  mov     w0, w5
    ldp     x29, x30, [sp], #16
    ret
// chat_loopchk(x0 = gen ids, x1 = n) -> w0 = 1 when the last LOOP_N ids equal LOOP_N consecutive
// ids that start earlier in the same reply (gen[j..j+LOOP_N) == gen[n-LOOP_N..n), j < n-LOOP_N).
// Clobbers x0-x7.
chat_loopchk:
    cmp     x1, #(LOOP_N + 1)
    b.lo    8f
    sub     x2, x1, #LOOP_N         // tail start
    add     x2, x0, x2, lsl #2
    mov     x3, x0                  // candidate start
1:  cmp     x3, x2
    b.hs    8f
    mov     x4, #0
2:  ldr     w5, [x3, x4, lsl #2]
    ldr     w6, [x2, x4, lsl #2]
    cmp     w5, w6
    b.ne    3f
    add     x4, x4, #1
    cmp     x4, #LOOP_N
    b.lo    2b
    mov     w0, #1
    ret
3:  add     x3, x3, #4
    b       1b
8:  mov     w0, #0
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
// System-turn KV cache. A pos-0 instruct turn with a system prompt starts with the ids of
// [BOS] + system prefix + text + system suffix. The first time, chat_sys_check encodes that part
// alone (chat_sys_ids) and, when the turn's ids start with exactly those ids, arms a snapshot
// (chat_sys_pend); chat_sys_snap then records the position and the penalty history after they are
// fed. /clear keeps KV rows 0..chat_sys_pos-1 (engine_init does not touch KV memory), so the next
// pos-0 turn whose ids start with the same chat_sys_ids skips feeding them: position, history and
// logits continue exactly as if they had been fed again (same ids, same positions, same KV rows).
// A context-full reset and /system drop the cache.
// chat_sys_check(x0 = ids, x1 = count) -> x0 = ids to skip (0: feed all). Only acts while
// chat_sys_try is set (cleared here).
chat_sys_check:
    ldr     x2, =chat_sys_try
    ldr     x3, [x2]
    str     xzr, [x2]
    cbz     x3, 98f
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldr     x2, =chat_sys_pos
    ldr     x21, [x2]
    cbz     x21, 20f
    cmp     x21, x20                // cached: the turn must start with chat_sys_ids
    b.hs    20f
    mov     x0, x19
    mov     x1, x21
    bl      chat_sys_same
    cbz     x0, 20f
    ldr     x0, =chat_hist_n        // restore the history as it was after the system turn
    ldr     x1, =chat_sys_hn
    ldr     x1, [x1]
    str     x1, [x0]
    ldr     x0, =chat_hist
    ldr     x1, =chat_sys_hist
    mov     x2, #(CHAT_HIST * 4)
    bl      chat_cat
    mov     x0, x21
    b       90f
20: ldr     x0, =chat_sys_pos       // (re)build: encode the system part alone
    stp     xzr, xzr, [x0]
    ldr     x0, =chat_text
    ldr     x1, =chat_sys_tlen
    ldr     x1, [x1]
    ldr     x2, =chat_sys_ids
    mov     x3, #SYS_IDS
    mov     w4, #1
    bl      tok_encode
    cmp     x0, #0
    b.le    89f
    cmp     x0, x20
    b.hs    89f
    mov     x21, x0
    mov     x0, x19
    mov     x1, x21
    bl      chat_sys_same
    cbz     x0, 89f
    ldr     x0, =chat_sys_pend
    str     x21, [x0]
89: mov     x0, #0
90: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
98: mov     x0, #0
    ret
// chat_sys_same(x0 = ids, x1 = n) -> x0 = 1 when ids[0..n) == chat_sys_ids[0..n). Clobbers x0-x4.
chat_sys_same:
    ldr     x2, =chat_sys_ids
1:  cbz     x1, 2f
    ldr     w3, [x0], #4
    ldr     w4, [x2], #4
    cmp     w3, w4
    b.ne    3f
    sub     x1, x1, #1
    b       1b
2:  mov     x0, #1
    ret
3:  mov     x0, #0
    ret
// chat_sys_snap: the armed system part has just been fed (x21 = position after it). Records the
// cache when the turn started at position 0 without a reset (x21 == x25). Clobbers x0-x3.
chat_sys_snap:
    ldr     x0, =chat_sys_pend
    ldr     x1, [x0]
    str     xzr, [x0]
    cmp     x1, x21
    b.ne    9f
    stp     x29, x30, [sp, #-16]!
    ldr     x0, =chat_sys_hn
    ldr     x2, =chat_hist_n
    ldr     x2, [x2]
    str     x2, [x0]
    ldr     x0, =chat_sys_pos
    str     x21, [x0]
    ldr     x0, =chat_sys_hist
    ldr     x1, =chat_hist
    mov     x2, #(CHAT_HIST * 4)
    bl      chat_cat
    ldp     x29, x30, [sp], #16
9:  ret
chat_main:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
#ifdef CHAT_TRACE
    bl      chat_cfg
#endif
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
    bl      chat_tmpl_setup
    cbnz    w0, 92f
    bl      chat_status
    ldr     x27, =chat_ids_buf
    ldr     x28, =chat_gen_buf
    bl      chat_samp_init
10: ldr     x0, =chat_raw          // a /paste turn is over
    str     wzr, [x0]
    bl      model_name              // "falcon> " etc. for the four known models, "> " otherwise
    cbz     x0, 101f
    bl      uart_puts
101: adr    x0, m_prompt
    bl      uart_puts
    // read a line
    ldr     x23, =chat_line
    mov     x22, #0                 // length
11: bl      uart_getc
    cmp     w0, #27
    b.eq    120f                    // ESC: arrow keys and other escape sequences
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
    // ESC [ or ESC O, parameter bytes, one final byte 0x40..0x7E. Up (A) replaces the line with
    // the previous one; every other sequence is dropped.
120: bl     uart_getc
    cmp     w0, #'['
    b.eq    121f
    cmp     w0, #'O'
    b.ne    11b
121: bl     uart_getc
    cmp     w0, #0x40
    b.lo    121b
    cmp     w0, #'A'
    b.ne    11b
122: cbz    x22, 123f               // erase the current line on the terminal
    sub     x22, x22, #1
    adr     x0, m_bs
    bl      uart_puts
    b       122b
123: ldr    x0, =chat_prev_n
    ldr     x0, [x0]
    cbz     x0, 11b
125: ldr    x1, =chat_prev_n
    ldr     x1, [x1]
    cmp     x22, x1
    b.hs    11b
    ldr     x1, =chat_prev
    ldrb    w0, [x1, x22]
    strb    w0, [x23, x22]
    add     x22, x22, #1
    bl      uart_putc
    b       125b
14: adr     x0, m_nl
    bl      uart_puts
    // drop trailing spaces, so "/time " is still a command (and prompts carry no trailing blank)
15: cbz     x22, 10b
    sub     x2, x22, #1
    ldrb    w3, [x23, x2]
    cmp     w3, #' '
    b.ne    16f
    mov     x22, x2
    b       15b
16: ldr     x0, =chat_prev          // keep the line for the up arrow
    mov     x1, x23
    mov     x2, x22
    bl      chat_cat
    ldr     x0, =chat_prev_n
    str     x22, [x0]
    cmp     x22, #6                 // "/paste [N]": raw continuation block (editor completion)
    b.lo    165f
    ldr     x0, =chat_rawmax
    str     xzr, [x0]
    b.eq    164f
    ldrb    w0, [x23, #6]           // "/paste N": N = reply cap in tokens (1..CHAT_GENMAX)
    cmp     w0, #' '
    b.ne    165f
    add     x0, x23, #7
    sub     x1, x22, #7
    bl      chat_parse_num
    cbnz    w1, 165f
    cbnz    w2, 165f
    mov     x1, #100
    udiv    x0, x0, x1
    cbz     x0, 165f
    cmp     x0, #CHAT_GENMAX
    b.hi    165f
    ldr     x1, =chat_rawmax
    str     x0, [x1]
164: ldr    w0, [x23]
    ldr     w1, =0x7361702f         // "/pas"
    cmp     w0, w1
    b.ne    165f
    ldrh    w0, [x23, #4]
    mov     w1, #0x6574             // "te"
    cmp     w0, w1
    b.eq    300f
165:
    mov     x0, x23                 // /help, /reboot (helper.S)
    mov     x1, x22
    bl      cli_dispatch
    cbnz    w0, 10b
    mov     x0, x23                 // /temp, /topk, /seed (sampler)
    mov     x1, x22
    bl      chat_samp_cmd
    cbz     w0, 17f
    bl      chat_status
    b       10b
17:
    // "/clear": empty the context
    cmp     x22, #6
    b.ne    46f
    adr     x1, s_clear
    mov     x2, #0
41: ldrb    w3, [x23, x2]
    ldrb    w4, [x1, x2]
    cmp     w3, w4
    b.ne    46f
    add     x2, x2, #1
    cmp     x2, #6
    b.lo    41b
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 91f
    mov     x21, #0
    ldr     x0, =chat_hist_n
    str     xzr, [x0]
    adr     x0, m_cleared
    bl      uart_puts
    bl      chat_status
    b       10b
    // "/context": print every token of the current context as text (tokens that decode to
    // nothing, e.g. control tokens, print as <id>); the context itself is not changed
46: cmp     x22, #8
    b.ne    48f
    adr     x1, s_context
    mov     x2, #0
47: ldrb    w3, [x23, x2]
    ldrb    w4, [x1, x2]
    cmp     w3, w4
    b.ne    48f
    add     x2, x2, #1
    cmp     x2, #8
    b.lo    47b
    adr     x0, m_ctxh1
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    adr     x0, m_ctxh2
    bl      uart_puts
    mov     x24, #0
56: cmp     x24, x21
    b.hs    59f
    cmp     x24, #CHAT_LOGMAX
    b.hs    59f
    ldr     x1, =chat_ctxlog
    ldr     w25, [x1, x24, lsl #2]
    mov     w0, w25
    ldr     x1, =chat_dec
    mov     x2, #CHAT_DEC
    bl      tok_decode
    cmp     x0, #0
    b.le    57f
    mov     x26, x0
    ldr     x19, =chat_dec
55: ldrb    w0, [x19], #1
    bl      uart_putc_text
    subs    x26, x26, #1
    b.ne    55b
    b       58f
57: mov     w0, #'<'
    bl      uart_putc
    mov     w0, w25
    bl      uart_put_dec
    mov     w0, #'>'
    bl      uart_putc
58: add     x24, x24, #1
    b       56b
59: adr     x0, m_ctxend
    bl      uart_puts
    bl      chat_status
    b       10b
    // "/time": toggle the per-reply timing line (prompt and reply time from the ARM generic timer)
48: cmp     x22, #5
    b.ne    65f
    adr     x1, s_time
    mov     x2, #0
66: ldrb    w3, [x23, x2]
    ldrb    w4, [x1, x2]
    cmp     w3, w4
    b.ne    65f
    add     x2, x2, #1
    cmp     x2, #5
    b.lo    66b
    ldr     x0, =chat_timing
    ldr     w1, [x0]
    eor     w1, w1, #1
    str     w1, [x0]
    adr     x0, m_timeoff
    adr     x2, m_timeon
    cmp     w1, #0
    csel    x0, x2, x0, ne
    bl      uart_puts
    bl      chat_status
    b       10b
    // "/system", "/system <text>", "/system off" (x23 = line, x22 = length)
65: cmp     x22, #7
    b.lo    40f
    adr     x1, s_system
    mov     x2, #0
49: ldrb    w3, [x23, x2]
    ldrb    w4, [x1, x2]
    cmp     w3, w4
    b.ne    40f
    add     x2, x2, #1
    cmp     x2, #7
    b.lo    49b
    mov     x25, #0                 // argument length (0: show)
    cmp     x22, #7
    b.eq    50f
    ldrb    w3, [x23, #7]
    cmp     w3, #' '
    b.ne    40f                     // "/systemX": ordinary text
    sub     x25, x22, #8
50: ldr     x0, =chat_has_sys
    ldr     w0, [x0]
    cbz     w0, 53f
    cbnz    x25, 55f
    adr     x0, m_sys               // show
    bl      uart_puts
    ldr     x0, =chat_sys_len
    ldr     x25, [x0]
    cbz     x25, 52f
    ldr     x24, =chat_sys
51: ldrb    w0, [x24], #1
    bl      uart_putc
    subs    x25, x25, #1
    b.ne    51b
    b       54f
52: adr     x0, m_sysnone
    bl      uart_puts
54: adr     x0, m_nl
    bl      uart_puts
    bl      chat_status
    b       10b
53: adr     x0, m_sysns
    bl      uart_puts
    bl      chat_status
    b       10b
55: add     x24, x23, #8            // argument
    adr     x26, m_sysoff
    mov     x2, #0                  // new length
    cmp     x25, #3                 // "off"?
    b.ne    56f
    ldrb    w3, [x24]
    cmp     w3, #'o'
    b.ne    56f
    ldrb    w3, [x24, #1]
    cmp     w3, #'f'
    b.ne    56f
    ldrb    w3, [x24, #2]
    cmp     w3, #'f'
    b.eq    57f
56: adr     x26, m_sysset
    ldr     x0, =chat_sys
    mov     x1, x24
    mov     x2, x25
    bl      chat_cat
    mov     x2, x25
57: ldr     x0, =chat_sys_len
    str     x2, [x0]
    ldr     x0, =chat_sys_pos       // other system text: drop the system-turn cache
    stp     xzr, xzr, [x0]
    ldr     x0, =model_state        // empty the context, as /clear
    bl      engine_init
    cbnz    w0, 91f
    mov     x21, #0
    ldr     x0, =chat_hist_n
    str     xzr, [x0]
    mov     x0, x26
    bl      uart_puts
    bl      chat_status
    b       10b
40: ldr     x0, =chat_kind
    ldr     w0, [x0]
    cbnz    w0, 60f                 // instruct model: build the templated turn text
    // encode
    mov     x0, x23
    mov     x1, x22
    mov     x2, x27
    mov     x3, #CHAT_IDS
44: cmp     x21, #0
    cset    w4, eq                  // BOS only on an empty context
    bl      tok_encode
    cmp     x0, #0
    b.gt    15f
    adr     x0, m_encfail
    bl      uart_puts
    b       10b
15: mov     x24, x0                 // prompt token count
    bl      chat_t_start            // /time: start of the turn
#ifdef CHAT_TRACE
    adr     x0, m_tp
    bl      uart_puts
    mov     x0, x27
    mov     x1, x24
    bl      chat_ids
    adr     x0, m_nl
    bl      uart_puts
#endif
    mov     x0, x27
    mov     x1, x24
    bl      chat_sys_check          // ids already in the KV cache (system turn), 0 if none
    mov     x25, x0
#ifndef SYSC_MUTATE                     // mutation: position not advanced past the cached ids
    add     x21, x21, x0            // skipped ids only happen at position 0
#endif
    sub     x1, x24, x0
    ldr     x2, =chat_tbuf          // /time counts the ids actually fed
    str     x1, [x2, #16]
    mov     x26, #0                 // logits
    // Prompt ids: chunks of 4 through chat_feed4 (engine_prefill4, logits only when the chunk
    // ends the prompt) unless the system-turn snapshot point falls inside the chunk; the others
    // one by one with the head skipped except for the last id. -DCHAT_NOPREFILL: one by one.
16: sub     x0, x24, x25
#ifndef CHAT_NOPREFILL
    cmp     x0, #4
    b.lo    161f
    ldr     x1, =chat_sys_pend
    ldr     x1, [x1]
    cbz     x1, 162f
    cmp     x1, x25
    b.ls    162f
    add     x2, x25, #4
    cmp     x1, x2
    b.lo    161f                    // the snapshot is due inside this chunk
162: cmp    x0, #4
    cset    x1, eq
    add     x0, x27, x25, lsl #2
    bl      chat_feed4
    cbz     x0, 80f
    cmn     x0, #1
    b.eq    161f
    add     x25, x25, #4
    b       163f
#endif
161: add    x1, x25, #1
    cmp     x1, x24
    cset    x1, lo
    str     x1, [x20, #E_SKIPH]
    ldr     w0, [x27, x25, lsl #2]
    bl      chat_feed
    cbz     x0, 80f
    add     x25, x25, #1
163: ldr    x1, =chat_sys_pend
    ldr     x1, [x1]
    cmp     x25, x1
    b.ne    18f
    bl      chat_sys_snap
18: cmp     x25, x24
    b.lo    16b
    str     xzr, [x20, #E_SKIPH]
    bl      chat_t_mid              // /time: prompt fed
    ldr     x0, =chat_kind
    ldr     w0, [x0]
    ldr     x1, =chat_raw           // /paste: continuation rules for every model
    ldr     w1, [x1]
    cbnz    w1, 171f
    cbnz    w0, 70f                 // instruct model: its own generation loop
171:
    // generate
    mov     x25, #0                 // generated count
    mov     x19, #0                 // non-space bytes printed this turn
    mov     x22, #0                 // 1 when the last printed token ended a sentence
17:
#ifdef CHAT_TRACE
    ldr     x9, =chat_maxgen
    ldr     x9, [x9]
#else
    mov     x9, #CHAT_MAXGEN
#endif
    ldr     x10, =chat_raw          // "/paste N": N tokens at most
    ldr     w11, [x10]
    cbz     w11, 172f
    ldr     x11, [x10, #8]          // chat_rawmax
    cbz     x11, 172f
    mov     x9, x11
172: cmp    x25, x9
    b.hs    20f
    bl      chat_escpoll            // Esc ends the reply
    cbnz    w0, 20f
#ifndef CHAT_NOPEN
    bl      chat_penalize
#endif
    bl      chat_pick               // greedy (temp 0) or top-k sampling
    mov     w24, w0
    ldr     x1, =model_state
    ldr     w2, [x1, #S_EOS]
    cmp     w24, w2
    b.eq    20f
    mov     w0, w24
    ldr     x1, =chat_dec
    mov     x2, #CHAT_DEC
    bl      tok_decode
    cmp     x0, #0
    csel    x26, x0, xzr, gt        // decoded bytes, 0 if none
#ifndef CHAT_NOSTOP
    cbz     x26, 30f
    ldr     x23, =chat_dec
    cbz     x19, 32f                // newline stops only after printed text
    mov     x1, #0
31: ldrb    w2, [x23, x1]
    cmp     w2, #'\n'
    b.eq    20f
    add     x1, x1, #1
    cmp     x1, x26
    b.lo    31b
32: cbz     x22, 30f                // sentence ended and this token starts a new word
    ldrb    w2, [x23]
    cmp     w2, #' '
    b.eq    20f
30:
#endif
    str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
    cbz     x26, 19f
    ldr     x23, =chat_dec
18: ldrb    w0, [x23], #1
    cmp     w0, #' '
    cinc    x19, x19, hi
    bl      uart_putc_text
    subs    x26, x26, #1
    b.ne    18b
    ldurb   w0, [x23, #-1]
    mov     x22, #1
    cmp     w0, #'.'
    b.eq    19f
    cmp     w0, #'!'
    b.eq    19f
    cmp     w0, #'?'
    b.eq    19f
    mov     x22, #0
19: mov     w0, w24
    bl      chat_feed
    cbz     x0, 80f
#ifndef CHAT_NOLOOP
    mov     x0, x28
    mov     x1, x25
    bl      chat_loopchk            // the reply repeats itself: end it (the token stays fed)
    cbnz    w0, 20f
#endif
    b       17b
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
    mov     x0, x25
    bl      chat_t_report           // /time: one line after the status, when on
    ldr     x23, =chat_line
    b       10b
80: adr     x0, m_fwdfail
    bl      uart_puts
    b       10b
    // "/paste [N]": prints PASTE-READY, reads a raw block (no echo; tab kept; CR, LF, CR LF -> '\n';
    // other control bytes dropped) until a line that is exactly "/end", appends it to the context
    // (no clear: the client sends /clear when it wants a fresh start), prints PASTE-BEGIN and
    // continues it as plain text with the continuation rules (no template; ends at a newline after
    // text, a sentence end, eos, or N tokens, default CHAT_MAXGEN), then ctx= as usual. For editor
    // completion (tools/zero_complete_server.py).
300: adr    x0, m_pready
    bl      uart_puts
    ldr     x23, =chat_text
    mov     x22, #0                 // bytes stored
    mov     x25, #0                 // chars of "/end" matched on this line (255: no match)
    mov     w26, #0                 // previous byte was CR
    mov     x24, #0                 // block longer than the buffer
301: bl     uart_getc
    mov     w1, w26
    mov     w26, #0
    cmp     w0, #'\n'
    b.ne    302f
    cbnz    w1, 301b                // LF right after CR: same newline
    b       304f
302: cmp    w0, #'\r'
    b.ne    303f
    mov     w26, #1
    b       304f
303: cmp    w0, #9
    b.eq    305f
    cmp     w0, #32
    b.lo    301b
    cmp     w0, #127
    b.eq    301b
305: cmp    x25, #4
    b.hs    306f
    adr     x1, s_pend
    ldrb    w2, [x1, x25]
    cmp     w0, w2
    b.ne    306f
    add     x25, x25, #1
    b       308f
306: mov    x25, #255
    b       308f
304: cmp    x25, #4
    b.eq    310f
    mov     x25, #0
    mov     w0, #'\n'
308: mov    x1, #(CHAT_TEXT - 8)
    cmp     x22, x1
    b.hs    309f
    strb    w0, [x23, x22]
    add     x22, x22, #1
    b       301b
309: mov    x24, #1
    b       301b
310: cbnz   x24, 312f
    sub     x22, x22, #4            // drop "/end" and the newline before it
    cbz     x22, 311f
    sub     x22, x22, #1
311: cbz    x22, 10b
    // the block is appended to the context (send /clear first for a fresh start); BOS only at
    // position 0, as for any turn
    ldr     x0, =chat_sys_pos       // the context is no longer a chat: system-turn cache gone
    stp     xzr, xzr, [x0]
    ldr     x0, =chat_raw
    mov     w1, #1
    str     w1, [x0]
    adr     x0, m_pbegin
    bl      uart_puts
    mov     x0, x23
    mov     x1, x22
    mov     x2, x27
    mov     x3, #CHAT_IDS_I
    b       44b
312: adr    x0, m_plong
    bl      uart_puts
    b       10b
    // instruct turn text: [separator] + prefix + line + suffix (x23 = line, x22 = length)
60: ldr     x0, =chat_text
    mov     x15, x0
#ifndef CHAT_NOTMPL
    ldr     x13, =chat_tp
    ldr     x14, =chat_tl
    cbz     x21, 63f
    ldr     x1, [x13, #16]
    ldr     x2, [x14, #16]
    bl      chat_cat
    b       61f
63:
#ifndef CHAT_NOSYS
    ldr     x9, =chat_has_sys       // empty context: system turn first, if any
    ldr     w9, [x9]
    cbz     w9, 61f
    ldr     x9, =chat_sys_len
    ldr     x9, [x9]
    cbz     x9, 61f
    ldr     x1, [x13, #24]
    ldr     x2, [x14, #24]
    bl      chat_cat
    ldr     x1, =chat_sys
    ldr     x9, =chat_sys_len
    ldr     x2, [x9]
    bl      chat_cat
    ldr     x1, [x13, #32]
    ldr     x2, [x14, #32]
    bl      chat_cat
    sub     x9, x0, x15             // system part bytes (system-turn cache)
    ldr     x10, =chat_sys_tlen
    str     x9, [x10]
    mov     x9, #1
    ldr     x10, =chat_sys_try
    str     x9, [x10]
#endif
61: ldr     x1, [x13]
    ldr     x2, [x14]
    bl      chat_cat
#endif
    mov     x1, x23
    mov     x2, x22
    bl      chat_cat
#ifndef CHAT_NOTMPL
    ldr     x1, [x13, #8]
    ldr     x2, [x14, #8]
    bl      chat_cat
#endif
    sub     x1, x0, x15
    mov     x0, x15
    mov     x2, x27
    mov     x3, #CHAT_IDS_I
    b       44b
    // instruct generation: stop at eos (not fed) or the stop id (fed, not printed)
70: mov     x25, #0
71:
#ifdef CHAT_TRACE
    ldr     x9, =chat_maxgen_i
    ldr     x9, [x9]
    cmp     x25, x9
#else
    cmp     x25, #CHAT_MAXGEN_I
#endif
    b.hs    75f
    bl      chat_escpoll            // Esc ends the reply like the cap (stop id fed)
    cbnz    w0, 75f
#ifndef CHAT_NOPEN
    bl      chat_penalize
#endif
    bl      chat_pick               // greedy (temp 0) or top-k sampling
    mov     w24, w0
    ldr     x1, =model_state
    ldr     w2, [x1, #S_EOS]
    cmp     w24, w2
    b.eq    20b
    ldr     x1, =chat_stop
    ldr     w2, [x1]
    cmp     w24, w2
    b.ne    72f
    str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
    mov     w0, w24
    bl      chat_feed
    cbz     x0, 80b
    b       20b
72: mov     w0, w24
    ldr     x1, =chat_dec
    mov     x2, #CHAT_DEC
    bl      tok_decode
    cmp     x0, #0
    csel    x26, x0, xzr, gt
    str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
    ldr     x23, =chat_dec
73: cbz     x26, 74f
    ldrb    w0, [x23], #1
    bl      uart_putc_text
    sub     x26, x26, #1
    b       73b
74: mov     w0, w24
    bl      chat_feed
    cbz     x0, 80b
#ifndef CHAT_NOLOOP
    mov     x0, x28
    mov     x1, x25
    bl      chat_loopchk            // the reply repeats itself: end it like the cap
    cbnz    w0, 75f
#endif
    b       71b
    // cap reached without a stop: feed the stop id (when the model has one) so the context ends
    // as after a natural stop; the next turn's separator supplies the '\n'. -DCHAT_CAPNOSTOP
    // (mutation test) keeps the old behaviour.
75:
#ifndef CHAT_CAPNOSTOP
    ldr     x1, =chat_stop
    ldrsw   x2, [x1]
    tbnz    x2, #63, 20b            // no stop id
    mov     w24, w2
    str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
    mov     w0, w24
    bl      chat_feed
    cbz     x0, 80b
#endif
    b       20b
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
92: adr     x0, m_tmplfail
    bl      uart_puts
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// chat_tmpl_setup() -> w0 = 0, or 1 when the template is too long. Reads H_CHAT, H_STOP and the
// template blob from the model file into chat_kind, chat_stop, chat_tp, chat_tl: NUL-terminated
// strings prefix, suffix, separator (model_check guarantees these three), then optionally system
// prefix, system suffix and the default system prompt. With all six, chat_has_sys = 1 and the
// default prompt is copied to chat_sys. Strings never run past H_TMPLSZ.
chat_tmpl_setup:
    ldr     x0, =model_state
    ldr     x1, [x0, #S_BASE]
    ldr     w2, [x1, #H_CHAT]
    ldr     x3, =chat_kind
    str     w2, [x3]
    mov     w0, #0
    cbz     w2, 9f
    ldr     w4, [x1, #H_STOP]
    ldr     x3, =chat_stop
    str     w4, [x3]
    ldr     x5, [x1, #H_TMPL]
    ldr     x11, [x1, #H_TMPLSZ]
    add     x5, x1, x5
    add     x11, x5, x11            // end of the blob
    ldr     x6, =chat_tp
    ldr     x7, =chat_tl
    mov     x8, #0                  // string index
    mov     x12, #0                 // total length of strings 0-4
1:  cmp     x5, x11
    b.hs    4f
    mov     x9, #0
2:  add     x16, x5, x9
    cmp     x16, x11
    b.hs    4f                      // unterminated: ignore it
    ldrb    w10, [x16]
    cbz     w10, 3f
    add     x9, x9, #1
    b       2b
3:  str     x5, [x6, x8, lsl #3]
    str     x9, [x7, x8, lsl #3]
    cmp     x8, #5
    b.hs    31f
    add     x12, x12, x9
31: add     x5, x5, x9
    add     x5, x5, #1
    add     x8, x8, #1
    cmp     x8, #6
    b.lo    1b
4:  ldr     x3, =chat_sys_len
    str     xzr, [x3]
    cmp     x8, #6
    cset    w10, hs
    ldr     x3, =chat_has_sys
    str     w10, [x3]
    cbz     w10, 5f
    ldr     x9, [x7, #40]           // default system prompt
    cmp     x9, #(CHAT_LINE - 1)
    b.hi    6f
    ldr     x13, [x6, #40]
    ldr     x14, =chat_sys
    mov     x15, #0
7:  cmp     x15, x9
    b.hs    8f
    ldrb    w10, [x13, x15]
    strb    w10, [x14, x15]
    add     x15, x15, #1
    b       7b
8:  ldr     x3, =chat_sys_len
    str     x9, [x3]
5:  cmp     x12, #CHAT_TMPL_MAX
    cset    w0, hi
9:  ret
6:  mov     w0, #1
    ret
// Timing (/time). chat_t_start / chat_t_mid record cntvct_el0 at the start of a turn and after the
// prompt tokens are fed; chat_t_report(x0 = generated tokens) prints, when /time is on,
// "time: prompt <P> tok <A> ms, reply <G> tok <B> ms, <T.t> tok/s" (T = reply tokens per second).
// The prompt count is saved by chat_t_start from x24. Clobbers x0-x12.
chat_t_start:
    ldr     x0, =eng_prof           // engine profile counters (engine.S)
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    stp     xzr, xzr, [x0, #32]
    isb
    mrs     x0, cntvct_el0
    ldr     x1, =chat_tbuf
    str     x0, [x1]
    str     x24, [x1, #16]
    ret
chat_t_mid:
    isb
    mrs     x0, cntvct_el0
    ldr     x1, =chat_tbuf
    str     x0, [x1, #8]
    ret
chat_t_report:
    ldr     x1, =chat_timing
    ldr     w1, [x1]
    cbz     w1, 9f
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0                 // reply tokens
    isb
    mrs     x20, cntvct_el0
    ldr     x1, =chat_tbuf
    ldr     x21, [x1]               // start
    ldr     x22, [x1, #8]           // prompt fed
    adr     x0, m_tp1
    bl      uart_puts
    ldr     x1, =chat_tbuf
    ldr     w0, [x1, #16]
    bl      uart_put_dec
    adr     x0, m_tp2
    bl      uart_puts
    sub     x0, x22, x21
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_tp3
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    adr     x0, m_tp2
    bl      uart_puts
    sub     x0, x20, x22
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_tp4
    bl      uart_puts
    sub     x1, x20, x22            // reply ticks
    mov     x0, #0
    cbz     x1, 1f
    mrs     x2, cntfrq_el0
    mov     x3, #10
    mul     x0, x19, x3
    mul     x0, x0, x2
    udiv    x0, x0, x1              // tenths of tokens per second
1:  mov     x3, #10
    udiv    x21, x0, x3
    msub    x22, x21, x3, x0
    mov     w0, w21
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    mov     w0, w22
    bl      uart_put_dec
    adr     x0, m_tp5
    bl      uart_puts
    // "prof: forward F ms = ternary A + attention B + head C + rest D, outside forward E ms"
    ldr     x19, =eng_prof
    adr     x0, m_pf0
    bl      uart_puts
    ldr     x0, [x19]
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf1
    bl      uart_puts
    ldr     x0, [x19, #8]
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf2
    bl      uart_puts
    ldr     x0, [x19, #16]
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf3
    bl      uart_puts
    ldr     x0, [x19, #24]
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf4
    bl      uart_puts
    ldr     x0, [x19]
    ldp     x1, x2, [x19, #8]
    ldr     x3, [x19, #24]
    sub     x0, x0, x1
    sub     x0, x0, x2
    sub     x0, x0, x3
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf5
    bl      uart_puts
    ldr     x1, =chat_tbuf
    ldr     x0, [x1]
    sub     x0, x20, x0             // whole turn
    ldr     x1, [x19]
    sub     x0, x0, x1              // minus forward time
    bl      chat_t_ms
    bl      uart_put_dec
    adr     x0, m_pf6
    bl      uart_puts
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
9:  ret
// chat_t_ms(x0 = ticks) -> w0 = milliseconds
chat_t_ms:
    mov     x1, #1000
    mul     x0, x0, x1
    mrs     x1, cntfrq_el0
    udiv    x0, x0, x1
    ret
// Prints "ctx=<x21>/<engine ctx>" and a newline. Uses x20, x21.
// Sampling (/temp, /topk, /seed). chat_samp: +0 xorshift64 state, +8 temp in hundredths (0 =
// greedy; default SAMP_TDEF, 70 on the card kernel), +12 top-k (1..SAMP_KMAX, default 40), +16 1/temp (float).
// chat_samp_init seeds the state from cntvct_el0 (differs per boot on hardware) and resets temp
// and top-k. Clobbers x0-x2, s0, s1.
chat_samp_init:
    mrs     x0, cntvct_el0
    stp     x29, x30, [sp, #-16]!
    bl      chat_seed
    ldp     x29, x30, [sp], #16
    ldr     x0, =chat_samp
    mov     w1, #SAMP_TDEF
    str     w1, [x0, #8]
    cbz     w1, 1f
    scvtf   s0, w1
    ldr     w2, =0x42C80000         // 100.0
    fmov    s1, w2
    fdiv    s0, s1, s0              // 1 / temp = 100 / hundredths (as /temp)
    str     s0, [x0, #16]
1:  mov     w1, #SAMP_KDEF
    str     w1, [x0, #12]
    ret
// chat_seed(x0 = seed): state = splitmix64(seed), so nearby seeds give unrelated sequences
// (never 0: xorshift would stick). Clobbers x0-x2.
chat_seed:
    ldr     x1, =0x9E3779B97F4A7C15
    add     x0, x0, x1
    eor     x0, x0, x0, lsr #30
    ldr     x1, =0xBF58476D1CE4E5B9
    mul     x0, x0, x1
    eor     x0, x0, x0, lsr #27
    ldr     x1, =0x94D049BB133111EB
    mul     x0, x0, x1
    eor     x0, x0, x0, lsr #31
    ldr     x1, =0x9E3779B97F4A7C15
    cmp     x0, #0
    csel    x0, x1, x0, eq
    ldr     x1, =chat_samp
    str     x0, [x1]
    ret
// chat_rand() -> x0 = next 64-bit value (xorshift64*). Clobbers x1, x2.
chat_rand:
    ldr     x1, =chat_samp
    ldr     x0, [x1]
    eor     x0, x0, x0, lsr #12
    eor     x0, x0, x0, lsl #25
    eor     x0, x0, x0, lsr #27
    str     x0, [x1]
    ldr     x2, =0x2545F4914F6CDD1D
    mul     x0, x0, x2
    ret
// chat_pick() -> w0 = next token from the current (penalised) logits. temp 0: engine_argmax.
// Otherwise keep the top-k logits (descending; ties keep the lower index, NaN skipped, so top-k 1
// equals the argmax), weight w_i = expf((l_i - l_max) / temp), draw u in [0,1) from 24 random
// bits and return the first index whose running sum of weights exceeds u * sum.
// Uses x20 = engine_state. Preserves x3-x28 and d8-d15.
chat_pick:
    ldr     x0, =chat_samp
    ldr     w1, [x0, #8]
    cbnz    w1, 1f
    b       engine_argmax
1:  stp     x29, x30, [sp, #-176]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     d8, d9, [sp, #64]
    stp     d10, d11, [sp, #80]
    stp     x3, x4, [sp, #96]
    stp     x5, x6, [sp, #112]
    stp     x7, x8, [sp, #128]
    stp     x9, x10, [sp, #144]
    stp     x11, x12, [sp, #160]
    mov     x2, x20                 // engine_state (chat loop convention)
    ldr     x19, [x2, #E_LOG]
    ldr     x20, [x2, #E_V]
    ldr     w21, [x0, #12]          // k
    ldr     s8, [x0, #16]           // 1 / temp
    ldr     x22, =chat_sidx
    ldr     x23, =chat_sval
    mov     x24, #0                 // entries kept
    mov     x9, #0
2:  cmp     x9, x20
    b.hs    6f
    ldr     s0, [x19, x9, lsl #2]
#ifdef SAMP_MUTATE
    fneg    s0, s0                  // mutation check: keeps the k least likely tokens
#endif
    fcmp    s0, s0
    b.vs    5f                      // NaN
    cmp     x24, x21
    b.lo    3f
    sub     x10, x21, #1
    ldr     s1, [x23, x10, lsl #2]
    fcmp    s0, s1
    b.le    5f                      // not above the smallest kept (ties keep the earlier index)
    b       4f                      // overwrite the last slot
3:  mov     x10, x24
    add     x24, x24, #1
4:  cbz     x10, 45f                // shift smaller entries down
    sub     x11, x10, #1
    ldr     s1, [x23, x11, lsl #2]
    fcmp    s1, s0
    b.ge    45f
    str     s1, [x23, x10, lsl #2]
    ldr     w12, [x22, x11, lsl #2]
    str     w12, [x22, x10, lsl #2]
    mov     x10, x11
    b       4b
45: str     s0, [x23, x10, lsl #2]
    str     w9, [x22, x10, lsl #2]
5:  add     x9, x9, #1
    b       2b
6:  cbz     x24, 9f
    ldr     s9, [x23]               // l_max
    fmov    s10, wzr                // sum
    mov     x11, #0
7:  ldr     s0, [x23, x11, lsl #2]
    fsub    s0, s0, s9
    fmul    s0, s0, s8
    bl      expf                    // clobbers v0-v5, w9, w10
    str     s0, [x23, x11, lsl #2]
    fadd    s10, s10, s0
    add     x11, x11, #1
    cmp     x11, x24
    b.lo    7b
    bl      chat_rand
    lsr     x0, x0, #40
    ucvtf   s0, x0
    ldr     w1, =0x33800000         // 2^-24
    fmov    s1, w1
    fmul    s0, s0, s1
    fmul    s0, s0, s10             // u * sum
    fmov    s2, wzr
    mov     x11, #0
8:  ldr     s1, [x23, x11, lsl #2]
    fadd    s2, s2, s1
    fcmp    s2, s0
    b.gt    85f
    add     x11, x11, #1
    cmp     x11, x24
    b.lo    8b
    sub     x11, x24, #1            // rounding: the last kept entry
85: ldr     w0, [x22, x11, lsl #2]
    b       99f
9:  bl      engine_argmax           // only NaN logits: fall back
99: ldp     x3, x4, [sp, #96]
    ldp     x5, x6, [sp, #112]
    ldp     x7, x8, [sp, #128]
    ldp     x9, x10, [sp, #144]
    ldp     x11, x12, [sp, #160]
    ldp     d8, d9, [sp, #64]
    ldp     d10, d11, [sp, #80]
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #176
    ret
// chat_samp_cmd(x0 = line, x1 = length) -> w0 = 1 if the line was /temp, /topk or /seed (handled,
// message printed), else 0. "/temp" or "/topk" alone shows the settings; "/temp X" (0..2, up to two
// decimals; 0 = greedy), "/topk N" (1..64) and "/seed N" (decimal) set them. Bad values print the
// usage line. Preserves x19-x28.
chat_samp_cmd:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    cmp     x20, #5
    b.lo    90f
    mov     x21, #0                 // which: 0 temp, 1 topk, 2 seed
    adr     x0, s_temp
    bl      chat_pfx5
    cbnz    w0, 1f
    mov     x21, #1
    adr     x0, s_topk
    bl      chat_pfx5
    cbnz    w0, 1f
    mov     x21, #2
    adr     x0, s_seed
    bl      chat_pfx5
    cbz     w0, 90f
1:  cmp     x20, #5
    b.eq    20f                     // no argument
    ldrb    w0, [x19, #5]
    cmp     w0, #' '
    b.ne    90f                     // e.g. "/temperature": not ours
    add     x0, x19, #6
    sub     x1, x20, #6
    bl      chat_parse_num          // x0 = value * 100, w1 = 0 ok, w2 = 1 if a '.' was given
    cbnz    w1, 80f
    ldr     x3, =chat_samp
    cmp     x21, #1
    b.eq    11f
    b.hi    12f
    cmp     x0, #200                // /temp: 0 .. 2.00
    b.hi    80f
    str     w0, [x3, #8]
    cbz     w0, 20f
    scvtf   s0, w0
    ldr     w1, =0x42C80000         // 100.0
    fmov    s1, w1
    fdiv    s0, s1, s0              // 1 / temp = 100 / hundredths
    str     s0, [x3, #16]
    b       20f
11: cbnz    w2, 80f                 // /topk: whole number 1 .. SAMP_KMAX
    mov     x1, #100
    udiv    x0, x0, x1
    cbz     x0, 80f
    cmp     x0, #SAMP_KMAX
    b.hi    80f
    str     w0, [x3, #12]
    b       20f
12: cbnz    w2, 80f                 // /seed N
    mov     x1, #100
    udiv    x0, x0, x1
    bl      chat_seed
    adr     x0, m_seedset
    bl      uart_puts
    b       91f
20: cmp     x21, #2                 // show settings ("/seed" alone: usage)
    b.eq    80f
    ldr     x21, =chat_samp
    adr     x0, m_samp1
    bl      uart_puts
    ldr     w22, [x21, #8]
    mov     w1, #100
    udiv    w0, w22, w1
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    mov     w1, #100
    udiv    w0, w22, w1
    msub    w22, w0, w1, w22        // hundredths
    mov     w1, #10
    udiv    w0, w22, w1
    add     w0, w0, #'0'
    bl      uart_putc
    mov     w1, #10
    udiv    w0, w22, w1
    msub    w0, w0, w1, w22
    add     w0, w0, #'0'
    bl      uart_putc
    adr     x0, m_samp2
    bl      uart_puts
    ldr     w0, [x21, #12]
    bl      uart_put_dec
    ldr     w2, [x21, #8]
    adr     x1, m_greedy
    adr     x0, m_nl
    cmp     w2, #0
    csel    x0, x1, x0, eq
    bl      uart_puts
    b       91f
80: adr     x0, m_sampuse
    bl      uart_puts
91: mov     w0, #1
    b       99f
90: mov     w0, #0
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// chat_pfx5(x0 = 5-char name, x19 = line) -> w0 = 1 if the line starts with it. Clobbers x1-x3.
chat_pfx5:
    mov     x1, #0
1:  ldrb    w2, [x19, x1]
    ldrb    w3, [x0, x1]
    cmp     w2, w3
    b.ne    2f
    add     x1, x1, #1
    cmp     x1, #5
    b.lo    1b
    mov     w0, #1
    ret
2:  mov     w0, #0
    ret
// chat_parse_num(x0 = text, x1 = length) -> x0 = value * 100, w1 = 0 ok / 1 bad, w2 = 1 if the
// text had a '.'. Digits, then optionally '.' and up to two digits; nothing else (at least one
// digit before the dot). Clobbers x3-x6.
chat_parse_num:
    mov     x3, x0
    add     x4, x0, x1              // end
    mov     x0, #0
    mov     w2, #0
    mov     x6, #0                  // digits seen before the dot
    cmp     x3, x4
    b.hs    8f
1:  cmp     x3, x4
    b.hs    5f
    ldrb    w5, [x3], #1
    cmp     w5, #'.'
    b.eq    3f
    sub     w5, w5, #'0'
    cmp     w5, #9
    b.hi    8f
    mov     x1, #10
    madd    x0, x0, x1, x5
    add     x6, x6, #1
    b       1b
3:  cbz     x6, 8f
    mov     w2, #1
    mov     x1, #100
    mul     x0, x0, x1
    mov     x6, #10                 // place value of the next decimal
4:  cmp     x3, x4
    b.hs    6f
    cbz     x6, 8f                  // more than two decimals
    ldrb    w5, [x3], #1
    sub     w5, w5, #'0'
    cmp     w5, #9
    b.hi    8f
    madd    x0, x5, x6, x0
    mov     x1, #10
    udiv    x6, x6, x1
    b       4b
5:  mov     x1, #100
    mul     x0, x0, x1
6:  mov     w1, #0
    ret
8:  mov     w1, #1
    ret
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
m_cleared:  .asciz "context cleared\r\n"
s_clear:    .ascii "/clear"
s_context:  .ascii "/context"
s_system:   .ascii "/system"
s_time:     .ascii "/time"
s_pend:     .ascii "/end"
m_pready:   .asciz "PASTE-READY\r\n"
m_pbegin:   .asciz "PASTE-BEGIN\r\n"
m_plong:    .asciz "paste block too long (1016 bytes)\r\n"
m_timeon:   .asciz "timing on\r\n"
s_temp:     .ascii "/temp"
s_topk:     .ascii "/topk"
s_seed:     .ascii "/seed"
m_samp1:    .asciz "sampling temp="
m_samp2:    .asciz " topk="
m_greedy:   .asciz " (greedy)\r\n"
m_seedset:  .asciz "seed set\r\n"
m_sampuse:  .asciz "usage: /temp [0..2.00] (0 = greedy), /topk [1..64], /seed N\r\n"
m_timeoff:  .asciz "timing off\r\n"
m_tp1:      .asciz "time: prompt "
m_tp2:      .asciz " tok "
m_tp3:      .asciz " ms, reply "
m_tp4:      .asciz " ms, "
m_tp5:      .asciz " tok/s\r\n"
m_pf0:      .asciz "prof: forward "
m_pf1:      .asciz " ms = ternary "
m_pf2:      .asciz " + attention "
m_pf3:      .asciz " + head "
m_pf4:      .asciz " + rest "
m_pf5:      .asciz ", outside forward "
m_pf6:      .asciz " ms\r\n"
m_sys:      .asciz "system: "
m_sysnone:  .asciz "(none)"
m_sysns:    .asciz "system prompt not supported by this model\r\n"
m_sysset:   .asciz "system prompt set, context cleared\r\n"
m_sysoff:   .asciz "system prompt off, context cleared\r\n"
m_ctxh1:    .asciz "--- context, "
m_ctxh2:    .asciz " tokens ---\r\n"
m_ctxend:   .asciz "\r\n--- end ---\r\n"
m_encfail:  .asciz "CHAT encode failed\r\n"
m_fwdfail:  .asciz "CHAT forward failed\r\n"
m_loadfail: .asciz "CHAT model load failed\r\n"
m_tmplfail: .asciz "CHAT template too long\r\n"
m_engfail:  .asciz "CHAT engine init failed "
#ifdef CHAT_TRACE
m_tp:       .asciz "CHAT prompt:"
m_tg:       .asciz "CHAT gen:"
#endif
.section .bss
.balign 16
chat_line:     .skip CHAT_LINE
chat_prev:     .skip CHAT_LINE      // last entered line (up arrow)
.balign 8
chat_prev_n:   .skip 8
.balign 16
chat_ids_buf:  .skip (CHAT_IDS_I * 4)
chat_gen_buf:  .skip (CHAT_GENMAX * 4 + 16)
chat_text:     .skip CHAT_TEXT
chat_dec:      .skip CHAT_DEC
.balign 8
chat_kind:     .skip 8              // H_CHAT of the loaded model (0 continuation, 1 instruct)
chat_stop:     .skip 8              // H_STOP (stop id, -1 none)
chat_tp:       .skip 48             // template string pointers: prefix, suffix, separator,
                                    // system prefix, system suffix, default system prompt
chat_tl:       .skip 48             // and their lengths
chat_has_sys:  .skip 8              // 1 when the template has a system turn
chat_sys_len:  .skip 8              // current system prompt length (0: none)
chat_sys:      .skip CHAT_LINE      // current system prompt text
chat_timing:   .skip 8              // 1 when /time is on
chat_samp:     .skip 24             // sampler: rng, temp*100, top-k, 1/temp
chat_sidx:     .skip (SAMP_KMAX * 4)  // top-k token ids
chat_sval:     .skip (SAMP_KMAX * 4)  // top-k logits, then weights
chat_tbuf:     .skip 24             // turn start, prompt fed (cntvct), prompt token count
#ifdef CHAT_TRACE
chat_maxgen:   .skip 8              // runtime caps (chat_cfg)
chat_maxgen_i: .skip 8
#endif
chat_ctxlog:    .skip (CHAT_LOGMAX * 4)   // every token fed, index = context position
chat_hist_n:   .skip 8              // tokens fed since the context was last emptied
chat_hist:     .skip (CHAT_HIST * 4)
chat_sys_try:  .skip 8              // set while building a pos-0 turn that starts with the system turn
chat_sys_tlen: .skip 8              // bytes of that system part of chat_text
chat_raw:      .skip 8              // 1 during a /paste turn
chat_rawmax:   .skip 8              // its reply cap (0 = CHAT_MAXGEN); must follow chat_raw
chat_sys_pos:  .skip 8              // system-turn KV cache: positions 0..pos-1 hold it (0: none)
chat_sys_pend: .skip 8              // snapshot when this many prompt ids are fed (0: none)
chat_sys_hn:   .skip 8              // chat_hist_n and chat_hist right after the system turn
chat_sys_hist: .skip (CHAT_HIST * 4)
chat_sys_ids:  .skip (SYS_IDS * 4)  // ids of the system part (BOS included)
