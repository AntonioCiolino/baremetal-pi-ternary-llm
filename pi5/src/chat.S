// UART prompt loop (FEAT-006). chat_main runs after a passing self-test. Without a valid
// model file it returns at once (the kernel then idles as before). With one it loads the
// model, starts the engine, prints "ctx=0/<ctx_len>" and loops forever:
//   "> " prompt, read a line (echo, backspace/DEL edit, CR or LF ends, at most CHAT_LINE-1
//   characters kept), tok_encode (BOS only while the context is empty), engine_prefill (batched,
//   FEAT-002; same result as engine_forward token by token) over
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
//   - "/help" and "/reboot" are handled by cli_dispatch in helper.S before the lines below.
//   - "/context" on its own line prints the whole current context as text (decoded token by token,
//     control tokens that decode to nothing as <id>) from the token log chat_ctxlog, then ctx=.
//     It changes nothing.
//   - "/clear" on its own line empties the context (KV cache, position, history) and
//     prints "context cleared" and "ctx=0/<ctx>". Otherwise the context persists.
//   - "/time" toggles a per-reply line "time: prompt P tok A ms, reply G tok B ms, T.t tok/s,
//     prompt U.u tok/s" after ctx= (ARM generic timer; the prompt rate is the engine_prefill pass).
//     Off at boot.
//   - "/temp X" (0..2, two decimals) turns on top-k sampling at temperature X ("/temp 0", the
//     default, is greedy and calls engine_argmax exactly as before); "/topk N" (1..64, default 40)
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
// "CHAT gen:" lists the generated ids including that stop id. A context-full reset in the
// middle of an instruct turn drops everything before it, including the BOS and the first
// '<|im_start|>' of an earlier turn; the turn continues at position 0.
// Code completion (FIM-capable base models, header H_CHAT == 2): "/fim" and "/fimmax" are handled by
// chat_fim_cmd below; ordinary lines of such a model take the continuation path above. -DFIM_MUTATE
// (mutation test) swaps prefix and suffix in the FIM prompt; -DFIM_MAXGEN=n sets the default /fimmax.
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
.equ E_HEND,     256
.equ E_LOG,      208
.equ CHAT_LOGMAX, 4096              // token log for /context, entries (one per context position)
.equ SAMP_KMAX,  64                 // largest /topk
.equ SAMP_KDEF,  40                 // default /topk
// Default temperature in hundredths: 70 (top-k 40 sampling) on the card kernel; 0 (greedy) in
// -DCHAT_TRACE / -DLLM_JOB test kernels, whose replies are compared with the greedy simulation.
// -DSAMP_TDEF=N overrides it (0 = greedy). /fim stays greedy.
#ifndef SAMP_TDEF
#if defined(CHAT_TRACE) || defined(LLM_JOB)
#define SAMP_TDEF 0
#else
#define SAMP_TDEF 70
#endif
#endif
.equ SYS_IDS,    512                // longest system part kept in the system-turn cache, ids
.equ SYSC_SZ,    (16 + CHAT_HIST * 4 + SYS_IDS * 4)   // chat_sys_pos .. chat_sys_ids, per slot
.equ LOOP_N,     16                 // loop guard: a reply ends when its last LOOP_N ids repeat
.equ CHAT_HIST,  64                 // repetition penalty window, tokens (power of two)
.equ PEN_1_1,    0x3F8CCCCD         // 1.1f
.equ CHAT_GRP_SZ, (128 + CHAT_LINE)  // chat_kind .. chat_sys, contiguous
#ifndef FIM_MAXGEN
#define FIM_MAXGEN 256
#endif
.equ FIM_BUF,    16384              // longest /fim block, bytes (== TOK_MAXTEXT)
.equ FIM_IDS,    (TOK_MAXTEXT + 8)  // ids of one FIM prompt: at most one per text byte
.equ FIM_TEXT,   (FIM_BUF + CHAT_TMPL_MAX + 16)
.equ SLOT_NRANGES, 8
.equ SLOT_SZ,     (S_STATE_SZ + 664 + CHAT_GRP_SZ + 24 + CHAT_LOGMAX * 4 + 8 + CHAT_HIST * 4 + SYSC_SZ)
.global chat_main
.global chat_slot_name
.global slot_evict_lru
.global slot_evictable_bytes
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
    str     xzr, [x0]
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
// chat_feed_n(x0 = ids, x1 = n > 0) -> x0 = logits after the last id, 0 on error. The same
// context, token log and history as n chat_feed calls (engine_prefill == engine_forward token by
// token), but the tokens up to the end of the context go through engine_prefill in one call; at
// pos == ctx it prints "ctx full, reset", re-runs engine_init and continues at position 0.
// Uses x20 = engine_state, x21 = pos.
chat_feed_n:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x0
    mov     x22, x1
1:  ldr     x1, [x20, #E_CTX]
    cmp     x21, x1
    b.lo    2f
    adr     x0, m_full
    bl      uart_puts
    ldr     x0, =chat_sys_pos       // position 0 is overwritten: system-turn cache gone
    str     xzr, [x0]
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 9f
    mov     x21, #0
    ldr     x1, =chat_hist_n
    str     xzr, [x1]
    ldr     x1, [x20, #E_CTX]
2:  sub     x1, x1, x21             // room left in the context
    cmp     x22, x1
    csel    x23, x22, x1, lo        // tokens in this pass
    mov     x0, x19
    mov     x1, x23
    mov     x2, x21
    bl      engine_prefill
    cbz     x0, 9f
    mov     x24, x0
3:  ldr     w0, [x19], #4           // token log and history, as chat_feed
    cmp     x21, #CHAT_LOGMAX
    b.hs    4f
    ldr     x5, =chat_ctxlog
    str     w0, [x5, x21, lsl #2]
4:  add     x21, x21, #1
    ldr     x1, =chat_hist_n
    ldr     x2, [x1]
    and     x3, x2, #(CHAT_HIST - 1)
    ldr     x4, =chat_hist
    str     w0, [x4, x3, lsl #2]
    add     x2, x2, #1
    str     x2, [x1]
    sub     x22, x22, #1
    subs    x23, x23, #1
    b.ne    3b
    cbnz    x22, 1b
    mov     x0, x24
    b       8f
9:  mov     x0, #0
8:  ldp     x23, x24, [sp, #32]
    ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// System-turn KV cache. A pos-0 instruct turn with a system prompt starts with the ids of
// [BOS] + system prefix + text + system suffix. The first time, chat_sys_check encodes that part alone
// (chat_sys_ids) and, when the turn's ids start with exactly those ids, arms a snapshot (chat_sys_pend);
// chat_sys_snap records the position and the penalty history after they are fed. /clear keeps KV rows
// 0..chat_sys_pos-1 (engine_init does not touch KV memory), so the next pos-0 turn whose ids start with
// the same ids skips feeding them. A context-full reset and /system drop the cache. Per slot (slot_ranges).
// chat_sys_check(x0 = ids, x1 = count) -> x0 = ids to skip (0: feed all). Acts only while chat_sys_try is set.
chat_sys_check:
    ldr     x2, =chat_sys_try
    ldr     x3, [x2]
    str     xzr, [x2]
    ldr     x2, =chat_sys_pend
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
    str     xzr, [x0]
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
// chat_sys_snap: the armed system part has just been fed (x21 = position after it). Records the cache
// when the turn started at position 0 without a reset (x21 == chat_sys_pend). Clobbers x0-x3.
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
// chat_loopchk(x0 = gen ids, x1 = n) -> w0 = 1 when the last LOOP_N ids equal LOOP_N consecutive
// ids that start earlier in the same reply. Clobbers x0-x7.
chat_loopchk:
    cmp     x1, #(LOOP_N + 1)
    b.lo    8f
    sub     x2, x1, #LOOP_N
    add     x2, x0, x2, lsl #2      // tail start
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
// chat_escpoll -> w0 = 1 when Esc on its own was received since the last call. Reads every waiting
// byte (other keys are dropped). After an Esc it waits up to 10 ms for a following byte: '[' or 'O'
// starts an arrow/function key sequence, read to its final byte (0x40..0x7E) and ignored. Clobbers x0-x5.
chat_escpoll:
    stp     x29, x30, [sp, #-16]!
    mov     x5, #0
1:  bl      uart_poll
    tbnz    w0, #31, 9f
    cmp     w0, #27
    b.ne    1b
    mrs     x3, cntfrq_el0
    mov     x4, #100
    udiv    x3, x3, x4              // 10 ms in ticks
    isb
    mrs     x4, cntvct_el0
    add     x4, x4, x3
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
    mov     x5, #1
    cmp     w0, #27
    b.ne    1b
    b       2b
4:  isb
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
#ifdef CHAT_TRACE
    bl      chat_cfg
#endif
#ifdef MODEL_LINKED
    ldr     x0, =__model_start
    ldr     x1, =__model_end
#else
    ldr     x0, =MODEL_BASE
    ldr     x1, =(MODEL_BASE + MODEL_MAX)
#endif
    bl      model_scan              // every model file of the chain into slot_tab
    bl      card_boot               // SD card (loader.S): memory map, card models appended as slots
    ldr     x0, =slot_n
    ldr     x0, [x0]
    cbz     x0, 99f                 // no model anywhere: nothing to do
    ldr     x0, =ld_bootslot
    ldr     x19, [x0]               // boot slot: boot= of MODELS.TXT, else slot 0
.Lboot1:
    ldr     x0, =slot_active
    str     x19, [x0]
    ldr     x0, =ld_target
    str     x19, [x0]
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    ldr     x2, [x1]
    cbnz    x2, .Lboot2             // resident (initramfs)
    mov     x0, x19
    bl      card_load
    cbz     w0, .Lboot2
    cbz     x19, 99f                // the boot model is not loadable: fall back to slot 0 when it is resident
    ldr     x1, =slot_tab
    ldr     x2, [x1]
    cbz     x2, 99f
    mov     x19, #0
    b       .Lboot1
.Lboot2:
    mov     x0, x19                 // the slot's arena from the allocator
    bl      slot_arena_get
    cbz     x0, 94f
    mov     x0, x19
    bl      slot_init
    cmp     w0, #1
    b.eq    90f
    cmp     w0, #2
    b.ne    93f
    mov     w0, w1
    b       91f
93: cbnz    w0, 92f
    bl      engine_info
    mov     x20, x0
    mov     x21, #0                 // pos
    mov     x0, x19
    bl      slot_arena_trim
    mov     x0, x19
    bl      slot_touch
    mov     x0, #-1
    ldr     x1, =ld_target
    str     x0, [x1]
    bl      chat_status
    ldr     x27, =chat_ids_buf
    ldr     x28, =chat_gen_buf
    bl      chat_samp_init
    ldr     x0, =chat_fimmax
    mov     x1, #FIM_MAXGEN
    str     x1, [x0]
10:
#ifndef CHAT_TRACE
    ldr     x0, =slot_active        // "coder7b> " etc.: the active model's name (card kernel only)
    ldr     x0, [x0]
    bl      chat_slot_name
#endif
    adr     x0, m_prompt
    bl      uart_puts
    // read a line
    ldr     x23, =chat_line
    mov     x22, #0                 // length
11: bl      uart_getc
    cmp     w0, #'\r'
    b.eq    14f
    cmp     w0, #'\n'
    b.eq    14f
    cmp     w0, #27
    b.eq    120f                    // ESC: arrow keys and other escape sequences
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
    mov     x0, x23                 // /help, /reboot (helper.S)
    mov     x1, x22
    bl      cli_dispatch
    cbnz    w0, 10b
    mov     x0, x23                 // /model (slots)
    mov     x1, x22
    bl      chat_model_cmd
    cbnz    w0, 10b
    mov     x0, x23                 // /mem (memory map, memmap.S)
    mov     x1, x22
    bl      chat_mem_cmd
    cbnz    w0, 10b
    mov     x0, x23                 // /temp, /topk, /seed (sampler)
    mov     x1, x22
    bl      chat_samp_cmd
    cbz     w0, 17f
    bl      chat_status
    b       10b
17: mov     x0, x23                 // /fim, /fimmax (code completion)
    mov     x1, x22
    bl      chat_fim_cmd
    cbnz    w0, 10b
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
    bl      uart_putc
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
    str     xzr, [x0]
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
    cmp     w0, #1
    b.eq    60f                     // instruct model: build the templated turn text (kind 2: FIM base model, plain text)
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
#ifndef SYSC_MUTATE                 // mutation: position not advanced past the cached ids
    add     x21, x21, x0            // skipped ids only happen at position 0
#endif
    sub     x1, x24, x0
    ldr     x2, =chat_tbuf          // /time counts the ids actually fed
    str     x1, [x2, #16]
    ldr     x1, =chat_sys_pend      // armed: feed the system part first and snapshot it
    ldr     x1, [x1]
    cbz     x1, 151f
    mov     x25, x1
    mov     x0, x27
    bl      chat_feed_n
    cbz     x0, 80f
    bl      chat_sys_snap
151: add    x0, x27, x25, lsl #2    // the rest of the turn text in batched prefill passes
    sub     x1, x24, x25
    bl      chat_feed_n
    cbz     x0, 80f
    bl      chat_t_mid              // /time: prompt fed
    ldr     x0, =chat_kind
    ldr     w0, [x0]
    cmp     w0, #1
    b.eq    70f                     // instruct model: its own generation loop
    // generate
    mov     x25, #0                 // generated count
    mov     x19, #0                 // non-space bytes printed this turn
    mov     x22, #0                 // 1 when the last printed token ended a sentence
17:
#ifdef CHAT_TRACE
    ldr     x9, =chat_maxgen
    ldr     x9, [x9]
    cmp     x25, x9
#else
    cmp     x25, #CHAT_MAXGEN
#endif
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
    bl      chat_loopchk            // the reply repeats itself: end it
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
94: adr     x0, m_noarena
    bl      uart_puts
    b       99f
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
// ---- Model slots (FEAT-003). model_scan (model.S) lists the model files of the card in slot_tab.
// Slot 0 is initialised at boot, the others the first time /model switches to them. Each slot owns an
// arena (scratch, tokenizer work area, KV cache) carved by engine_init from engine_arena; the arena
// comes from the memory map (memmap.S, slot_arena_get). The singletons model_state, engine_state and the conversation
// globals below belong to the active slot; slot_switch copies them out to slot_save and the target's
// in (a few KB plus the 16 KB token log). KV caches never move. x21 (chat_main's position) is
// saved in slot_pos.
// slot_copy(x0 = save area, w1 = 0 state -> save / 1 save -> state / 2 zero the state). Clobbers x2-x6.
slot_copy:
    adr     x2, slot_ranges
    mov     x3, #SLOT_NRANGES
1:  ldp     x4, x5, [x2], #16
2:  cbz     x5, 6f
    cmp     w1, #1
    b.eq    4f
    b.hi    5f
    ldr     w6, [x4], #4
    str     w6, [x0], #4
    sub     x5, x5, #4
    b       2b
4:  ldr     w6, [x0], #4
    str     w6, [x4], #4
    sub     x5, x5, #4
    b       2b
5:  str     wzr, [x4], #4
    sub     x5, x5, #4
    b       2b
6:  subs    x3, x3, #1
    b.ne    1b
    ret
// slot_save_of(x0 = slot) -> x0 = its save area.
slot_save_of:
    mov     x1, #SLOT_SZ
    ldr     x2, =slot_save
    madd    x0, x0, x1, x2
    ret
// slot_init(x0 = slot): model_load + engine_init + template setup into the (zeroed) singletons, with
// engine_arena already set. -> w0 0 ok, 1 model_load failed, 2 engine_init failed (w1 = its code),
// 3 template too long.
slot_init:
    stp     x29, x30, [sp, #-16]!
    ldr     x1, =slot_tab
    add     x1, x1, x0, lsl #5
    ldr     x0, [x1]
    bl      model_load
    cbnz    w0, 1f
    ldr     x0, =model_state
    bl      engine_init
    cbnz    w0, 2f
    bl      chat_tmpl_setup
    cbnz    w0, 3f
    mov     w0, #0
    b       9f
1:  mov     w0, #1
    b       9f
2:  mov     w1, w0
    mov     w0, #2
    b       9f
3:  mov     w0, #3
9:  ldp     x29, x30, [sp], #16
    ret
// slot_switch(x0 = slot) -> w0 0 ok (x21 = the slot's position), 1 failed (the previous slot is
// active again). Preserves x19-x20, x22-x28.
slot_switch:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x22, [sp, #32]
    mov     x19, x0
    ldr     x20, =slot_active
    ldr     x22, [x20]
    mov     w0, #0
    cmp     x19, x22
    b.eq    9f
    mov     x0, x22                 // save the active slot
    bl      slot_save_of
    mov     w1, #0
    bl      slot_copy
    ldr     x0, =slot_pos
    str     x21, [x0, x22, lsl #3]
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    ldr     x2, [x1, #SL_ARENA]
    cbz     x2, 3f
    ldr     x3, =engine_arena       // already initialised: copy its state in
    str     x2, [x3]
    mov     x0, x2
    bl      mem_run_end             // the arena's end bounds engine_init if the context resets
    ldr     x3, =engine_arena_end
    str     x0, [x3]
    mov     x0, x19
    bl      slot_save_of
    mov     w1, #1
    bl      slot_copy
#ifndef SLOT_MUTATE
    ldr     x0, =slot_pos
    ldr     x21, [x0, x19, lsl #3]
#endif
    str     x19, [x20]
    mov     x0, x19
    bl      slot_touch
    mov     w0, #0
    b       9f
3:  mov     x0, #0                  // first use: zero the singletons, init from a new arena
    mov     w1, #2
    bl      slot_copy
    ldr     x0, =ld_target          // the slot being brought in is never evicted for itself
    str     x19, [x0]
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    ldr     x2, [x1]
    cbnz    x2, 31f
    mov     x0, x19                 // card model: read it into memory first
    bl      card_load
    cbnz    w0, 62f
31: mov     x0, x19
    bl      slot_arena_get
    cbnz    x0, 32f
    mov     x0, x19
    bl      ld_noroom
    b       6f
32: mov     x0, x19
    bl      slot_init
    cbnz    w0, 6f
    mov     x0, x19
    bl      slot_arena_trim
    bl      chat_samp_init
    mov     x21, #0
    str     x19, [x20]
    mov     x0, x19
    bl      slot_touch
    mov     x0, #-1
    ldr     x1, =ld_target
    str     x0, [x1]
    mov     w0, #0
    b       9f
6:  ldr     x1, =slot_tab           // failed: give the arena back, bring the previous slot back
    add     x1, x1, x19, lsl #5
    ldr     x0, [x1, #SL_ARENA]
    cbz     x0, 61f
    str     xzr, [x1, #SL_ARENA]
    mov     x1, #0
    bl      mem_shrink
62:
61: mov     x0, #-1
    ldr     x1, =ld_target
    str     x0, [x1]
    ldr     x1, =slot_tab
    add     x1, x1, x22, lsl #5
    ldr     x2, [x1, #SL_ARENA]
    ldr     x3, =engine_arena
    str     x2, [x3]
    mov     x0, x2
    bl      mem_run_end
    ldr     x3, =engine_arena_end
    str     x0, [x3]
    mov     x0, x22
    bl      slot_save_of
    mov     w1, #1
    bl      slot_copy
    mov     w0, #1
9:  ldr     x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// slot_arena_get(x0 = slot) -> x0 = arena base, 0 when memory is exhausted. Asks the memory map
// (memmap.S, owner slot + 1) for ctx_len * kv bytes per token (header fields) + ARENA_SLACK; when
// that does not fit it takes the largest free extent and lets engine_init clamp the context. Sets
// engine_arena, engine_arena_end and SL_ARENA. Preserves x19-x28.
slot_arena_get:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    ldr     x1, [x1]
    ldr     w2, [x1, #H_LAYERS]
    ldr     w3, [x1, #H_KVHEADS]
    ldr     w4, [x1, #H_HEADDIM]
    ldr     w5, [x1, #H_CTX]
    mul     x6, x3, x4
    lsl     x6, x6, #1
    add     x6, x6, x3, lsl #3      // 2 * kv_dim + 8 * n_kv_heads
    mul     x6, x6, x2
    mul     x6, x6, x5
    ldr     x7, =ARENA_SLACK
    add     x20, x6, x7             // wanted: KV cache for the full context + headroom
    ldr     x7, =ARENA_MIN
    add     x22, x6, x7             // enough: KV cache for the full context + the least headroom
2:  mov     x0, x20
    add     x1, x19, #1
    bl      mem_alloc
    cbnz    x0, 1f
    bl      mem_largest
    cmp     x1, x22
    b.hs    3f                      // the largest free extent holds the full context: take it
#if !defined(LOADER_MUTATE) || LOADER_MUTATE != 1
    bl      slot_evict_lru          // least recently used card model out, then try again
    cbnz    w0, 2b
#endif
3:  bl      mem_largest             // nothing more to evict: the largest extent, engine_init clamps the context
    mov     x20, x1
    mov     x0, x1
    add     x1, x19, #1
    bl      mem_alloc
    cbz     x0, 9f
1:  mov     x21, x0
    ldr     x1, =engine_arena
    str     x21, [x1]
    ldr     x3, =0x1FFFFF
    add     x2, x20, x3
    bic     x2, x2, x3
    add     x2, x21, x2
    ldr     x1, =engine_arena_end
    str     x2, [x1]
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    str     x21, [x1, #SL_ARENA]
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
// slot_evict_lru() -> w0 1 when a card model was evicted, 0 when none can be. Candidates: card slots
// (initramfs slots are pinned) that are resident (SL_BASE != 0), not the active slot and not ld_target
// (the slot being brought in). The one with the smallest use tick goes: its file range is made writable
// again, every granule it owns (file and arena) is freed, SL_BASE and SL_ARENA are cleared (the slot is
// card-only again), its saved conversation is zeroed. Prints "evicted NAME". Clobbers x0-x12.
// slot_evictable(x0 = slot) -> w0 1 when slot_evict_lru may evict it. Clobbers x1-x5.
slot_evictable:
    ldr     x1, =slot_x
    add     x1, x1, x0, lsl #7
    ldr     w2, [x1, #SX_FLAGS]
    tbz     w2, #0, 8f
    ldr     x3, =slot_tab
    add     x3, x3, x0, lsl #5
    ldr     x4, [x3]
    cbz     x4, 8f
    ldr     x5, =slot_active
    ldr     x5, [x5]
    cmp     x5, x0
    b.eq    8f
    ldr     x5, =ld_target
    ldr     x5, [x5]
    cmp     x5, x0
    b.eq    8f
    mov     w0, #1
    ret
8:  mov     w0, #0
    ret
// slot_evictable_bytes() -> x0 = granule bytes held (file and arena) by all slots that slot_evict_lru could evict.
slot_evictable_bytes:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, #0
    mov     x20, #0
    ldr     x21, =slot_n
    ldr     x21, [x21]
1:  cmp     x19, x21
    b.hs    9f
    mov     x0, x19
    bl      slot_evictable
    cbz     w0, 2f
    add     x0, x19, #1
    bl      mem_owned_bytes
    add     x20, x20, x0
2:  add     x19, x19, #1
    b       1b
9:  mov     x0, x20
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
slot_evict_lru:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, #0                 // index
    mov     x20, #-1                // best slot
    mov     x21, #-1                // best tick (unsigned)
1:  ldr     x9, =slot_n
    ldr     x9, [x9]
    cmp     x19, x9
    b.hs    5f
    mov     x0, x19
    bl      slot_evictable
    cbz     w0, 4f
    ldr     x1, =slot_x
    add     x1, x1, x19, lsl #7
    ldr     x6, [x1, #SX_TICK]
    cmp     x6, x21
    b.hs    4f
    mov     x21, x6
    mov     x20, x19
4:  add     x19, x19, #1
    b       1b
5:  cmp     x20, #-1
    b.ne    6f
    mov     w0, #0
    b       9f
6:  ldr     x3, =slot_tab
    add     x3, x3, x20, lsl #5
    ldr     x0, [x3]
    ldr     x1, [x3, #SL_FSIZE]
    ldr     x4, =0x1FFFFF
    add     x1, x1, x4
    bic     x1, x1, x4
    add     x1, x0, x1
    bl      mmu_set_rw
    add     x0, x20, #1
    bl      mem_free_owner
    ldr     x3, =slot_tab
    add     x3, x3, x20, lsl #5
    str     xzr, [x3]
    str     xzr, [x3, #SL_ARENA]
    mov     x0, x20
    bl      slot_save_of
    mov     x1, #(SLOT_SZ / 4)
7:  str     wzr, [x0], #4
    subs    x1, x1, #1
    b.ne    7b
    ldr     x0, =slot_pos
    str     xzr, [x0, x20, lsl #3]
    adr     x0, m_evicted
    bl      uart_puts
    mov     x0, x20
    bl      chat_slot_name
    adr     x0, m_nl
    bl      uart_puts
    mov     w0, #1
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// slot_arena_trim(x0 = slot): after a successful engine_init of that slot, returns the granules above
// E_HEND to the memory map and sets engine_arena_end to what the slot keeps. Preserves x19-x28.
slot_arena_trim:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    ldr     x1, =slot_tab
    add     x1, x1, x0, lsl #5
    ldr     x20, [x1, #SL_ARENA]
    ldr     x1, =engine_state
    ldr     x2, [x1, #E_HEND]
    sub     x1, x2, x20
    mov     x0, x20
    bl      mem_shrink
    mov     x0, x20
    bl      mem_run_end
    ldr     x1, =engine_arena_end
    str     x0, [x1]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_slot_name(x0 = slot): prints its name (header 192, at most 31 characters), or "model<N>" when
// the file has none. Clobbers x0-x3 and what uart_putc clobbers.
chat_slot_name:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x22, [sp, #16]
    mov     x22, x0
    ldr     x1, =slot_tab
    add     x1, x1, x0, lsl #5
    ldr     x19, [x1, #SL_NAME]
    ldrb    w2, [x19]
    cbz     w2, 3f
    mov     x3, #0
1:  ldrb    w0, [x19, x3]
    cbz     w0, 9f
    cmp     x3, #31
    b.hs    9f
    add     x3, x3, #1
    mov     x22, x3
    bl      uart_putc
    mov     x3, x22
    b       1b
3:  adr     x0, m_modelN
    bl      uart_puts
    mov     w0, w22
    bl      uart_put_dec
9:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_model_cmd(x0 = line, x1 = length) -> w0 = 1 when the line was /model (handled), else 0.
//   /model          one line per model: "<N> <name>[ (active)] ctx=<pos>/<ctx>"
//   /model N|NAME   switch to that model; prints "model: NAME" and the ctx line; each model keeps
//                   its own context, sampler, system prompt and KV cache.
// Changes x21 (the position) on a switch; preserves x20 and x22-x28.
chat_model_cmd:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x0
    mov     x22, x1
    cmp     x22, #6
    b.lo    90f
    adr     x2, s_model
    mov     x3, #0
1:  ldrb    w4, [x19, x3]
    ldrb    w5, [x2, x3]
    cmp     w4, w5
    b.ne    90f
    add     x3, x3, #1
    cmp     x3, #6
    b.lo    1b
    cmp     x22, #6
    b.eq    20f
    ldrb    w4, [x19, #6]
    cmp     w4, #' '
    b.ne    90f
    add     x19, x19, #7
    subs    x22, x22, #7
    b.ls    20f
    mov     x23, #0                 // a number?
    mov     x3, #0
2:  ldrb    w4, [x19, x3]
    sub     w5, w4, #'0'
    cmp     w5, #9
    b.hi    5f
    cmp     x23, #1000
    b.hs    80f
    mov     x6, #10
    madd    x23, x23, x6, x5
    add     x3, x3, #1
    cmp     x3, x22
    b.lo    2b
    b       6f
5:  ldr     x24, =slot_n            // a name
    ldr     x24, [x24]
    mov     x23, #0
7:  cmp     x23, x24
    b.hs    60f                     // not loaded here: look in the other sets of the card
    ldr     x1, =slot_tab
    add     x1, x1, x23, lsl #5
    ldr     x1, [x1, #SL_NAME]
    mov     x3, #0
8:  cmp     x3, x22
    b.hs    9f
    ldrb    w4, [x19, x3]
    ldrb    w5, [x1, x3]
    cmp     w4, w5
    b.ne    10f
    add     x3, x3, #1
    b       8b
9:  ldrb    w5, [x1, x3]            // the whole argument matched: the name must end here
    cbz     w5, 6f
10: add     x23, x23, #1
    b       7b
6:  ldr     x1, =slot_n
    ldr     x1, [x1]
    cmp     x23, x1
    b.hs    80f
    mov     x0, x23
    bl      slot_switch
    cbnz    w0, 82f
    adr     x0, m_modelis
    bl      uart_puts
    ldr     x0, =slot_active
    ldr     x0, [x0]
    bl      chat_slot_name
    adr     x0, m_nl
    bl      uart_puts
    bl      chat_status
    b       91f
20: ldr     x24, =slot_n            // list
    ldr     x24, [x24]
    mov     x23, #0
21: cmp     x23, x24
    b.hs    70f                     // then the models of the other sets
    mov     w0, w23
    bl      uart_put_dec
    mov     w0, #' '
    bl      uart_putc
    mov     x0, x23
    bl      chat_slot_name
    ldr     x1, =slot_active
    ldr     x1, [x1]
    cmp     x1, x23
    b.ne    22f
    adr     x0, m_active
    bl      uart_puts
    mov     x19, x21                // active slot: live position and context
    ldr     x22, [x20, #E_CTX]
    b       25f
22: ldr     x2, =slot_tab
    add     x2, x2, x23, lsl #5
    ldr     x3, [x2]
    cbnz    x3, 27f
    adr     x0, m_cardlst           // card model, not in memory: size only
    bl      uart_puts
    ldr     x2, =slot_tab
    add     x2, x2, x23, lsl #5
    ldr     x0, [x2, #SL_FSIZE]
    ldr     x1, =0xFFFFF
    add     x0, x0, x1
    lsr     x0, x0, #20
    bl      uart_put_dec
    adr     x0, m_mibnl
    bl      uart_puts
    add     x23, x23, #1
    b       21b
27: ldr     x3, [x2, #SL_ARENA]
    cbnz    x3, 23f
    ldr     x2, [x2]                // not used yet: position 0, header context length
    ldr     w22, [x2, #H_CTX]
    mov     x19, #0
    b       25f
23: ldr     x2, =slot_pos           // saved position and engine context
    ldr     x19, [x2, x23, lsl #3]
    mov     x0, x23
    bl      slot_save_of
    ldr     x22, [x0, #(S_STATE_SZ + E_CTX)]
25: adr     x0, m_ctxs
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    mov     w0, #'/'
    bl      uart_putc
    mov     w0, w22
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    add     x23, x23, #1
    b       21b
60:
#ifdef HAVE_SETS
    // set_tab (sets.inc, written by scripts/prep-sd-pi5-multi.sh): {name, partition}, 0 ends it.
    // A model of another set: print it and reboot into that card partition (/reboot N).
    ldr     x24, =set_tab
61: ldr     x1, [x24]
    cbz     x1, 80f
    ldr     x2, [x24, #8]
    cmp     x2, #SET_CURRENT
    b.eq    64f
    mov     x3, #0
62: cmp     x3, x22
    b.hs    63f
    ldrb    w4, [x19, x3]
    ldrb    w5, [x1, x3]
    cmp     w4, w5
    b.ne    64f
    add     x3, x3, #1
    b       62b
63: ldrb    w5, [x1, x3]
    cbnz    w5, 64f
    adr     x0, m_setgo
    bl      uart_puts
    ldr     x0, [x24]
    bl      uart_puts
    adr     x0, m_nl
    bl      uart_puts
    ldr     x0, [x24, #8]
    b       reboot_partition        // never returns
64: add     x24, x24, #16
    b       61b
#endif
    b       80f
70:
#ifdef HAVE_SETS
    adr     x0, m_sets              // "other sets:" name[partition] ...
    bl      uart_puts
    ldr     x24, =set_tab
71: ldr     x1, [x24]
    cbz     x1, 73f
    ldr     x2, [x24, #8]
    cmp     x2, #SET_CURRENT
    b.eq    72f
    mov     w0, #' '
    bl      uart_putc
    ldr     x0, [x24]
    bl      uart_puts
    mov     w0, #'['
    bl      uart_putc
    ldr     x0, [x24, #8]
    bl      uart_put_dec
    mov     w0, #']'
    bl      uart_putc
72: add     x24, x24, #16
    b       71b
73: adr     x0, m_nl
    bl      uart_puts
#endif
    b       91f
80: adr     x0, m_modeluse
    bl      uart_puts
    b       91f
82: adr     x0, m_modelfail
    bl      uart_puts
91: mov     w0, #1
    b       99f
90: mov     w0, #0
99: ldp     x19, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x29, x30, [sp], #64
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
    mov     x0, x19
    sub     x1, x20, x22            // reply ticks
    bl      chat_t_rate
    adr     x0, m_tp6               // prompt (engine_prefill) rate
    bl      uart_puts
    ldr     x1, =chat_tbuf
    ldr     w0, [x1, #16]
    sub     x1, x22, x21
    bl      chat_t_rate
    adr     x0, m_tp5
    bl      uart_puts
    // "prof: forward F ms = matmul A + attention B + head C + rest D, outside forward E ms"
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
// chat_t_rate(x0 = tokens, x1 = ticks): prints tokens per second as "T.t". Clobbers x0-x5.
chat_t_rate:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     x2, x0
    mov     x0, #0
    cbz     x1, 1f
    mrs     x3, cntfrq_el0
    mov     x4, #10
    mul     x0, x2, x4
    mul     x0, x0, x3
    udiv    x0, x0, x1              // tenths of tokens per second
1:  mov     x3, #10
    udiv    x19, x0, x3
    msub    x20, x19, x3, x0
    mov     w0, w19
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    mov     w0, w20
    bl      uart_put_dec
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// chat_t_ms(x0 = ticks) -> w0 = milliseconds
chat_t_ms:
    mov     x1, #1000
    mul     x0, x0, x1
    mrs     x1, cntfrq_el0
    udiv    x0, x0, x1
    ret
// Prints "ctx=<x21>/<engine ctx>" and a newline. Uses x20, x21.
// Sampling (/temp, /topk, /seed). chat_samp: +0 xorshift64 state, +8 temp in hundredths (0 =
// greedy, the default), +12 top-k (1..SAMP_KMAX, default 40), +16 1/temp (float).
// chat_samp_init seeds the state from cntvct_el0 (differs per boot on hardware) and resets temp
// and top-k. Clobbers x0-x2.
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
// ---- Code completion (/fim, /fimmax). Only for models with H_CHAT == 2 (FIM-capable base model;
// template strings: <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|>). "/fim" prints "FIM-READY", then
// reads a paste block raw from the UART (no echo; tab kept; CR, LF and CR LF each one '\n'; other
// control bytes and DEL dropped; bytes >= 0x80 kept) until a line that is exactly "/end" (that line and
// the newline before it are not part of the block). Block limit FIM_BUF bytes: a longer block is read to
// the end and rejected (so is a block whose prompt text, template strings included, exceeds TOK_MAXTEXT = 16384). The first "<CURSOR>" splits prefix and suffix (no marker: all prefix, empty
// suffix). Prompt = fim_prefix + prefix + fim_suffix + suffix + fim_middle (-DFIM_MUTATE swaps prefix and
// suffix), one tok_encode (BOS as at an empty context), batched prefill, then greedy decoding (engine_argmax,
// no repetition penalty, no sentence stop, /temp ignored) until eos, H_STOP or an id >= H_STOPMIN1 - 1 (none
// of them printed or fed), the context end, or /fimmax tokens (default FIM_MAXGEN). Output:
// "FIM-BEGIN\r\n" text "\r\nFIM-END\r\n" then ctx=. The context is emptied before the prefill and again after,
// so requests are stateless. Uses x20 = engine_state; sets x21 (pos) to 0 when it empties the context;
// preserves x19, x22-x28.
// chat_fim_cmd(x0 = line, x1 = length) -> w0 = 1 when the line was /fim or /fimmax, else 0.
chat_fim_cmd:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    mov     x19, x0
    mov     x22, x1
    cmp     x22, #4
    b.ne    1f
    mov     x4, #4
    adr     x0, s_fim
    bl      chat_pfxn
    cbnz    w0, 20f
1:  cmp     x22, #7
    b.lo    90f
    mov     x4, #7
    adr     x0, s_fimmax
    bl      chat_pfxn
    cbz     w0, 90f
    cmp     x22, #7
    b.eq    30f                     // "/fimmax": show
    ldrb    w0, [x19, #7]
    cmp     w0, #' '
    b.ne    90f
    add     x0, x19, #8
    sub     x1, x22, #8
    bl      chat_parse_num
    cbnz    w1, 81f
    cbnz    w2, 81f
    mov     x1, #100
    udiv    x0, x0, x1
    cbz     x0, 81f
    cmp     x0, #CHAT_GENMAX
    b.hi    81f
    ldr     x1, =chat_fimmax
    str     x0, [x1]
30: adr     x0, m_fimmax
    bl      uart_puts
    ldr     x0, =chat_fimmax
    ldr     x0, [x0]
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    b       91f
81: adr     x0, m_fimuse
    bl      uart_puts
    b       91f
20: ldr     x0, =chat_kind
    ldr     w0, [x0]
    cmp     w0, #2
    b.ne    82f
    adr     x0, m_fimready
    bl      uart_puts
    adr     x0, m_fimhint
    bl      uart_puts
    ldr     x23, =chat_fim_buf
    mov     x24, #0                 // bytes stored
    mov     x25, #0                 // chars of "/end" matched on this line (>= 4: not a match)
    mov     w26, #0                 // previous byte was CR
    mov     x27, #0                 // block longer than the buffer
21: bl      uart_getc
211: mov    w1, w26
    mov     w26, #0
    cmp     w0, #'\n'
    b.ne    22f
    cbnz    w1, 21b                 // LF right after CR: same newline
    b       24f
22: cmp     w0, #'\r'
    b.ne    23f
    mov     w26, #1
    b       24f
23: cmp     w0, #27                 // Esc on its own (nothing within 10 ms) cancels; inside a paste
    b.ne    231f                    // it is dropped like other control bytes
    mrs     x3, cntfrq_el0
    mov     x4, #100
    udiv    x3, x3, x4
    isb
    mrs     x4, cntvct_el0
    add     x4, x4, x3
232: bl     uart_poll
    tbz     w0, #31, 211b           // a following byte: go on with it
    isb
    mrs     x3, cntvct_el0
    cmp     x3, x4
    b.lo    232b
    b       84f
231:
    cmp     w0, #9
    b.eq    25f
    cmp     w0, #32
    b.lo    21b                     // other control bytes dropped
    cmp     w0, #127
    b.eq    21b
25: cmp     x25, #4                 // track "/end" at the start of the line
    b.hs    26f
    adr     x1, s_end
    ldrb    w2, [x1, x25]
    cmp     w0, w2
    b.ne    26f
    add     x25, x25, #1
    b       28f
26: mov     x25, #255
    b       28f
24: cmp     x25, #4
    b.eq    40f                     // the line was "/end"
    mov     x25, #0
    mov     w0, #'\n'
28:
#ifndef CHAT_TRACE
    mov     w9, w0                  // echo the paste (newline as CR LF) so the console shows it
    bl      uart_putc_text
    mov     w0, w9
#endif
    mov     x1, #(FIM_BUF + 5)      // room for the block, its newline and "/end"
    cmp     x24, x1
    b.hs    29f
    strb    w0, [x23, x24]
    add     x24, x24, #1
    b       21b
29: mov     x27, #1
    b       21b
40: cbnz    x27, 83f
    sub     x24, x24, #4            // drop "/end" and the newline before it
    cbz     x24, 41f
    sub     x24, x24, #1
41: mov     x1, #FIM_BUF
    cmp     x24, x1
    b.hi    83f
    // split at the first "<CURSOR>": x25 = prefix length, x26 = start of the suffix
    mov     x25, x24
    mov     x26, x24
    ldr     x2, =0x3e524f535255433c // "<CURSOR>"
    mov     x1, #0
42: add     x3, x1, #8
    cmp     x3, x24
    b.hi    43f
    ldr     x4, [x23, x1]
    cmp     x4, x2
    b.eq    44f
    add     x1, x1, #1
    b       42b
44: mov     x25, x1
    add     x26, x1, #8
43: ldr     x13, =chat_tp
    ldr     x14, =chat_tl
    ldr     x0, =chat_fim_text
    mov     x15, x0
#ifdef FIM_MUTATE
    add     x1, x23, x26            // mutation: suffix where the prefix belongs
    sub     x2, x24, x26
    mov     x16, x23
    mov     x17, x25
#else
    mov     x1, x23
    mov     x2, x25
    add     x16, x23, x26
    sub     x17, x24, x26
#endif
    mov     x9, x1
    mov     x10, x2
    ldr     x1, [x13]
    ldr     x2, [x14]
    bl      chat_cat
    mov     x1, x9
    mov     x2, x10
    bl      chat_cat
    ldr     x1, [x13, #8]
    ldr     x2, [x14, #8]
    bl      chat_cat
    mov     x1, x16
    mov     x2, x17
    bl      chat_cat
    ldr     x1, [x13, #16]
    ldr     x2, [x14, #16]
    bl      chat_cat
    sub     x1, x0, x15
    mov     x0, x15
    ldr     x2, =chat_fim_ids
    mov     x3, #FIM_IDS
    mov     w4, #1                  // empty context: BOS when the model has one
    bl      tok_encode
    cmp     x0, #-2
    b.eq    83f
    cmp     x0, #0
    b.gt    45f
    adr     x0, m_encfail
    bl      uart_puts
    b       91f
45: mov     x24, x0                 // prompt token count
    ldr     x1, [x20, #E_CTX]
    cmp     x24, x1
    b.lo    46f
    adr     x0, m_fimctx
    bl      uart_puts
    b       91f
46: ldr     x0, =model_state        // stateless: empty the context first
    bl      engine_init
    cbnz    w0, 80f
    mov     x21, #0
    ldr     x0, =chat_hist_n
    str     xzr, [x0]
#ifdef CHAT_TRACE
    adr     x0, m_tp
    bl      uart_puts
    ldr     x0, =chat_fim_ids
    mov     x1, x24
    bl      chat_ids
    adr     x0, m_nl
    bl      uart_puts
#endif
#ifndef CHAT_TRACE
    adr     x0, m_fimtok            // the prefill prints nothing for a while on the big models
    bl      uart_puts
    mov     w0, w24
    bl      uart_put_dec
    adr     x0, m_fimtok2
    bl      uart_puts
#endif
    ldr     x0, =chat_fim_ids
    mov     x1, x24
    bl      chat_feed_n
    cbz     x0, 80f
    adr     x0, m_fimbegin
    bl      uart_puts
    ldr     x28, =chat_gen_buf
    mov     x25, #0                 // generated tokens
50: ldr     x9, =chat_fimmax
    ldr     x9, [x9]
    cmp     x25, x9
    b.hs    60f
    bl      chat_escpoll            // Esc ends the completion
    cbnz    w0, 60f
    ldr     x1, [x20, #E_CTX]
    cmp     x21, x1
    b.hs    60f
    bl      engine_argmax
    mov     w24, w0
    ldr     x1, =model_state
    ldr     w2, [x1, #S_EOS]
    cmp     w24, w2
    b.eq    60f
    ldr     x3, =chat_stop
    ldr     w2, [x3]
    cmp     w24, w2
    b.eq    60f
    ldr     x1, [x1, #S_BASE]
    ldr     w2, [x1, #H_STOPMIN1]
    cbz     w2, 51f
    sub     w2, w2, #1
    cmp     w24, w2
    b.hs    60f
51: str     w24, [x28, x25, lsl #2]
    add     x25, x25, #1
#if !defined(CHAT_TRACE) && !defined(CHAT_NOLOOP)
    mov     x0, x28                 // loop guard (card kernel): a completion that repeats its last
    mov     x1, x25                 // 16 ids ends (greedy FIM on a thin prompt loops otherwise)
    bl      chat_loopchk
    cbnz    w0, 60f
#endif
    mov     w0, w24
    ldr     x1, =chat_dec
    mov     x2, #CHAT_DEC
    bl      tok_decode
    cmp     x0, #0
    csel    x26, x0, xzr, gt
    ldr     x23, =chat_dec
52: cbz     x26, 53f
    ldrb    w0, [x23], #1
    bl      uart_putc
    sub     x26, x26, #1
    b       52b
53: mov     w0, w24
    bl      chat_feed
    cbnz    x0, 50b
    adr     x0, m_fwdfail
    bl      uart_puts
60: adr     x0, m_fimend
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
    ldr     x0, =model_state        // and empty it again
    bl      engine_init
    mov     x21, #0
    ldr     x0, =chat_hist_n
    str     xzr, [x0]
    bl      chat_status
    b       91f
80: adr     x0, m_fwdfail
    bl      uart_puts
    mov     x21, #0
    b       91f
82: adr     x0, m_fimns
    bl      uart_puts
    b       91f
83: adr     x0, m_fimlong
    bl      uart_puts
    b       91f
84: adr     x0, m_fimcancel
    bl      uart_puts
91: mov     w0, #1
    b       99f
90: mov     w0, #0
99: ldp     x19, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    ldp     x29, x30, [sp], #96
    ret
// chat_pfxn(x0 = name, x4 = n, x19 = line) -> w0 = 1 if the line starts with the n bytes. Clobbers x1-x3.
chat_pfxn:
    mov     x1, #0
1:  ldrb    w2, [x19, x1]
    ldrb    w3, [x0, x1]
    cmp     w2, w3
    b.ne    2f
    add     x1, x1, #1
    cmp     x1, x4
    b.lo    1b
    mov     w0, #1
    ret
2:  mov     w0, #0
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
m_modelN:   .asciz "model"
m_modelis:  .asciz "model: "
m_active:   .asciz " (active)"
m_setgo:    .asciz "in another set, rebooting: "
m_sets:     .asciz "other sets (/model NAME reboots into it):"
m_ctxs:     .asciz " ctx="
m_modeluse: .asciz "usage: /model [N|NAME]\r\n"
m_modelfail: .asciz "model switch failed\r\n"
m_evicted:  .asciz "evicted "
m_cardlst:  .asciz " card "
m_mibnl:    .asciz " MiB\r\n"
m_bs:       .asciz "\b \b"
m_full:     .asciz "ctx full, reset\r\n"
m_cleared:  .asciz "context cleared\r\n"
s_model:    .ascii "/model"
s_clear:    .ascii "/clear"
s_context:  .ascii "/context"
s_system:   .ascii "/system"
s_time:     .ascii "/time"
m_timeon:   .asciz "timing on\r\n"
m_pf0:      .asciz "prof: forward "
m_pf1:      .asciz " ms = matmul "
m_pf2:      .asciz " + attention "
m_pf3:      .asciz " + head "
m_pf4:      .asciz " + rest "
m_pf5:      .asciz ", outside forward "
m_pf6:      .asciz " ms\r\n"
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
m_tp6:      .asciz " tok/s, prompt "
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
m_noarena:  .asciz "CHAT no free memory for the model arena\r\n"
m_tmplfail: .asciz "CHAT template too long\r\n"
m_engfail:  .asciz "CHAT engine init failed "
s_fim:      .ascii "/fim"
s_fimmax:   .ascii "/fimmax"
s_end:      .ascii "/end"
m_fimready: .asciz "FIM-READY\r\n"
m_fimhint:  .asciz "(paste the code, <CURSOR> marks the gap, then a line /end; Esc cancels)\r\n"
m_fimcancel: .asciz "\r\nfim cancelled\r\n"
m_fimtok:   .asciz "\r\nfim: "
m_fimtok2:  .asciz " prompt tokens\r\n"
m_fimbegin: .asciz "FIM-BEGIN\r\n"
m_fimend:   .asciz "\r\nFIM-END\r\n"
m_fimns:    .asciz "fim not supported by this model\r\n"
m_fimlong:  .asciz "fim block too long (16384 bytes with the template strings)\r\n"
m_fimctx:   .asciz "fim prompt too long for the context\r\n"
m_fimmax:   .asciz "fimmax="
m_fimuse:   .asciz "usage: /fimmax [N]\r\n"
#ifdef CHAT_TRACE
m_tp:       .asciz "CHAT prompt:"
m_tg:       .asciz "CHAT gen:"
#endif
#ifdef HAVE_SETS
.global slot_names
.balign 8
#include "sets.inc"
#endif
.section .bss
.balign 16
chat_line:     .skip CHAT_LINE
chat_ids_buf:  .skip (CHAT_IDS_I * 4)
chat_gen_buf:  .skip (CHAT_GENMAX * 4 + 16)
chat_text:     .skip CHAT_TEXT
chat_dec:      .skip CHAT_DEC
chat_fim_buf:  .skip (FIM_BUF + 8)       // /fim paste block
chat_fim_text: .skip FIM_TEXT           // assembled FIM prompt text
chat_fim_ids:  .skip (FIM_IDS * 4)
chat_fimmax:   .skip 8                  // /fimmax (shared by all slots)
chat_prev:     .skip CHAT_LINE      // last entered line (up arrow)
.balign 8
chat_prev_n:   .skip 8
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
chat_sys_pend: .skip 8              // snapshot when this many prompt ids are fed (0: none)
.balign 8
chat_sys_pos:  .skip 8              // per slot from here (SYSC_SZ): KV positions 0..pos-1 hold the system turn
chat_sys_hn:   .skip 8              // chat_hist_n and chat_hist right after the system turn
chat_sys_hist: .skip (CHAT_HIST * 4)
chat_sys_ids:  .skip (SYS_IDS * 4)  // ids of the system part (BOS included)
// Per-slot state, one table of (address, length) ranges (slot_copy). Everything a conversation owns:
// model_state, engine_state, the template/system-prompt group (chat_kind .. chat_sys), the sampler,
// the token log and the repetition-penalty history. chat_timing, the scratch buffers and the caps are
// shared.
.section .rodata
.balign 8
slot_ranges:
    .quad   model_state, S_STATE_SZ
    .quad   engine_state, 664           // E_SIZE (engine.S)
    .quad   chat_kind, CHAT_GRP_SZ
    .quad   chat_samp, 24
    .quad   chat_ctxlog, (CHAT_LOGMAX * 4)
    .quad   chat_hist_n, 8
    .quad   chat_hist, (CHAT_HIST * 4)
    .quad   chat_sys_pos, SYSC_SZ
.section .bss
.balign 16
slot_save:      .skip (MODEL_SLOTS * SLOT_SZ)
.balign 8
slot_pos:       .skip (MODEL_SLOTS * 8)
slot_active:    .skip 8
