// Finds, validates and loads the model file. See model.inc for the delivery modes, the v2
// header, the tensor table and the model_state layout. No model dimension is a constant
// here: everything comes from the file header at runtime.
#include "model.inc"
.global model_locate
.global model_scan
.global slot_tab
.global slot_n
.global model_check
.global model_load
.global model_unload
.global model_find_tensor
.global model_report
.global model_state

// FDEC/FHEX print " label" then a u32 field of the state pointed to by x19 (decimal / hex).
.macro FSTR lbl
    .pushsection .rodata
90: .asciz "\lbl"
    .popsection
    adr     x0, 90b
    bl      uart_puts
.endm
.macro FDEC lbl, off
    FSTR    "\lbl"
    ldr     w0, [x19, #\off]
    bl      uart_put_dec
.endm
.macro FHEX lbl, off
    FSTR    "\lbl"
    ldr     w0, [x19, #\off]
    bl      uart_put_hex32
.endm

.section .text
// model_locate() -> w0 status (0 ok, 1 none: first word is zero, 2 invalid),
//                   x1 base address, x2 total size (0 unless ok). Clobbers x3-x12.
model_locate:
#ifdef MODEL_LINKED
    ldr     x1, =__model_start
    ldr     x3, =__model_end
    sub     x3, x3, x1              // largest size the linked section can hold
#else
    ldr     x1, =MODEL_BASE
    ldr     x3, =MODEL_MAX
#endif
// model_check(x1 base, x3 size limit) -> w0 status (0 ok, 1 none, 2 invalid), x2 total size
// (0 unless ok). Checks magic, version, header size, total size, nonzero dimensions,
// n_heads % n_kv_heads == 0, even head_dim, and that the tensor table, every tensor
// (data and row/group scales; INT4 needs a group size that is a nonzero multiple of 16), the
// tokenizer blob, the rope table and the chat template block lie inside the file with
// 64-byte aligned offsets (the template needs no alignment). Preserves x1; clobbers x3-x12.
model_check:
    ldr     x4, [x1]
    cbz     x4, 1f
    ldr     x5, =MODEL_MAGIC
    cmp     x4, x5
    b.ne    2f
    ldr     w4, [x1, #H_VERSION]
    cmp     w4, #MODEL_VERSION
    b.ne    2f
    ldr     w4, [x1, #H_HDRSIZE]
    cmp     w4, #MODEL_HDR_SIZE
    b.ne    2f
    ldr     x2, [x1, #H_TOTAL]
    cmp     x2, #MODEL_HDR_SIZE
    b.lo    2f
    cmp     x2, x3
    b.hi    2f
    tst     x2, #63
    b.ne    2f
    // Dimensions must be nonzero.
    ldr     w4, [x1, #H_LAYERS]
    cbz     w4, 2f
    ldr     w4, [x1, #H_HIDDEN]
    cbz     w4, 2f
    ldr     w4, [x1, #H_FFN]
    cbz     w4, 2f
    ldr     w4, [x1, #H_VOCAB]
    cbz     w4, 2f
    ldr     w4, [x1, #H_CTX]
    cbz     w4, 2f
    ldr     w4, [x1, #H_HEADS]
    cbz     w4, 2f
    ldr     w5, [x1, #H_KVHEADS]
    cbz     w5, 2f
    udiv    w6, w4, w5
    msub    w6, w6, w5, w4          // n_heads % n_kv_heads
    cbnz    w6, 2f
    ldr     w4, [x1, #H_HEADDIM]
    cbz     w4, 2f
    tbnz    w4, #0, 2f              // RoPE pairs need an even head_dim
    ldr     w7, [x1, #H_NTENSORS]
    cbz     w7, 2f
    // Tensor table.
    ldr     x4, [x1, #H_TABLE]
    tst     x4, #63
    b.ne    2f
    cmp     x4, x2
    b.hs    2f
    lsl     x5, x7, #6
    add     x6, x4, x5
    cmp     x6, x2
    b.hi    2f
    add     x6, x1, x4              // first entry
3:  ldr     w8, [x6, #T_TYPE]
    cmp     w8, #TT_INT4
    b.hi    2f
    ldr     w8, [x6, #T_ROWS]
    cbz     w8, 2f
    ldr     w9, [x6, #T_COLS]
    cbz     w9, 2f
    ldr     x10, [x6, #T_OFF]
    tst     x10, #63
    b.ne    2f
    cmp     x10, x2
    b.hi    2f
    ldr     x11, [x6, #T_BYTES]
    cmp     x11, x2
    b.hi    2f
    add     x11, x10, x11
    cmp     x11, x2
    b.hi    2f
    ldr     w12, [x6, #T_TYPE]
    ldr     x10, [x6, #T_RSCALE]
    cmp     w12, #TT_INT4
    b.ne    10f
    cbz     x10, 2f                 // INT4 needs its group scales
    ldr     w12, [x6, #T_GROUP]
    cbz     w12, 2f
    tst     w12, #15
    b.ne    2f                      // group size must be a multiple of 16
    add     x5, x9, x12
    sub     x5, x5, #1
    udiv    x5, x5, x12             // groups per row
    mul     x11, x8, x5             // rows * groups (< 2^64)
    cmp     x11, x2
    b.hi    2f
    b       11f
10: cbz     x10, 4f
    mov     x11, x8                 // rows
11: lsl     x11, x11, #2            // 4 bytes per f32 scale (per row, or per row and group)
    cmp     x10, x2
    b.hi    2f
    add     x10, x10, x11
    cmp     x10, x2
    b.hi    2f
4:  add     x6, x6, #T_SIZE_ENT
    subs    w7, w7, #1
    b.ne    3b
    // Tokenizer blob and rope table: offset and size each within the file, sum too.
    ldr     x4, [x1, #H_TOK]
    ldr     x5, [x1, #H_TOKSZ]
    cmp     x4, x2
    b.hi    2f
    cmp     x5, x2
    b.hi    2f
    add     x4, x4, x5
    cmp     x4, x2
    b.hi    2f
    ldr     x4, [x1, #H_ROPE]
    ldr     x5, [x1, #H_ROPESZ]
    cmp     x4, x2
    b.hi    2f
    cmp     x5, x2
    b.hi    2f
    add     x4, x4, x5
    cmp     x4, x2
    b.hi    2f
    // Chat template block (instruct models): kind 0, 1 or 2 (2 = FIM base model, FEAT-003); kinds 1 and 2 need the blob inside the
    // file with at least three NUL bytes, and a stop id of -1 or below the vocabulary size.
    ldr     w4, [x1, #H_CHAT]
    cbz     w4, 12f
    cmp     w4, #2
    b.hi    2f
    ldr     x4, [x1, #H_TMPL]
    ldr     x5, [x1, #H_TMPLSZ]
    cmp     x5, #3
    b.lo    2f
    cmp     x4, x2
    b.hs    2f
    cmp     x5, x2
    b.hi    2f
    add     x6, x4, x5
    cmp     x6, x2
    b.hi    2f
    add     x6, x1, x4
    mov     w7, #0
13: ldrb    w9, [x6], #1
    cmp     w9, #0
    cinc    w7, w7, eq
    subs    x5, x5, #1
    b.ne    13b
    cmp     w7, #3
    b.lo    2f
    ldr     w4, [x1, #H_STOP]
    cmn     w4, #1
    b.eq    12f
    ldr     w5, [x1, #H_VOCAB]
    cmp     w4, w5
    b.hs    2f                      // unsigned: any other negative id is rejected too
12: mov     w0, #0
    ret
1:  mov     w0, #1
    mov     x2, #0
    ret
2:  mov     w0, #2
    mov     x2, #0
    ret

// model_load(x0 = base) -> w0 status (0 ok, 1 none, 2 invalid). Validates the file, then
// fills model_state with the parsed hyperparameters, the table/tokenizer/rope pointers and
// the entries of the token embedding, output head and final norm. KV, position and sampler
// fields start at zero; S_KV is set to the heap base for the engine. Clobbers x1-x12.
model_load:
    stp     x29, x30, [sp, #-16]!
    mov     x1, x0
#ifdef MODEL_LINKED
    ldr     x3, =__model_end
    sub     x3, x3, x1
#else
    ldr     x3, =MODEL_MAX
#endif
    bl      model_check
    cbnz    w0, 9f
    bl      model_unload            // clear any previous model first (x1, x2 preserved)
    ldr     x9, =model_state
    str     x1, [x9, #S_BASE]
    str     x2, [x9, #S_SIZE]
    add     x10, x1, #H_LAYERS
    add     x11, x9, #S_LAYERS
    .rept   (HP_BYTES / 16)
    ldp     x4, x5, [x10], #16
    stp     x4, x5, [x11], #16
    .endr
    ldr     x4, [x1, #H_TABLE]
    add     x4, x1, x4
    str     x4, [x9, #S_TABLE]
    ldr     x5, [x1, #H_TOK]
    add     x4, x1, x5
    cmp     x5, #0
    csel    x4, xzr, x4, eq
    str     x4, [x9, #S_TOK]
    ldr     x4, [x1, #H_TOKSZ]
    str     x4, [x9, #S_TOKSZ]
    ldr     x5, [x1, #H_ROPE]
    add     x4, x1, x5
    cmp     x5, #0
    csel    x4, xzr, x4, eq
    str     x4, [x9, #S_ROPE]
    ldr     x4, [x1, #H_ROPESZ]
    str     x4, [x9, #S_ROPESZ]
    // Find the global tensors: ids GLOBAL_ID + {0 embd, 1 output, 2 final norm}.
    mov     w8, #0xFF00
    movk    w8, #0xFF, lsl #16      // GLOBAL_ID = 0xFFFF00
    ldr     w5, [x9, #S_NTENSORS]
    ldr     x6, [x9, #S_TABLE]
    add     x11, x9, #S_EMBD
5:  ldr     w7, [x6, #T_ID]
    sub     w10, w7, w8
    cmp     w10, #R_FNORM
    b.hi    6f
    str     x6, [x11, x10, lsl #3]
6:  add     x6, x6, #T_SIZE_ENT
    subs    w5, w5, #1
    b.ne    5b
    ldr     x4, [x9, #S_EMBD]
    cbz     x4, 8f
    ldr     x4, [x9, #S_FNORM]
    cbz     x4, 8f
    ldr     w4, [x9, #S_FLAGS]
    tbnz    w4, #0, 7f              // tied: the embedding is the head
    ldr     x4, [x9, #S_OUT]
    cbz     x4, 8f
7:  ldr     x4, =engine_arena       // per-slot heap start (src/chat.S), else the window end
    ldr     x4, [x4]
    ldr     x5, =HEAP_BASE
    cmp     x4, #0
    csel    x4, x5, x4, eq
    str     x4, [x9, #S_KV]
    mov     w4, #1
    str     w4, [x9, #S_LOADED]
    mov     w0, #0
    b       9f
8:  bl      model_unload
    mov     w0, #2
9:  ldp     x29, x30, [sp], #16
    ret

// model_known_name(x1 = header, x5 = header name pointer) -> x5 = the name of a known model, recognised
// by vocab, layers, hidden size and heads (mid_tab), or x5 unchanged (an empty name: "model<N>").
// Names match the card stems in lower case (prep-sd-pi5-card.sh). Clobbers x6-x12.
model_known_name:
    ldr     w6, [x1, #H_VOCAB]
    ldr     w7, [x1, #H_LAYERS]
    ldr     w8, [x1, #H_HIDDEN]
    ldr     w9, [x1, #H_HEADS]
    adr     x10, mid_tab
1:  ldr     x11, [x10, #16]
    cbz     x11, 9f
    ldp     w11, w12, [x10]
    cmp     w11, w6
    b.ne    2f
    cmp     w12, w7
    b.ne    2f
    ldp     w11, w12, [x10, #8]
    cmp     w11, w8
    b.ne    2f
    cmp     w12, w9
    b.ne    2f
    ldr     x5, [x10, #16]
    ret
2:  add     x10, x10, #24
    b       1b
9:  ret
.balign 8
mid_tab:    // vocab, layers, hidden, heads -> name
    .word   32002, 24, 1536, 16
    .quad   mn_bitnet
    .word   32768, 24, 2048, 16
    .quad   mn_falcon1b
    .word   32768, 32, 2048, 16
    .quad   mn_falcon3b
    .word   50304, 24, 1280, 20
    .quad   mn_tri560
    .word   50304, 24, 1536, 24
    .quad   mn_tri830
    .word   32000, 22, 2048, 32
    .quad   mn_tinyllama
    .quad   0, 0, 0
mn_bitnet:    .asciz "bitnet"
mn_falcon1b:  .asciz "falcon1b"
mn_falcon3b:  .asciz "falcon3b"
mn_tri560:    .asciz "trilm560"
mn_tri830:    .asciz "trilm830"
mn_tinyllama: .asciz "tinyllama"
.balign 4
// model_scan(x0 = first file base, x1 = window end) -> w0 = number of valid models (also in slot_n).
// Walks files placed back to back: each next file starts at align_up(base + total size, 2 MiB). A
// word that is not the magic ends the scan quietly (zero fill, end of the card's files); a header
// with the magic that model_check rejects ends it with "MODEL invalid at slot N". At most MODEL_SLOTS.
// Fills slot_tab (base, size, name pointer, arena 0). Clobbers x0-x12.
model_scan:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
    ldr     x22, =slot_tab
1:  cmp     x21, #MODEL_SLOTS
    b.hs    8f
    cmp     x19, x20
    b.hs    8f
    ldr     x4, [x19]
    ldr     x5, =MODEL_MAGIC
    cmp     x4, x5
    b.ne    8f
    mov     x1, x19
    sub     x3, x20, x19
    bl      model_check
    cbnz    w0, 7f
    add     x4, x22, x21, lsl #5
    stp     x1, x2, [x4]
    add     x5, x1, #H_NAME
    ldrb    w6, [x5]                // no name in the header: the kernel's table of known models
    cbnz    w6, 94f
    bl      model_known_name
94:
#ifdef HAVE_SETS
    // sidecar names (sets.inc slot_names, written at card-prep time) win over the header name
    ldr     x6, =slot_names
    mov     x7, #0
91: ldr     x8, [x6, x7, lsl #3]
    cbz     x8, 92f
    cmp     x7, x21
    b.eq    93f
    add     x7, x7, #1
    b       91b
93: mov     x5, x8
92:
#endif
    str     x5, [x4, #SL_NAME]
    str     xzr, [x4, #SL_ARENA]
    add     x19, x1, x2
    ldr     x6, =0x1FFFFF
    add     x19, x19, x6
    bic     x19, x19, x6
    add     x21, x21, #1
    b       1b
7:  adr     x0, m_slotbad
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
8:  ldr     x0, =slot_n
    str     x21, [x0]
    mov     w0, w21
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// model_unload() clears model_state: hyperparameters, pointers, KV cache pointer and
// contents (S_KV, S_KVSZ bytes), position and sampler state, then engine_reset.
// Preserves x1, x2.
// Clobbers x3-x5.
model_unload:
    ldr     x3, =model_state
    ldr     x4, [x3, #S_KV]
    ldr     x5, [x3, #S_KVSZ]
    cbz     x4, 2f
    cbz     x5, 2f
1:  stp     xzr, xzr, [x4], #16     // KV size is a multiple of 16 (engine's rule)
    subs    x5, x5, #16
    b.hi    1b
2:  .rept   (S_STATE_SZ / 16)
    stp     xzr, xzr, [x3], #16
    .endr
    b       engine_reset            // engine state too (clobbers x3-x5 only)

// model_find_tensor(w0 = id) -> x0 table entry pointer, or 0. Needs a loaded model.
// Clobbers x1-x3.
model_find_tensor:
    ldr     x1, =model_state
    ldr     w2, [x1, #S_NTENSORS]
    ldr     x1, [x1, #S_TABLE]
    cbz     x1, 3f
1:  cbz     w2, 3f
    ldr     w3, [x1, #T_ID]
    cmp     w3, w0
    b.eq    2f
    add     x1, x1, #T_SIZE_ENT
    sub     w2, w2, #1
    b       1b
2:  mov     x0, x1
    ret
3:  mov     x0, #0
    ret

// model_report() prints "MODEL none" or "MODEL invalid", or for a valid file
// "MODEL ok size=<hex64>", the "MODEL cfg ..." line from model_load and the result of
// model_unload ("MODEL unload ok"). Clobbers x0-x12.
model_report:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    bl      model_locate
    cmp     w0, #1
    b.eq    1f
    cmp     w0, #2
    b.eq    2f
    mov     x20, x1                 // base
    mov     x21, x2                 // size
    adr     x0, m_ok
    bl      uart_puts
    mov     x0, x21
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    mov     x0, x20
    bl      model_load
    cbnz    w0, 4f
    ldr     x19, =model_state
    adr     x0, m_cfg
    bl      uart_puts
    FDEC    "L=", S_LAYERS
    FDEC    " H=", S_HIDDEN
    FDEC    " F=", S_FFN
    FDEC    " NH=", S_HEADS
    FDEC    " NKV=", S_KVHEADS
    FDEC    " HD=", S_HEADDIM
    FDEC    " V=", S_VOCAB
    FDEC    " CTX=", S_CTX
    FHEX    " THETA=0x", S_THETA
    FHEX    " EPS=0x", S_EPS
    FDEC    " FL=", S_FLAGS
    FDEC    " AB=", S_ACTBITS
    FDEC    " ACT=", S_ACTKIND
    FDEC    " TOK=", S_TOKKIND
    FDEC    " NT=", S_NTENSORS
    FDEC    " BOS=", S_BOS
    FDEC    " EOS=", S_EOS
    adr     x0, m_nl
    bl      uart_puts
    bl      model_unload
    ldr     x19, =model_state
    ldr     w0, [x19, #S_LAYERS]
    ldr     w1, [x19, #S_LOADED]
    ldr     x2, [x19, #S_TABLE]
    orr     x0, x0, x1
    orr     x0, x0, x2
    cbnz    x0, 5f
    adr     x0, m_unl
    bl      uart_puts
    b       9f
4:  adr     x0, m_lfail
    bl      uart_puts
    b       9f
5:  adr     x0, m_ufail
    bl      uart_puts
    b       9f
1:  adr     x0, m_none
    bl      uart_puts
    b       9f
2:  adr     x0, m_bad
    bl      uart_puts
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
.section .rodata
m_ok:    .asciz "MODEL ok size="
m_cfg:   .asciz "MODEL cfg "
m_none:  .asciz "MODEL none\r\n"
m_bad:   .asciz "MODEL invalid\r\n"
m_unl:   .asciz "MODEL unload ok\r\n"
m_lfail: .asciz "MODEL load FAIL\r\n"
m_ufail: .asciz "MODEL unload FAIL\r\n"
m_nl:    .asciz "\r\n"
m_slotbad: .asciz "MODEL invalid at slot "
.section .bss
.balign 64
model_state: .skip S_STATE_SZ
.balign 8
slot_n:     .skip 8
slot_tab:   .skip (MODEL_SLOTS * SL_SIZE)
