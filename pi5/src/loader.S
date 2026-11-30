// Card model loader (FEAT-004 of pi5-sd-loader): models on the SD card's FAT32 volume are listed at boot
// and read into allocator memory when /model asks for them.
//
// Card layout (decision 10): /MODELS/STEM.BIN is a model, or piece 0 of a split model; STEM.B01, STEM.B02 ...
// are the following pieces (consecutive, every piece except the last a multiple of 2 MiB, the sum of the
// sizes is the header's H_TOTAL, or up to 2 MiB more: files padded by pack_model.py --pad-2mb). /MODELS/MODELS.TXT (optional, first 4095 bytes read): one entry per
// line, `STEM [NAME]` (order = slot order, NAME overrides the display name), `#` comments, `boot=NAME` (the
// model that is active at start); CR/LF both accepted, unknown stems and over-long tokens ignored.
// Name precedence: MODELS.TXT NAME, else the STEM in lower case (the header H_NAME is ignored for card models). Card models follow the initramfs models in
// slot_tab (base 0 = not resident, size = total bytes) with their bookkeeping in slot_x (model.inc SX_*).
//
//   card_boot()      after model_scan: sd_init, fat_mount, scan /MODELS, mem_init, append the card slots.
//                    Prints `SD: init failed rc N` / the fat messages / `card: ...` notes; any failure leaves the
//                    initramfs path as it was. Also calls mem_init (once) when there is anything to run.
//   card_load(x0=slot) -> w0 0 ok / 1 failed (message printed, memory given back): allocates the model's
//                    granules (evicting least recently used card models, slot_evict_lru in chat.S), reads the
//                    pieces one after the other into consecutive memory with progress, model_check, read-only.
//   slot_touch(x0=slot) sets the slot's use tick. ld_noroom(x0=slot) prints `no room for NAME`.
// All functions keep x19-x28 and clobber x0-x17. Every disk wait is bounded inside sd_read.
// -DSD_OFF skips the card (also in the SD_TEST / FAT_TEST kernels). -DLOADER_MUTATE (test only): 1 = a card load skips eviction, 2 = the pieces after the first land at the start of the file.
#include "model.inc"
.global card_boot
.global card_load
.global slot_touch
.global ld_noroom
.global slot_x
.global ld_target
.global ld_tick
.global ld_bootslot
.section .text
// ld_streq(x0 = a, x1 = b) -> w0 1 when the two NUL-terminated strings are equal. Clobbers x2-x4.
ld_streq:
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    8f
    cbnz    w2, 1b
    mov     w0, #1
    ret
8:  mov     w0, #0
    ret
// ld_name11(x0 = slot_x/candidate entry, w1 = piece index) writes the raw 11-byte name of that piece
// into ld_n11: stem padded with spaces + BIN (piece 0) or B00..B99. Clobbers x2-x5.
ld_name11:
    add     x2, x0, #SX_STEM
    ldr     x3, =ld_n11
    mov     x4, #0
1:  ldrb    w5, [x2, x4]
    cbz     w5, 2f
    strb    w5, [x3, x4]
    add     x4, x4, #1
    cmp     x4, #8
    b.lo    1b
2:  cmp     x4, #8
    b.hs    3f
    mov     w5, #' '
    strb    w5, [x3, x4]
    add     x4, x4, #1
    b       2b
3:  mov     w5, #'B'
    strb    w5, [x3, #8]
    cbnz    w1, 4f
    mov     w5, #'I'
    strb    w5, [x3, #9]
    mov     w5, #'N'
    strb    w5, [x3, #10]
    ret
4:  mov     w5, #10
    udiv    w4, w1, w5
    msub    w2, w4, w5, w1
    add     w4, w4, #'0'
    add     w2, w2, #'0'
    strb    w4, [x3, #9]
    strb    w2, [x3, #10]
    ret
// ld_msg(x0 = entry, x1 = tail message): prints "card: STEM" and the tail. Clobbers x0-x4.
ld_msg:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    add     x19, x0, #SX_STEM
    mov     x20, x1
    adr     x0, m_card
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    mov     x0, x20
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// ld_noroom(x0 = slot): "no room for NAME". Clobbers x0-x4.
ld_noroom:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x0
    adr     x0, m_noroom
    bl      uart_puts
    mov     x0, x19
    bl      chat_slot_name
    adr     x0, m_nl
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// slot_touch(x0 = slot): use tick of the slot = ++ld_tick. Clobbers x0-x3.
slot_touch:
    ldr     x1, =ld_tick
    ldr     x2, [x1]
    add     x2, x2, #1
    str     x2, [x1]
    ldr     x3, =slot_x
    add     x3, x3, x0, lsl #7
    str     x2, [x3, #SX_TICK]
    ret
// ld_rest(x0 = dst 32 bytes, x1 = p, x2 = end) -> x0 = p at the end of the line ('\n' or end). Copies the
// printable characters up to 31 (anything below 0x20 ends the text), strips trailing blanks, NUL
// terminates. Clobbers x3-x8.
ld_rest:
    mov     x3, #0
1:  cmp     x1, x2
    b.hs    5f
    ldrb    w4, [x1]
    cmp     w4, #10
    b.eq    5f
    add     x1, x1, #1
    cmp     w4, #0x20
    b.lo    1b                      // CR, tab ...: not part of the name
    cmp     w4, #0x7E
    b.hi    1b
    cmp     x3, #31
    b.hs    1b
    strb    w4, [x0, x3]
    add     x3, x3, #1
    b       1b
5:  strb    wzr, [x0, x3]
6:  cbz     x3, 7f
    sub     x5, x3, #1
    ldrb    w4, [x0, x5]
    cmp     w4, #' '
    b.ne    7f
    strb    wzr, [x0, x5]
    mov     x3, x5
    b       6b
7:  mov     x0, x1
    ret
// ld_token(x0 = dst, x1 = p, x2 = end) -> x0 = p after the token, w1 = length (9 = longer than 8).
// Upper-cases into dst (NUL terminated, at most 8 characters kept). Clobbers x3-x6.
ld_token:
    mov     x3, #0
1:  cmp     x1, x2
    b.hs    5f
    ldrb    w4, [x1]
    cmp     w4, #' '
    b.eq    5f
    cmp     w4, #9
    b.eq    5f
    cmp     w4, #10
    b.eq    5f
    cmp     w4, #13
    b.eq    5f
    add     x1, x1, #1
    sub     w5, w4, #'a'
    cmp     w5, #25
    b.hi    2f
    sub     w4, w4, #32
2:  cmp     x3, #8
    b.hs    3f
    strb    w4, [x0, x3]
3:  add     x3, x3, #1
    b       1b
5:  cmp     x3, #8
    mov     x5, x3
    mov     x6, x3
    b.ls    6f
    mov     x5, #9
    mov     x6, #8
6:  strb    wzr, [x0, x6]
    mov     x0, x1
    mov     w1, w5
    ret
// card_scan() -> x0 = number of candidates found in /MODELS (also ld_ncand). Candidates (ld_cand, SX_*
// layout) are complete models: header magic, total size = sum of the pieces = H_TOTAL. Problems print
// `card: STEM <reason>` and skip that model. At most CARD_MAXCAND candidates.
card_scan:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x0, =ld_ncand
    str     xzr, [x0]
    mov     x21, #0                 // candidates
    ldr     x0, =fat_vol
    ldr     w0, [x0, #40]           // root cluster
    ldr     x1, =n11_models
    bl      fat_find
    cbnz    w0, 90f
    tst     w3, #0x10
    b.eq    90f
    ldr     x0, =ld_models_cl
    str     x1, [x0]
    ldr     x19, =ld_ds
    ldr     x20, =ld_ent
    mov     x0, x19
    bl      fat_dir_open
1:  mov     x0, x19
    mov     x1, x20
    bl      fat_dir_next
    cbnz    w0, 9f
    ldrb    w2, [x20, #11]
    tst     w2, #0x10
    b.ne    1b
    ldrb    w2, [x20]
    cmp     w2, #'.'
    b.eq    1b
    ldrb    w2, [x20, #8]
    cmp     w2, #'B'
    b.ne    1b
    ldrb    w2, [x20, #9]
    cmp     w2, #'I'
    b.ne    1b
    ldrb    w2, [x20, #10]
    cmp     w2, #'N'
    b.ne    1b
    ldr     w24, [x20, #16]         // size of piece 0
    cbz     w24, 1b
    cmp     x21, #CARD_MAXCAND
    b.lo    2f
    adr     x0, m_toomany
    bl      uart_puts
    b       9f
2:  ldr     w25, [x20, #12]         // first cluster
    ldr     x22, =ld_cand
    mov     x0, #SX_SIZE
    madd    x22, x21, x0, x22
    mov     x0, x22                 // clear the entry
    mov     x1, #(SX_SIZE / 8)
3:  str     xzr, [x0], #8
    subs    x1, x1, #1
    b.ne    3b
    mov     x2, #8                  // stem: the name without trailing blanks
4:  cbz     x2, 5f
    sub     x3, x2, #1
    ldrb    w4, [x20, x3]
    cmp     w4, #' '
    b.ne    5f
    mov     x2, x3
    b       4b
5:  cbz     x2, 1b
    mov     x3, #0
6:  ldrb    w4, [x20, x3]
    add     x5, x22, #SX_STEM
    strb    w4, [x5, x3]
    add     x3, x3, #1
    cmp     x3, x2
    b.lo    6b
    mov     x23, #1                 // pieces
    mov     x26, x24                // total
    mov     x27, #0                 // 1 = a piece before the last is not a multiple of 2 MiB
    mov     x28, x24                // size of the previous piece
7:  cmp     x23, #99
    b.hs    10f
    mov     x0, x22
    mov     w1, w23
    bl      ld_name11
    ldr     x0, =ld_models_cl
    ldr     x0, [x0]
    ldr     x1, =ld_n11
    bl      fat_find
    cbnz    w0, 10f
    tst     w3, #0x10
    b.ne    10f
    cbz     x2, 10f
    tst     x28, #0x1FFFFF
    b.eq    8f
    mov     x27, #1
8:  add     x26, x26, x2
    mov     x28, x2
    add     x23, x23, #1
    b       7b
10: str     w23, [x22, #SX_NPIECES]
    str     x26, [x22, #SX_TOTAL]
    cmp     w24, #MODEL_HDR_SIZE
    b.lo    20f
    mov     x0, x25                 // header sector of piece 0
    bl      fat_cluster_lba
    mov     x1, #1
    ldr     x2, =ld_buf
    bl      sd_read
    cbnz    w0, 21f
    ldr     x2, =ld_buf
    ldr     x3, [x2]
    ldr     x4, =MODEL_MAGIC
    cmp     x3, x4
    b.ne    20f
    cbnz    x27, 22f
    ldr     x3, [x2, #H_TOTAL]      // the files may carry zero padding after the model (pack_model.py --pad-2mb):
    cmp     x3, x26                 // H_TOTAL <= sum of the pieces < H_TOTAL + 2 MiB
    b.hi    23f
    sub     x4, x26, x3
    cmp     x4, #0x200000
    b.hs    23f
    add     x3, x22, #SX_STEM       // display name: the stem in lower case (the header name is not used,
    add     x4, x22, #SX_NAME       // the card's names belong to the card; MODELS.TXT NAME overrides it later)
    mov     x5, #0
12: ldrb    w6, [x3, x5]
    cbz     w6, 13f
    sub     w7, w6, #'A'
    cmp     w7, #25
    b.hi    11f
    add     w6, w6, #('a' - 'A')
11: strb    w6, [x4, x5]
    add     x5, x5, #1
    cmp     x5, #31
    b.lo    12b
13: strb    wzr, [x4, x5]
    add     x21, x21, #1
    b       1b
20: mov     x0, x22                 // not a model
    adr     x1, m_invalid
    bl      ld_msg
    b       1b
21: mov     x0, x22
    adr     x1, m_rderr
    bl      ld_msg
    b       1b
22: mov     x0, x22
    adr     x1, m_badpiece
    bl      ld_msg
    b       1b
23: mov     x0, x22
    adr     x1, m_incompl
    bl      ld_msg
    b       1b
90: cbz     w0, 9f                  // no usable /MODELS directory: one note (not for a read error)
    cmp     w0, #1
    b.ne    9f
    adr     x0, m_nodir
    bl      uart_puts
9:  ldr     x0, =ld_ncand
    str     x21, [x0]
    mov     x0, x21
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// ld_parse(): reads /MODELS/MODELS.TXT (when present) and orders the candidates: ld_order[] gets the
// candidate numbers named in the file, in file order; boot=NAME fills ld_bootname.
ld_parse:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ldr     x0, =ld_norder
    str     xzr, [x0]
    ldr     x0, =ld_bootname
    strb    wzr, [x0]
    ldr     x0, =ld_models_cl
    ldr     x0, [x0]
    ldr     x1, =n11_modelstxt
    bl      fat_find
    cbnz    w0, 90f
    tst     w3, #0x10
    b.ne    90f
    cbz     x2, 90f
    mov     x3, #4095
    cmp     x2, x3
    csel    x2, x2, x3, ls
    mov     x20, x2                 // bytes to read
    mov     x0, x1
    mov     x1, x20
    ldr     x2, =ld_txt
    mov     x3, #0
    bl      fat_read
    cbnz    w0, 90f
    ldr     x19, =ld_txt
    add     x20, x19, x20
    strb    wzr, [x20]
10: cmp     x19, x20
    b.hs    90f
    ldrb    w0, [x19]
    cmp     w0, #' '
    b.eq    11f
    cmp     w0, #9
    b.eq    11f
    cmp     w0, #10
    b.eq    11f
    cmp     w0, #13
    b.ne    12f
11: add     x19, x19, #1
    b       10b
12: cmp     w0, #'#'
    b.eq    80f
    sub     x1, x20, x19
    cmp     x1, #5
    b.lo    20f
    ldr     w2, [x19]
    ldr     w3, =0x746f6f62         // "boot"
    cmp     w2, w3
    b.ne    20f
    ldrb    w2, [x19, #4]
    cmp     w2, #'='
    b.ne    20f
    ldr     x0, =ld_bootname
    add     x1, x19, #5
    mov     x2, x20
    bl      ld_rest
    mov     x19, x0
    b       10b
20: ldr     x0, =ld_tok
    mov     x1, x19
    mov     x2, x20
    bl      ld_token
    mov     x19, x0
    mov     w21, w1                 // token length (9 = too long)
21: cmp     x19, x20
    b.hs    22f
    ldrb    w0, [x19]
    cmp     w0, #' '
    b.eq    23f
    cmp     w0, #9
    b.ne    22f
23: add     x19, x19, #1
    b       21b
22: ldr     x0, =ld_nm
    mov     x1, x19
    mov     x2, x20
    bl      ld_rest
    mov     x19, x0
    cmp     w21, #8
    b.hi    10b
    mov     x22, #0
30: ldr     x0, =ld_ncand
    ldr     x0, [x0]
    cmp     x22, x0
    b.hs    10b
    ldr     x4, =ld_cand
    mov     x5, #SX_SIZE
    madd    x4, x22, x5, x4
    ldr     w2, [x4, #SX_PLACED]
    cbnz    w2, 31f
    add     x0, x4, #SX_STEM
    ldr     x1, =ld_tok
    bl      ld_streq
    cbz     w0, 31f
    ldr     x4, =ld_cand
    mov     x5, #SX_SIZE
    madd    x4, x22, x5, x4
    mov     w2, #1
    str     w2, [x4, #SX_PLACED]
    ldr     x3, =ld_norder
    ldr     x5, [x3]
    ldr     x6, =ld_order
    strb    w22, [x6, x5]
    add     x5, x5, #1
    str     x5, [x3]
    ldr     x1, =ld_nm
    ldrb    w2, [x1]
    cbz     w2, 10b
    add     x0, x4, #SX_OVR
    mov     x5, #0
32: ldrb    w6, [x1, x5]
    strb    w6, [x0, x5]
    add     x5, x5, #1
    cmp     x5, #32
    b.lo    32b
    mov     w2, #1
    str     w2, [x4, #SX_OVRF]
    b       10b
31: add     x22, x22, #1
    b       30b
80: cmp     x19, x20                // comment: skip to the end of the line
    b.hs    10b
    ldrb    w0, [x19], #1
    cmp     w0, #10
    b.ne    80b
    b       10b
90: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret
// card_place(): orders the candidates (MODELS.TXT first, then scan order), appends them to slot_tab and
// slot_x after the initramfs slots (at most MODEL_SLOTS), resolves boot=NAME into ld_bootslot.
card_place:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    bl      ld_parse
    ldr     x0, =ld_norder          // the rest in scan order
    ldr     x19, [x0]
    ldr     x0, =ld_ncand
    ldr     x20, [x0]
    mov     x21, #0
1:  cmp     x21, x20
    b.hs    4f
    ldr     x4, =ld_cand
    mov     x5, #SX_SIZE
    madd    x4, x21, x5, x4
    ldr     w2, [x4, #SX_PLACED]
    cbnz    w2, 2f
    mov     w2, #1
    str     w2, [x4, #SX_PLACED]
    ldr     x6, =ld_order
    strb    w21, [x6, x19]
    add     x19, x19, #1
2:  add     x21, x21, #1
    b       1b
4:  mov     x21, #0                 // x19 entries in ld_order
    ldr     x22, =slot_n
5:  cmp     x21, x19
    b.hs    8f
    ldr     x23, [x22]
    cmp     x23, #MODEL_SLOTS
    b.lo    6f
    ldr     x6, =ld_order
    ldrb    w2, [x6, x21]
    ldr     x4, =ld_cand
    mov     x5, #SX_SIZE
    madd    x0, x2, x5, x4
    adr     x1, m_ignored
    bl      ld_msg
    add     x21, x21, #1
    b       5b
6:  ldr     x6, =ld_order
    ldrb    w2, [x6, x21]
    ldr     x4, =ld_cand
    mov     x5, #SX_SIZE
    madd    x4, x2, x5, x4          // candidate
    ldr     x7, =slot_x
    madd    x7, x23, x5, x7         // its slot_x entry
    mov     x8, #0
7:  ldr     x9, [x4, x8]
    str     x9, [x7, x8]
    add     x8, x8, #8
    cmp     x8, #SX_SIZE
    b.lo    7b
    ldr     w9, [x4, #SX_OVRF]
    cbz     w9, 71f
    mov     x8, #0                  // MODELS.TXT name wins
72: add     x10, x4, #SX_OVR
    ldrb    w9, [x10, x8]
    add     x10, x7, #SX_NAME
    strb    w9, [x10, x8]
    add     x8, x8, #1
    cmp     x8, #32
    b.lo    72b
71: mov     w9, #SXF_CARD
    str     w9, [x7, #SX_FLAGS]
    str     xzr, [x7, #SX_TICK]
    ldr     x10, =slot_tab
    add     x10, x10, x23, lsl #5
    str     xzr, [x10]
    ldr     x9, [x7, #SX_TOTAL]
    str     x9, [x10, #SL_FSIZE]
    add     x9, x7, #SX_NAME
    str     x9, [x10, #SL_NAME]
    str     xzr, [x10, #SL_ARENA]
    add     x23, x23, #1
    str     x23, [x22]
    add     x21, x21, #1
    b       5b
8:  ldr     x0, =ld_bootname        // boot=NAME
    ldrb    w1, [x0]
    cbz     w1, 9f
    mov     x21, #0
81: ldr     x2, [x22]
    cmp     x21, x2
    b.hs    85f
    ldr     x1, =slot_tab
    add     x1, x1, x21, lsl #5
    ldr     x1, [x1, #SL_NAME]
    ldr     x0, =ld_bootname
    bl      ld_streq
    cbnz    w0, 82f
    add     x21, x21, #1
    b       81b
82: ldr     x0, =ld_bootslot
    str     x21, [x0]
    b       9f
85: adr     x0, m_noboot
    bl      uart_puts
    ldr     x0, =ld_bootname
    bl      uart_puts
    adr     x0, m_nl
    bl      uart_puts
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #80
    ret
// ld_progress(x0 = bytes done of this piece, x1 = piece size): prints " 10%" ... " 100%" as the overall
// share (ld_off + done of ld_total) passes each tenth. Called by fat_read; clobbers x0-x17.
ld_progress:
    stp     x29, x30, [sp, #-16]!
    ldr     x2, =ld_off
    ldr     x2, [x2]
    add     x0, x0, x2
    ldr     x3, =ld_total
    ldr     x3, [x3]
    mov     x4, #10
    mul     x0, x0, x4
    udiv    x0, x0, x3
    cmp     x0, #10
    csel    x0, x0, x4, ls
    ldr     x5, =ld_tgt
    str     x0, [x5]
1:  ldr     x5, =ld_pct
    ldr     x6, [x5]
    ldr     x7, =ld_tgt
    ldr     x7, [x7]
    cmp     x6, x7
    b.hs    9f
    add     x6, x6, #1
    str     x6, [x5]
    mov     w0, #' '
    bl      uart_putc
    ldr     x5, =ld_pct
    ldr     x6, [x5]
    mov     x7, #10
    mul     x0, x6, x7
    bl      uart_put_dec
    mov     w0, #'%'
    bl      uart_putc
    b       1b
9:  ldp     x29, x30, [sp], #16
    ret
// card_load(x0 = slot) -> w0 0 ok / 1 failed (the message is printed, granules are given back).
card_load:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    ldr     x20, =slot_x
    add     x20, x20, x19, lsl #7
    ldr     x23, [x20, #SX_TOTAL]
    ldr     x1, =0x1FFFFF
    add     x22, x23, x1
    bic     x22, x22, x1            // granule-rounded size
10: mov     x0, x22
    add     x1, x19, #1
    bl      mem_alloc
    cbnz    x0, 11f
#ifdef LOADER_MUTATE
#if LOADER_MUTATE == 1
    b       15f
#endif
#endif
    bl      mem_free_bytes          // evict only when free memory plus every evictable model could hold the file
    mov     x24, x0
    bl      slot_evictable_bytes
    add     x0, x0, x24
    cmp     x0, x22
    b.lo    15f
    bl      slot_evict_lru
    cbnz    w0, 10b
15: mov     x0, x19
    bl      ld_noroom
    mov     w0, #1
    b       99f
11: mov     x21, x0                 // base
    adr     x0, m_loading
    bl      uart_puts
    mov     x0, x19
    bl      chat_slot_name
    mov     w0, #' '
    bl      uart_putc
    mov     x0, x23
    ldr     x1, =0xFFFFF
    add     x0, x0, x1
    lsr     x0, x0, #20
    bl      uart_put_dec
    adr     x0, m_mib
    bl      uart_puts
    mrs     x0, cntvct_el0
    ldr     x1, =ld_t0
    str     x0, [x1]
    ldr     x1, =ld_total
    str     x23, [x1]
    ldr     x1, =ld_pct
    str     xzr, [x1]
    mov     x0, x21
    add     x1, x21, x22
    bl      mmu_set_rw
    cbnz    w0, 83f
    mov     x25, #0                 // offset
    mov     x26, #0                 // piece
12: cmp     x26, #99
    b.hs    80f
    mov     x0, x20
    mov     w1, w26
    bl      ld_name11
    ldr     x0, =ld_models_cl
    ldr     x0, [x0]
    ldr     x1, =ld_n11
    bl      fat_find
    cbnz    w0, 80f
    tst     w3, #0x10
    b.ne    80f
    mov     x27, x1                 // cluster
    mov     x28, x2                 // size
    cbz     x28, 80f
    add     x4, x25, x28
    cmp     x4, x23
    b.hi    81f
    b.eq    13f
    tst     x28, #0x1FFFFF
    b.ne    81f
13: ldr     x0, =ld_off
    str     x25, [x0]
    mov     x0, x27
    mov     x1, x28
    add     x2, x21, x25
#ifdef LOADER_MUTATE
#if LOADER_MUTATE == 2
    cbz     x26, 14f
    mov     x2, x21                 // later pieces land at the start of the file
14:
#endif
#endif
    adr     x3, ld_progress
    bl      fat_read
    cbnz    w0, 82f
    add     x25, x25, x28
    add     x26, x26, #1
    cmp     x25, x23
    b.lo    12b
    mov     x1, x21                 // the whole file is in memory: validate it
    mov     x3, x23
    bl      model_check
    cbnz    w0, 83f
    sub     x4, x23, x2             // H_TOTAL <= total (model_check) and total < H_TOTAL + 2 MiB
    cmp     x4, #0x200000
    b.hs    83f
    mov     x0, x21
    add     x1, x21, x22
    bl      mmu_set_ro
    ldr     x1, =slot_tab
    add     x1, x1, x19, lsl #5
    str     x21, [x1]
    str     x23, [x1, #SL_FSIZE]
    mrs     x0, cntvct_el0          // " ok N.N s"
    ldr     x1, =ld_t0
    ldr     x1, [x1]
    sub     x0, x0, x1
    mov     x2, #10
    mul     x0, x0, x2
    mrs     x3, cntfrq_el0
    udiv    x0, x0, x3
    udiv    x4, x0, x2
    msub    x5, x4, x2, x0
    mov     x20, x5
    mov     x28, x4
    adr     x0, m_ok
    bl      uart_puts
    mov     x0, x28
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    mov     x0, x20
    bl      uart_put_dec
    adr     x0, m_s
    bl      uart_puts
    mov     w0, #0
    b       99f
80: adr     x1, m_incompl
    b       89f
81: adr     x1, m_badpiece
    b       89f
82: adr     x1, m_rderr
    b       89f
83: adr     x1, m_invalid
89: adr     x0, m_nl
    mov     x28, x1
    bl      uart_puts
    ldr     x0, =slot_x
    add     x0, x0, x19, lsl #7
    mov     x1, x28
    bl      ld_msg
    add     x0, x19, #1             // give the granules back (writable already)
    bl      mem_free_owner
    mov     w0, #1
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret
// card_boot(): see the file header. Called by chat_main after model_scan.
card_boot:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    ldr     x0, =slot_n
    ldr     x19, [x0]               // initramfs models
    mov     x20, #0                 // card candidates
    ldr     x0, =ld_bootslot
    str     xzr, [x0]
    mov     x0, #-1
    ldr     x1, =ld_target
    str     x0, [x1]
#if !defined(SD_OFF) && !defined(SD_TEST) && !defined(FAT_TEST)   // (the driver test kernels check their own output)
    bl      sd_init
    cbz     w0, 1f
    cmp     w0, #1
    b.eq    5f                      // no controller (sd_init says so on the Pi 5, silent on virt)
    mov     w21, w0
    adr     x0, m_sdfail
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_dec
    adr     x0, m_nl
    bl      uart_puts
    b       5f
1:  bl      fat_mount
    cbnz    w0, 5f                  // fat_mount printed its reason
    bl      card_scan
    mov     x20, x0
#endif
5:  orr     x1, x19, x20
    cbz     x1, 9f                  // nothing at all
    bl      mem_init
    cbnz    x19, 6f
    ldr     x0, =MODEL_BASE         // no initramfs model: mmu.S left the whole model window read-only
    ldr     x1, =(MODEL_BASE + MODEL_MAX)
    ldr     x2, =RAM_END
    cmp     x1, x2
    csel    x1, x2, x1, hi
    bl      mmu_set_rw
6:  cbz     x20, 9f
    bl      card_place
9:  ldp     x19, x20, [sp, #16]
    ldr     x21, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
.section .rodata
m_card:     .asciz "card: "
m_noroom:   .asciz "no room for "
m_loading:  .asciz "card: loading "
m_mib:      .asciz " MiB"
m_ok:       .asciz " ok "
m_s:        .asciz " s\r\n"
m_nl:       .asciz "\r\n"
m_invalid:  .asciz " invalid\r\n"
m_incompl:  .asciz " incomplete\r\n"
m_badpiece: .asciz " bad piece size\r\n"
m_rderr:    .asciz " read error\r\n"
m_ignored:  .asciz " ignored (all model slots used)\r\n"
m_toomany:  .asciz "card: more than 16 files in /MODELS, the rest is ignored\r\n"
m_nodir:    .asciz "card: no MODELS directory\r\n"
m_noboot:   .asciz "card: boot= names no model: "
m_sdfail:   .asciz "SD: init failed rc "
n11_models:     .ascii "MODELS     "
n11_modelstxt:  .ascii "MODELS  TXT"
.section .bss
.balign 16
slot_x:         .skip (MODEL_SLOTS * SX_SIZE)
ld_cand:        .skip (CARD_MAXCAND * SX_SIZE)
ld_ds:          .skip 32
ld_ent:         .skip 32
ld_n11:         .skip 16
ld_tok:         .skip 16
ld_nm:          .skip 40
ld_bootname:    .skip 40
ld_order:       .skip CARD_MAXCAND
ld_buf:         .skip 512
ld_txt:         .skip 4112
.balign 8
ld_ncand:       .skip 8
ld_norder:      .skip 8
ld_models_cl:   .skip 8
ld_bootslot:    .skip 8
ld_tick:        .skip 8
ld_target:      .skip 8
ld_off:         .skip 8
ld_total:       .skip 8
ld_pct:         .skip 8
ld_tgt:         .skip 8
ld_t0:          .skip 8
