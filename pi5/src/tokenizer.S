// Tokenizer: encode text to token ids and decode ids to bytes. Driven by the tokenizer blob of
// the loaded model (model_state.S_TOK, layout in docs/model-format.md and tools/modelfile.py);
// the header field tokenizer kind selects the algorithm. No model data is a constant here.
//
//   kind 0, SentencePiece (Llama, bitnet_b1_58-large): text between added tokens is one
//     segment. Normalisation: prepend U+2581 and replace every ' ' by U+2581 (segments that
//     are empty emit nothing). The segment is split into UTF-8 characters. A character that
//     is not a vocabulary piece becomes one <0xNN> byte token per byte (never merged).
//     Then, repeatedly, the adjacent pair whose concatenation is a vocabulary piece with the
//     highest score is merged (leftmost wins ties). The concatenation is looked up by
//     binary search in the sorted index (no hash table).
//   kind 1, byte-level BPE (GPT-NeoX, TriLM): text between added tokens is split by the
//     GPT-2 pre-tokeniser regex
//       's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//     (hand-written scanner below). Each piece's bytes become the ids of their GPT-2 byte
//     characters (byte table), then the adjacent pair with the lowest merge rank is merged
//     until none is left (pair table, binary search on (left id, right id)).
//   kind 2, byte-level BPE with the Falcon pre-tokeniser (Falcon-E, same blob layout and merge
//     step as kind 1). tokenizer.json runs four stages, falcon_pretoken below does 1, 2 and 4:
//       1. Punctuation (Contiguous): a run of punctuation characters (ASCII punctuation or
//          Unicode category P) is a piece, and so is a run of everything else.
//       2. Split, behaviour Isolated, on every non-punctuation piece, first alternative that
//          matches at the position wins:
//            [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//            | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//            | \p{N} | ' ?[^\s\p{L}\p{N}]+[\r\n/]*' | \s*[\r\n]+ | \s+(?!\S) | \s+
//          Both letter alternatives together are: an optional lead character (not a letter,
//          digit, CR or LF), then ASCII capitals, then lower-case letters, at least one letter.
//       3. ByteLevel (no regex): bytes become GPT-2 characters, as in kind 1.
//       4. Split [0-9]: digits are already single pieces after stage 2.
//     Added-token literals are cut out first (as for kind 1), so <|im_start|> (227) and
//     <|im_end|> (228) are single ids. Deviations: see below; in addition non-ASCII letters all
//     count as lower case (no Lu/Lt/Lm/Lo/M split), U+0300-036F counts as a symbol, and
//     non-ASCII punctuation (stage 1) comes from the range table pun_tab for the blocks that
//     cls_tab marks as symbols (Latin-1, U+2000-2BFF, CJK, fullwidth forms).
//   kind 3, byte-level BPE with the Qwen2 pre-tokeniser (Qwen2.5, Qwen3; same blob layout and
//     merge step as kind 1): qwen_pretoken below, classes as for the other kinds.
//   Deviation (documented): \p{L}, \p{N} and \s are exact for ASCII; beyond ASCII they come
//     from the small range table cls_tab below (Latin-1 symbols, general punctuation and
//     symbols U+2000-2BFF, CJK punctuation, combining marks U+0300-036F, emoji U+1F000-1FAFF,
//     private use, a few digit and space ranges); every other code point counts as a letter.
//     NFC normalisation (TriLM's tokenizer.json) is not done: input must already be NFC.
//   Added tokens (tokenizer.json added_tokens: specials like <s>, and TriLM's runs of spaces)
//     are matched literally in the raw text first, leftmost, longest first, as HF does;
//     the text between them is tokenised separately.
//
// API (all use model_state; the work area is TOK_WORK bytes carved by engine_init, so a
// loaded model and a successful engine_init are required for encode)
//   tok_encode(x0 = text, x1 = length, x2 = out ids (u32), x3 = max ids, w4 = flags)
//       flags bit0: prepend BOS when the header has bos >= 0. -> x0 = id count, or
//       -1 output full, -2 text longer than TOK_MAXTEXT or no work area, -3 no tokenizer.
//   tok_decode(w0 = id, x1 = out, x2 = capacity) -> x0 = byte count (0 for control and
//       unknown tokens), or -1 (bad id, capacity < the token's string length, no tokenizer).
//       SentencePiece: U+2581 -> ' ', <0xNN> -> byte. BPE: GPT-2 characters -> bytes.
//   tok_decode_seq(x0 = ids, x1 = count, x2 = out, x3 = capacity) -> x0 = bytes, or -1.
//       SentencePiece: drops one leading space (the dummy prefix), as HF's decoder does.
#include "model.inc"
.equ TC_NTOK,   0
.equ TC_TOFF,   8
.equ TC_TSTR,   16
.equ TC_SCORE,  24
.equ TC_TYPE,   32
.equ TC_IDX,    40
.equ TC_NIDX,   48
.equ TC_MTAB,   56
.equ TC_NMTAB,  64
.equ TC_BYTE,   72
.equ TC_ADDED,  80
.equ TC_NADDED, 88
.equ TC_KIND,   96
.equ TC_BOS,    104
.equ TC_UNK,    112
.equ TC_WORK,   120
.equ TC_WORKSZ, 128
.equ TC_OUT,    136
.equ TC_OUTN,   144
.equ TC_OUTMAX, 152
.equ TC_ERR,    160
.equ TC_SYM,    168
.equ TC_NBUF,   176
.equ TC_NSYM,   184
.equ TC_SIZE,   192
.global tok_encode
.global tok_decode
.global tok_decode_seq
.section .text
// Offset k (u32 at blob+16+4k) -> ctx field, checked against the blob size (x3): the part
// [off, off + bytes) must lie inside the blob. \cnt is a register with the element count.
.macro SETOFF k, field, cnt, esz
    ldr     w9, [x2, #(16 + 4 * \k)]
    add     x10, x9, \cnt, lsl #\esz
    cmp     x10, x3
    b.hi    9f
    add     x9, x2, x9
    str     x9, [x28, #\field]
.endm
// tk_setup (x28 = ctx) -> w0 0 ok, 1 no tokenizer or unusable blob. Clobbers x1-x10.
tk_setup:
    ldr     x1, =model_state
    ldr     x2, [x1, #S_TOK]
    cbz     x2, 9f
    ldr     x3, [x1, #S_TOKSZ]
    cmp     x3, #56
    b.lo    9f
    ldr     w4, [x1, #S_TOKKIND]
    cmp     w4, #3
    b.hi    9f
    str     x4, [x28, #TC_KIND]
    ldrsw   x4, [x1, #S_BOS]
    str     x4, [x28, #TC_BOS]
    ldrsw   x4, [x1, #S_UNK]
    str     x4, [x28, #TC_UNK]
    ldr     x4, [x1, #S_TOKW]
    str     x4, [x28, #TC_WORK]
    ldr     x4, [x1, #S_TOKWSZ]
    str     x4, [x28, #TC_WORKSZ]
    ldp     w4, w5, [x2]                // n_tokens, n_merges
    ldp     w6, w7, [x2, #8]            // n_index, n_added
    ldr     w8, [x1, #S_VOCAB]
    cmp     w4, w8
    b.ne    9f
    str     x4, [x28, #TC_NTOK]
    str     x6, [x28, #TC_NIDX]
    str     x7, [x28, #TC_NADDED]
    add     x11, x4, #1
    SETOFF  0, TC_TOFF, x11, 2
    SETOFF  1, TC_TSTR, xzr, 0
    SETOFF  2, TC_SCORE, x4, 2
    SETOFF  3, TC_TYPE, x4, 0
    SETOFF  6, TC_IDX, x6, 2
    mov     x11, #256
    SETOFF  8, TC_BYTE, x11, 2
    SETOFF  9, TC_ADDED, x7, 2
    // Merge table: the entries lie between its offset and the byte table.
    ldr     w9, [x2, #(16 + 4 * 7)]
    ldr     w10, [x2, #(16 + 4 * 8)]
    cmp     w10, w9
    b.lo    9f
    sub     w10, w10, w9
    lsr     w10, w10, #4
    str     x10, [x28, #TC_NMTAB]
    add     x9, x2, x9
    str     x9, [x28, #TC_MTAB]
    mov     w0, #0
    ret
9:  mov     w0, #1
    ret
// tk_find(x0 = key bytes, x1 = key length) -> x0 = lowest id of the vocabulary piece equal to
// the key, or -1. Binary search over the sorted index. Clobbers x0-x16.
tk_find:
    ldr     x2, [x28, #TC_IDX]
    ldr     x3, [x28, #TC_NIDX]         // hi
    mov     x4, #0                      // lo
    mov     x5, #-1                     // result
    ldr     x6, [x28, #TC_TOFF]
    ldr     x7, [x28, #TC_TSTR]
1:  cmp     x4, x3
    b.hs    9f
    add     x8, x4, x3
    lsr     x8, x8, #1                  // mid
    ldr     w9, [x2, x8, lsl #2]        // id
    add     x10, x6, x9, lsl #2
    ldp     w11, w12, [x10]
    sub     w12, w12, w11               // token length
    add     x11, x7, x11                // token bytes
    cmp     x1, x12
    csel    x13, x1, x12, lo            // common length
    mov     x14, #0
2:  cmp     x14, x13
    b.hs    4f
    ldrb    w15, [x0, x14]
    ldrb    w16, [x11, x14]
    add     x14, x14, #1
    cmp     w15, w16
    b.eq    2b
    b.lo    5f                          // key < token
    b       6f                          // key > token
4:  cmp     x1, x12
    b.lo    5f
    b.hi    6f
    mov     x5, x9                      // equal: remember, keep looking left (lowest id)
5:  mov     x3, x8
    b       1b
6:  add     x4, x8, #1
    b       1b
9:  mov     x0, x5
    ret
// tk_emit(w0 = id): append to the output, or set the error flag when it is full.
tk_emit:
    ldr     x1, [x28, #TC_OUTN]
    ldr     x2, [x28, #TC_OUTMAX]
    cmp     x1, x2
    b.hs    1f
    ldr     x3, [x28, #TC_OUT]
    str     w0, [x3, x1, lsl #2]
    add     x1, x1, #1
    str     x1, [x28, #TC_OUTN]
    ret
1:  mov     x1, #-1
    str     x1, [x28, #TC_ERR]
    ret
// Symbols (32 bytes): +0 id, +4 start, +8 length, +12 prev, +16 next (-1 = none), +20 f32
// priority of merging with the next symbol (-inf = none), +24 id of the merge result,
// +28 flags (1 = byte fallback, never merged).
// tk_addsym(w0 = id, w1 = start, w2 = length, w3 = flags): append, linked to the previous.
tk_addsym:
    ldr     x4, [x28, #TC_SYM]
    ldr     x5, [x28, #TC_NSYM]
    add     x6, x4, x5, lsl #5
    str     w0, [x6]
    str     w1, [x6, #4]
    str     w2, [x6, #8]
    mov     w7, #-1
    str     w7, [x6, #16]
    sub     w8, w5, #1                  // prev (-1 for the first symbol)
    str     w8, [x6, #12]
    str     w3, [x6, #28]
    cbz     x5, 1f
    sub     x9, x5, #1
    add     x9, x4, x9, lsl #5
    str     w5, [x9, #16]
1:  add     x5, x5, #1
    str     x5, [x28, #TC_NSYM]
    ret
// tk_prio(x0 = symbol): priority and result of merging it with its next symbol.
tk_prio:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    movz    w1, #0xFF80, lsl #16        // -inf
    str     w1, [x19, #20]
    mov     w1, #-1
    str     w1, [x19, #24]
    ldr     w1, [x19, #16]
    cmn     w1, #1
    b.eq    9f
    ldr     x2, [x28, #TC_SYM]
    add     x20, x2, x1, lsl #5         // next symbol
    ldr     x3, [x28, #TC_KIND]
    cbnz    x3, 5f
    // SentencePiece: look the concatenated bytes up; the score is the priority.
    ldr     w4, [x19, #28]
    ldr     w5, [x20, #28]
    orr     w4, w4, w5
    cbnz    w4, 9f
    ldr     x6, [x28, #TC_NBUF]
    ldr     w7, [x19, #4]
    ldr     w8, [x19, #8]
    ldr     w9, [x20, #8]
    add     x1, x8, x9
    add     x0, x6, x7
    bl      tk_find
    cmn     x0, #1
    b.eq    9f
    str     w0, [x19, #24]
    ldr     x2, [x28, #TC_SCORE]
    ldr     s0, [x2, x0, lsl #2]
#ifdef TOK_MUTATE
    fneg    s0, s0                      // test mutation: reversed score comparison
#endif
    str     s0, [x19, #20]
    b       9f
    // BPE: binary search the pair table; priority = -rank.
5:  ldr     w4, [x19]
    ldr     w5, [x20]
    ldr     x6, [x28, #TC_MTAB]
    ldr     x7, [x28, #TC_NMTAB]
    mov     x8, #0
1:  cmp     x8, x7
    b.hs    9f
    add     x9, x8, x7
    lsr     x9, x9, #1
    add     x10, x6, x9, lsl #4
    ldp     w11, w12, [x10]
    cmp     w4, w11
    b.lo    2f
    b.hi    3f
    cmp     w5, w12
    b.lo    2f
    b.hi    3f
    ldp     w13, w14, [x10, #8]
    str     w14, [x19, #24]
    scvtf   s0, w13
#ifndef TOK_MUTATE
    fneg    s0, s0                      // lowest rank first (the mutation keeps +rank)
#endif
    str     s0, [x19, #20]
    b       9f
2:  mov     x7, x9
    b       1b
3:  add     x8, x9, #1
    b       1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// tk_run: merge the symbols added since TC_NSYM was cleared, then emit their ids.
tk_run:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    ldr     x19, [x28, #TC_NSYM]
    ldr     x20, [x28, #TC_SYM]
    mov     x21, #0
1:  cmp     x21, x19
    b.hs    2f
    add     x0, x20, x21, lsl #5
    bl      tk_prio
    add     x21, x21, #1
    b       1b
2:  movz    w23, #0xFF80, lsl #16
    fmov    s1, w23                     // best priority so far: -inf
    mov     x22, #-1
    mov     x21, #0
3:  add     x0, x20, x21, lsl #5
    ldr     s0, [x0, #20]
    fcmp    s0, s1
    b.le    4f
    fmov    s1, s0
    mov     x22, x21
4:  ldr     w21, [x0, #16]
    cmn     w21, #1
    b.ne    3b
    cmn     x22, #1
    b.eq    9f
    // merge symbol x22 with its next
    add     x0, x20, x22, lsl #5        // a
    ldr     w1, [x0, #16]
    add     x1, x20, x1, lsl #5         // b
    ldr     w2, [x0, #24]
    str     w2, [x0]                    // id = result
    ldr     w2, [x0, #8]
    ldr     w3, [x1, #8]
    add     w2, w2, w3
    str     w2, [x0, #8]                // length (SentencePiece ranges)
    ldr     w2, [x1, #16]
    str     w2, [x0, #16]               // a.next = b.next
    cmn     w2, #1
    b.eq    6f
    add     x3, x20, x2, lsl #5
    str     w22, [x3, #12]              // that.prev = a
6:  bl      tk_prio                     // x0 = a
    add     x0, x20, x22, lsl #5
    ldr     w1, [x0, #12]
    cmn     w1, #1
    b.eq    2b
    add     x0, x20, x1, lsl #5
    bl      tk_prio
    b       2b
9:  cbz     x19, 8f
    mov     x21, #0
7:  add     x0, x20, x21, lsl #5
    ldr     w21, [x0, #16]
    ldr     w0, [x0]
    bl      tk_emit
    cmn     w21, #1
    b.ne    7b
8:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
// Id for byte w0 from the byte table; unknown bytes give the unk id (or 0).
tk_byteid:
    ldr     x1, [x28, #TC_BYTE]
    ldr     w0, [x1, x0, lsl #2]
    cmn     w0, #1
    b.ne    1f
    ldr     x0, [x28, #TC_UNK]
    cmp     x0, #0
    csel    x0, xzr, x0, lt
1:  ret
// UTF-8 decode at x2 (end x3) -> w4 code point, x5 length. Invalid sequences give U+FFFD for
// one byte. Clobbers x6-x10.
tk_cp:
    ldrb    w4, [x2]
    mov     x5, #1
    cmp     w4, #0x80
    b.lo    9f
    sub     x6, x3, x2
    cmp     w4, #0xC2
    b.lo    8f
    cmp     w4, #0xE0
    b.hs    1f
    cmp     x6, #2
    b.lo    8f
    ldrb    w7, [x2, #1]
    and     w8, w7, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w4, w4, #0x1F
    and     w7, w7, #0x3F
    orr     w4, w7, w4, lsl #6
    mov     x5, #2
    ret
1:  cmp     w4, #0xF0
    b.hs    2f
    cmp     x6, #3
    b.lo    8f
    ldrb    w7, [x2, #1]
    ldrb    w9, [x2, #2]
    and     w8, w7, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w8, w9, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w4, w4, #0x0F
    and     w7, w7, #0x3F
    and     w9, w9, #0x3F
    orr     w4, w7, w4, lsl #6
    orr     w4, w9, w4, lsl #6
    mov     x5, #3
    ret
2:  cmp     w4, #0xF5
    b.hs    8f
    cmp     x6, #4
    b.lo    8f
    ldrb    w7, [x2, #1]
    ldrb    w9, [x2, #2]
    ldrb    w10, [x2, #3]
    and     w8, w7, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w8, w9, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w8, w10, #0xC0
    cmp     w8, #0x80
    b.ne    8f
    and     w4, w4, #0x07
    and     w7, w7, #0x3F
    and     w9, w9, #0x3F
    and     w10, w10, #0x3F
    orr     w4, w7, w4, lsl #6
    orr     w4, w9, w4, lsl #6
    orr     w4, w10, w4, lsl #6
    mov     x5, #4
    ret
8:  mov     w4, #0xFFFD
    mov     x5, #1
9:  ret
// tk_cls(w4 = code point) -> w4 class: 0 letter, 1 number, 2 other, 3 whitespace.
// Clobbers x6-x9 (not x5).
tk_cls:
    cmp     w4, #0x80
    b.hs    5f
    cmp     w4, #0x20
    b.eq    3f
    sub     w6, w4, #9
    cmp     w6, #4
    b.ls    3f
    sub     w6, w4, #'0'
    cmp     w6, #9
    b.ls    1f
    orr     w6, w4, #0x20
    sub     w6, w6, #'a'
    cmp     w6, #25
    b.ls    0f
    b       2f
5:  adr     x7, cls_tab
    adr     x8, cls_end
6:  cmp     x7, x8
    b.hs    0f
    ldp     w6, w9, [x7]
    cmp     w4, w6
    b.lo    7f
    cmp     w4, w9
    b.hi    7f
    ldr     w4, [x7, #8]
    ret
7:  add     x7, x7, #12
    b       6b
0:  mov     w4, #0
    ret
1:  mov     w4, #1
    ret
2:  mov     w4, #2
    ret
3:  mov     w4, #3
    ret
// bpe_pretoken(x0 = start, x1 = end) -> x0 = length (>= 1) of the next GPT-2 regex match.
bpe_pretoken:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldrb    w11, [x19]
    cmp     w11, #'\''
    b.ne    10f
    add     x2, x19, #1
    cmp     x2, x20
    b.hs    10f
    ldrb    w3, [x2]
    cmp     w3, #'s'
    b.eq    81f
    cmp     w3, #'t'
    b.eq    81f
    cmp     w3, #'m'
    b.eq    81f
    cmp     w3, #'d'
    b.eq    81f
    add     x4, x19, #2
    cmp     x4, x20
    b.hs    10f
    ldrb    w5, [x4]
    cmp     w3, #'r'
    b.ne    11f
    cmp     w5, #'e'
    b.eq    82f
11: cmp     w3, #'v'
    b.ne    12f
    cmp     w5, #'e'
    b.eq    82f
12: cmp     w3, #'l'
    b.ne    10f
    cmp     w5, #'l'
    b.eq    82f
10: mov     x21, x19                    // optional ' ' then a run of one class
    cmp     w11, #0x20
    b.ne    13f
    add     x21, x19, #1
13: cmp     x21, x20
    b.hs    30f
    mov     x2, x21
    mov     x3, x20
    bl      tk_cp
    bl      tk_cls
    cmp     w4, #3
    b.eq    30f
    mov     w22, w4                     // class of the run
    add     x21, x21, x5
14: cmp     x21, x20
    b.hs    20f
    mov     x2, x21
    mov     x3, x20
    bl      tk_cp
    bl      tk_cls
    cmp     w4, w22
    b.ne    20f
    add     x21, x21, x5
    b       14b
20: sub     x0, x21, x19
    b       99f
30: mov     x21, x19                    // whitespace: \s+(?!\S) then \s+
    mov     x22, #0                     // characters in the run
    mov     x13, #0                     // length of the last one
31: cmp     x21, x20
    b.hs    33f
    mov     x2, x21
    mov     x3, x20
    bl      tk_cp
    mov     x12, x5
    bl      tk_cls
    cmp     w4, #3
    b.ne    33f
    add     x21, x21, x12
    add     x22, x22, #1
    mov     x13, x12
    b       31b
33: sub     x0, x21, x19
    cbz     x22, 83f
    cmp     x21, x20
    b.hs    99f                         // the run reaches the end: all of it
    cmp     x22, #1
    b.ls    99f                         // one character followed by non-space
    sub     x0, x0, x13                 // leave the last one for the next ' ?...' match
    b       99f
81: mov     x0, #2
    b       99f
82: mov     x0, #3
    b       99f
83: mov     x0, #1
99: ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// tk_pun(w24 = code point) -> w0 1 if it is punctuation (ASCII punctuation or category P,
// the HF Punctuation pre-tokeniser), else 0. Clobbers x6-x9.
tk_pun:
    cmp     w24, #0x80
    b.hs    5f
    sub     w6, w24, #33
    cmp     w6, #14
    b.ls    1f
    sub     w6, w24, #58
    cmp     w6, #6
    b.ls    1f
    sub     w6, w24, #91
    cmp     w6, #5
    b.ls    1f
    sub     w6, w24, #123
    cmp     w6, #3
    b.ls    1f
0:  mov     w0, #0
    ret
1:  mov     w0, #1
    ret
5:  adr     x7, pun_tab
    adr     x8, pun_end
6:  cmp     x7, x8
    b.hs    0b
    ldp     w6, w9, [x7]
    cmp     w24, w6
    b.lo    7f
    cmp     w24, w9
    b.ls    1b
7:  add     x7, x7, #8
    b       6b
// FCH ptr, end: decode the character at ptr (end = text end) -> w24 code point, x5 length,
// w23 class (tk_cls). Clobbers x2-x10.
.macro FCH ptr, end
    mov     x2, \ptr
    mov     x3, \end
    bl      tk_cp
    mov     w24, w4
    bl      tk_cls
    mov     w23, w4
.endm
// falcon_pretoken(x0 = start, x1 = end) -> x0 = length (>= 1) of the next piece of the Falcon
// pre-tokeniser (stages 1, 2 and 4, see the header). x22 is the end of the stage-1 piece.
falcon_pretoken:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    FCH     x19, x20                    // stage 1: extent of the run of equal punctuation-ness
    add     x21, x19, x5
    bl      tk_pun
    mov     w25, w0
1:  cmp     x21, x20
    b.hs    2f
    FCH     x21, x20
    bl      tk_pun
    cmp     w0, w25
    b.ne    2f
    add     x21, x21, x5
    b       1b
2:  mov     x22, x21
    cbz     w25, 3f
    sub     x0, x22, x19                // punctuation run: one piece
    b       99f
3:  FCH     x19, x22                    // stage 2
    mov     x26, x5                     // length of the first character
    cmp     w23, #1
    b.ne    4f
    mov     x0, x26                     // \p{N}: one digit
    b       99f
4:  mov     x25, x19                    // letter alternatives: optional lead, capitals, lower case
    cbz     w23, 5f
    cmp     w24, #10
    b.eq    8f
    cmp     w24, #13
    b.eq    8f
    add     x25, x19, x26               // the first character is the lead
5:  mov     x21, x25
6:  cmp     x21, x22
    b.hs    71f
    FCH     x21, x22
    cbnz    w23, 71f
    sub     w6, w24, #'A'
    cmp     w6, #25
    b.hi    71f
    add     x21, x21, x5
    b       6b
71: cmp     x21, x22
    b.hs    72f
    FCH     x21, x22
    cbnz    w23, 72f
    sub     w6, w24, #'A'
    cmp     w6, #25
    b.ls    72f
    add     x21, x21, x5
    b       71b
72: cmp     x21, x25
    b.ls    8f                          // no letter after the lead
    sub     x0, x21, x19
    b       99f
8:  FCH     x19, x22                    // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    mov     x25, x19
    ldrb    w6, [x19]
    cmp     w6, #0x20
    b.ne    81f
    add     x21, x19, #1
    cmp     x21, x22
    b.hs    9f
    FCH     x21, x22
    cmp     w23, #2
    b.ne    9f
    mov     x25, x21
    b       82f
81: cmp     w23, #2
    b.ne    9f
82: mov     x21, x25
83: cmp     x21, x22
    b.hs    84f
    FCH     x21, x22
    cmp     w23, #2
    b.ne    84f
    add     x21, x21, x5
    b       83b
84: cmp     x21, x22
    b.hs    86f
    ldrb    w6, [x21]
    cmp     w6, #10
    b.eq    85f
    cmp     w6, #13
    b.eq    85f
    cmp     w6, #'/'
    b.ne    86f
85: add     x21, x21, #1
    b       84b
86: sub     x0, x21, x19
    b       99f
9:  mov     x21, x19                    // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    mov     x25, #0                     // end of the last CR/LF in the run (0: none)
    mov     x26, #0                     // characters in the run
    mov     x13, #0                     // length of the last one
91: cmp     x21, x22
    b.hs    94f
    FCH     x21, x22
    cmp     w23, #3
    b.ne    94f
    mov     x13, x5
    add     x21, x21, x5
    add     x26, x26, #1
    cmp     w24, #10
    b.eq    92f
    cmp     w24, #13
    b.ne    91b
92: mov     x25, x21
    b       91b
94: cbz     x25, 95f
    sub     x0, x25, x19
    b       99f
95: sub     x0, x21, x19
    cmp     x21, x22
    b.hs    99f                         // the run reaches the end of the piece: all of it
    cmp     x26, #1
    b.ls    99f
    sub     x0, x0, x13                 // leave the last one for the next match
99: ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
// qwen_pretoken(x0 = start, x1 = end) -> x0 = length (>= 1) of the next piece of the Qwen2
// pre-tokeniser (kind 3), first alternative that matches wins:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ' ?[^\s\p{L}\p{N}]+[\r\n]*'
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
// Classes from tk_cls (0 letter, 1 number, 2 other, 3 whitespace).
qwen_pretoken:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    ldrb    w6, [x19]
    cmp     w6, #'\''
    b.ne    10f
    add     x2, x19, #1
    cmp     x2, x20
    b.hs    10f
    ldrb    w3, [x2]
    orr     w3, w3, #0x20
    cmp     w3, #'s'
    b.eq    71f
    cmp     w3, #'t'
    b.eq    71f
    cmp     w3, #'m'
    b.eq    71f
    cmp     w3, #'d'
    b.eq    71f
    add     x4, x19, #2
    cmp     x4, x20
    b.hs    10f
    ldrb    w5, [x4]
    orr     w5, w5, #0x20
    cmp     w3, #'r'
    b.ne    11f
    cmp     w5, #'e'
    b.eq    72f
11: cmp     w3, #'v'
    b.ne    12f
    cmp     w5, #'e'
    b.eq    72f
12: cmp     w3, #'l'
    b.ne    10f
    cmp     w5, #'l'
    b.eq    72f
10: FCH     x19, x20                    // [^\r\n\p{L}\p{N}]?\p{L}+
    mov     x26, x5
    cbnz    w23, 13f
    mov     x21, x19
    b       16f
13: cmp     w23, #1
    b.eq    7f
    cmp     w24, #10
    b.eq    8f
    cmp     w24, #13
    b.eq    8f
    add     x21, x19, x26               // the first character is the lead
    cmp     x21, x20
    b.hs    8f
    FCH     x21, x20
    cbnz    w23, 8f                     // no letter after the lead
16: cmp     x21, x20
    b.hs    17f
    FCH     x21, x20
    cbnz    w23, 17f
    add     x21, x21, x5
    b       16b
17: sub     x0, x21, x19
    b       99f
7:  mov     x0, x26                     // \p{N}: one number character
    b       99f
8:  FCH     x19, x20                    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    mov     x25, x19
    ldrb    w6, [x19]
    cmp     w6, #0x20
    b.ne    81f
    add     x21, x19, #1
    cmp     x21, x20
    b.hs    9f
    FCH     x21, x20
    cmp     w23, #2
    b.ne    9f
    mov     x25, x21
    b       82f
81: cmp     w23, #2
    b.ne    9f
82: mov     x21, x25
83: cmp     x21, x20
    b.hs    84f
    FCH     x21, x20
    cmp     w23, #2
    b.ne    84f
    add     x21, x21, x5
    b       83b
84: cmp     x21, x20
    b.hs    86f
    ldrb    w6, [x21]
    cmp     w6, #10
    b.eq    85f
    cmp     w6, #13
    b.ne    86f
85: add     x21, x21, #1
    b       84b
86: sub     x0, x21, x19
    b       99f
9:  mov     x21, x19                    // whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    mov     x25, #0                     // end of the last CR/LF in the run (0: none)
    mov     x26, #0                     // characters in the run
    mov     x13, #0                     // length of the last one
91: cmp     x21, x20
    b.hs    94f
    FCH     x21, x20
    cmp     w23, #3
    b.ne    94f
    mov     x13, x5
    add     x21, x21, x5
    add     x26, x26, #1
    cmp     w24, #10
    b.eq    92f
    cmp     w24, #13
    b.ne    91b
92: mov     x25, x21
    b       91b
94: cbz     x25, 95f
    sub     x0, x25, x19
    b       99f
95: sub     x0, x21, x19
    cmp     x21, x20
    b.hs    99f                         // the run reaches the end: all of it
    cmp     x26, #1
    b.ls    99f
    sub     x0, x0, x13                 // leave the last one for the next match
    b       99f
71: mov     x0, #2
    b       99f
72: mov     x0, #3
99: ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
// tk_segment(x0 = bytes, x1 = length): tokenise a stretch of raw text (no added tokens in it).
tk_segment:
    cbz     x1, 9f
    ldr     x2, [x28, #TC_KIND]
    cbz     x2, sp_segment
    b       bpe_segment
9:  ret
// SentencePiece segment.
sp_segment:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    ldr     x21, [x28, #TC_WORK]
    str     x21, [x28, #TC_NBUF]
    add     x2, x20, x20, lsl #1
    add     x2, x2, #18
    and     x2, x2, #-16
    add     x3, x21, x2
    str     x3, [x28, #TC_SYM]
    str     xzr, [x28, #TC_NSYM]
    // normalised copy: U+2581 first, then the text with ' ' replaced by U+2581
    mov     w5, #0xE2
    strb    w5, [x21]
    mov     w5, #0x96
    strb    w5, [x21, #1]
    mov     w5, #0x81
    strb    w5, [x21, #2]
    add     x6, x21, #3
    mov     x7, #0
1:  cmp     x7, x20
    b.hs    4f
    ldrb    w8, [x19, x7]
    cmp     w8, #0x20
    b.ne    2f
    mov     w8, #0xE2
    strb    w8, [x6]
    mov     w8, #0x96
    strb    w8, [x6, #1]
    mov     w8, #0x81
    strb    w8, [x6, #2]
    add     x6, x6, #3
    b       3f
2:  strb    w8, [x6], #1
3:  add     x7, x7, #1
    b       1b
4:  sub     x22, x6, x21                // normalised length
    mov     x23, #0                     // position
5:  cmp     x23, x22
    b.hs    9f
    ldrb    w0, [x21, x23]
    mov     x1, #1
    cmp     w0, #0xC0
    b.lo    6f
    mov     x1, #2
    cmp     w0, #0xE0
    b.lo    6f
    mov     x1, #3
    cmp     w0, #0xF0
    b.lo    6f
    mov     x1, #4
    cmp     w0, #0xF8
    b.lo    6f
    mov     x1, #1
6:  sub     x2, x22, x23
    cmp     x1, x2
    csel    x24, x1, x2, ls             // character length, clipped to the end
    add     x0, x21, x23
    mov     x1, x24
    bl      tk_find
    cmn     x0, #1
    b.eq    7f
    mov     w1, w23                     // a vocabulary piece
    mov     w2, w24
    mov     w3, #0
    bl      tk_addsym
    b       8f
7:  mov     x25, #0                     // byte fallback: one token per byte
71: cmp     x25, x24
    b.hs    8f
    add     x0, x21, x23
    ldrb    w0, [x0, x25]
    bl      tk_byteid
    add     x1, x23, x25
    mov     w2, #1
    mov     w3, #1
    bl      tk_addsym
    add     x25, x25, #1
    b       71b
8:  add     x23, x23, x24
    b       5b
9:  bl      tk_run
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
// Byte-level BPE segment: pre-tokenise, then merge each piece.
bpe_segment:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    add     x20, x0, x1                 // end
    ldr     x21, [x28, #TC_WORK]
    str     x21, [x28, #TC_SYM]
1:  cmp     x19, x20
    b.hs    9f
    mov     x0, x19
    mov     x1, x20
    ldr     x2, [x28, #TC_KIND]
    cmp     x2, #2
    b.ne    4f
    bl      falcon_pretoken
    b       5f
4:  cmp     x2, #3
    b.ne    6f
    bl      qwen_pretoken
    b       5f
6:  bl      bpe_pretoken
5:  mov     x22, x0                     // piece length
    mov     x23, #0
    str     xzr, [x28, #TC_NSYM]
2:  cmp     x23, x22
    b.hs    3f
    ldrb    w0, [x19, x23]
    bl      tk_byteid
    mov     w1, #0
    mov     w2, #1
    mov     w3, #0
    bl      tk_addsym
    add     x23, x23, #1
    b       2b
3:  bl      tk_run
    add     x19, x19, x22
    b       1b
9:  ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
// tok_encode(x0 = text, x1 = length, x2 = out, x3 = max ids, w4 = flags) -> x0 count or < 0
tok_encode:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x28, =tkc
    mov     x19, x0
    mov     x20, x1
    mov     w21, w4
    str     x2, [x28, #TC_OUT]
    str     x3, [x28, #TC_OUTMAX]
    str     xzr, [x28, #TC_OUTN]
    str     xzr, [x28, #TC_ERR]
    bl      tk_setup
    cbnz    w0, 91f
    ldr     x0, =TOK_MAXTEXT
    cmp     x20, x0
    b.hi    92f
    mov     x0, #36
    mul     x0, x0, x20
    add     x0, x0, #256
    ldr     x1, [x28, #TC_WORKSZ]
    cmp     x0, x1
    b.hi    92f
    tst     w21, #1
    b.eq    1f
    ldr     x0, [x28, #TC_BOS]
    cmp     x0, #0
    b.lt    1f
    bl      tk_emit
1:  mov     x21, #0                     // start of the pending text
    mov     x22, #0                     // scan position
10: cmp     x22, x20
    b.hs    40f
    ldr     x23, [x28, #TC_NADDED]
    ldr     x24, [x28, #TC_ADDED]
    mov     x25, #0
11: cmp     x25, x23
    b.hs    30f
    ldr     w0, [x24, x25, lsl #2]      // added token id
    ldr     x1, [x28, #TC_TOFF]
    add     x1, x1, x0, lsl #2
    ldp     w2, w3, [x1]
    sub     w3, w3, w2
    ldr     x4, [x28, #TC_TSTR]
    add     x4, x4, x2
    cbz     w3, 15f
    sub     x5, x20, x22
    cmp     x3, x5
    b.hi    15f
    mov     x6, #0
12: cmp     x6, x3
    b.hs    20f
    add     x7, x19, x22
    ldrb    w7, [x7, x6]
    ldrb    w8, [x4, x6]
    cmp     w7, w8
    b.ne    15f
    add     x6, x6, #1
    b       12b
15: add     x25, x25, #1
    b       11b
20: mov     x26, x0                     // matched: flush the text before it, emit the id
    mov     x27, x3
    add     x0, x19, x21
    sub     x1, x22, x21
    bl      tk_segment
    mov     w0, w26
    bl      tk_emit
    add     x22, x22, x27
    mov     x21, x22
    b       10b
30: add     x22, x22, #1
    b       10b
40: add     x0, x19, x21
    sub     x1, x20, x21
    bl      tk_segment
    ldr     x1, [x28, #TC_ERR]
    ldr     x0, [x28, #TC_OUTN]
    cbz     x1, 99f
    mov     x0, #-1
    b       99f
91: mov     x0, #-3
    b       99f
92: mov     x0, #-2
99: ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret
// tok_decode(w0 = id, x1 = out, x2 = capacity) -> x0 = bytes or -1
tok_decode:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ldr     x28, =tkc
    mov     w19, w0
    mov     x20, x1
    mov     x21, x2
    bl      tk_setup
    cbnz    w0, 91f
    ldr     x1, [x28, #TC_NTOK]
    cmp     x19, x1
    b.hs    91f
    ldr     x2, [x28, #TC_TYPE]
    ldrb    w22, [x2, x19]
    cmp     w22, #2
    b.eq    90f
    cmp     w22, #3
    b.eq    90f
    ldr     x3, [x28, #TC_TOFF]
    add     x3, x3, x19, lsl #2
    ldp     w4, w5, [x3]
    sub     w5, w5, w4
    ldr     x23, [x28, #TC_TSTR]
    add     x23, x23, x4                // token string
    mov     x24, x5                     // its length
    cmp     x24, x21
    b.hi    91f
    mov     x25, #0                     // bytes written
    ldr     x0, [x28, #TC_KIND]
    cbnz    x0, 50f
    // SentencePiece
    cmp     w22, #6
    b.ne    20f
    cmp     x24, #6
    b.ne    20f
    ldrb    w0, [x23, #3]
    bl      hexval
    mov     w26, w0
    ldrb    w0, [x23, #4]
    bl      hexval
    orr     w0, w0, w26, lsl #4
    strb    w0, [x20]
    mov     x0, #1
    b       99f
20: mov     x26, #0
21: cmp     x26, x24
    b.hs    89f
    ldrb    w0, [x23, x26]
    add     x1, x26, #2
    cmp     x1, x24
    b.hs    22f
    cmp     w0, #0xE2
    b.ne    22f
    add     x2, x23, x26
    ldrb    w3, [x2, #1]
    ldrb    w4, [x2, #2]
    cmp     w3, #0x96
    b.ne    22f
    cmp     w4, #0x81
    b.ne    22f
    mov     w0, #0x20
    strb    w0, [x20, x25]
    add     x25, x25, #1
    add     x26, x26, #3
    b       21b
22: strb    w0, [x20, x25]
    add     x25, x25, #1
    add     x26, x26, #1
    b       21b
    // byte-level BPE
50: cmp     w22, #1
    b.eq    52f
    mov     x26, #0                     // other tokens: raw bytes
51: cmp     x26, x24
    b.hs    89f
    ldrb    w0, [x23, x26]
    strb    w0, [x20, x25]
    add     x25, x25, #1
    add     x26, x26, #1
    b       51b
52: mov     x26, #0                     // GPT-2 characters -> bytes
53: cmp     x26, x24
    b.hs    89f
    add     x2, x23, x26
    add     x3, x23, x24
    bl      tk_cp
    add     x26, x26, x5
    sub     w6, w4, #33
    cmp     w6, #93
    b.ls    55f                         // 33..126
    sub     w6, w4, #161
    cmp     w6, #11
    b.ls    55f                         // 161..172
    sub     w6, w4, #174
    cmp     w6, #81
    b.ls    55f                         // 174..255
    sub     w6, w4, #256
    cmp     w6, #67
    b.hi    53b                         // not a GPT-2 character: skip
    mov     w0, w6
    cmp     w6, #32
    b.ls    56f
    add     w0, w6, #94                 // 33..66 -> 127..160
    cmp     w6, #66
    b.ls    56f
    mov     w0, #173
    b       56f
55: mov     w0, w4
56: strb    w0, [x20, x25]
    add     x25, x25, #1
    b       53b
89: mov     x0, x25
    b       99f
90: mov     x0, #0
    b       99f
91: mov     x0, #-1
99: ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
// hexval(w0 = hex digit character) -> w0 0..15 (0 for anything else)
hexval:
    sub     w1, w0, #'0'
    cmp     w1, #9
    b.ls    1f
    orr     w1, w0, #0x20
    sub     w1, w1, #'a'
    cmp     w1, #5
    b.hi    2f
    add     w1, w1, #10
1:  mov     w0, w1
    ret
2:  mov     w0, #0
    ret
// tok_decode_seq(x0 = ids, x1 = count, x2 = out, x3 = capacity) -> x0 bytes or -1
tok_decode_seq:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, #0                     // bytes so far
    mov     x24, #0                     // index
1:  cmp     x24, x20
    b.hs    5f
    ldr     w0, [x19, x24, lsl #2]
    add     x1, x21, x23
    sub     x2, x22, x23
    bl      tok_decode
    cmp     x0, #0
    b.lt    9f
    add     x23, x23, x0
    add     x24, x24, #1
    b       1b
5:  ldr     x1, =model_state
    ldr     w2, [x1, #S_TOKKIND]
    cbnz    w2, 8f
    cbz     x23, 8f
    ldrb    w3, [x21]
    cmp     w3, #0x20
    b.ne    8f
    mov     x4, #1                      // drop the dummy-prefix space
6:  cmp     x4, x23
    b.hs    7f
    ldrb    w5, [x21, x4]
    sub     x6, x4, #1
    strb    w5, [x21, x6]
    add     x4, x4, #1
    b       6b
7:  sub     x23, x23, #1
8:  mov     x0, x23
9:  ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
.section .rodata
.balign 4
// Code point ranges beyond ASCII (first match wins): lo, hi, class (0 letter, 1 number,
// 2 other, 3 whitespace). Anything not listed is a letter.
cls_tab:
    .word 0x85, 0x85, 3
    .word 0xA0, 0xA0, 3
    .word 0x1680, 0x1680, 3
    .word 0x2000, 0x200A, 3
    .word 0x2028, 0x2029, 3
    .word 0x202F, 0x202F, 3
    .word 0x205F, 0x205F, 3
    .word 0x3000, 0x3000, 3
    .word 0xB2, 0xB3, 1
    .word 0xB9, 0xB9, 1
    .word 0xBC, 0xBE, 1
    .word 0x660, 0x669, 1
    .word 0x6F0, 0x6F9, 1
    .word 0x966, 0x96F, 1
    .word 0xFF10, 0xFF19, 1
    .word 0x80, 0xA9, 2
    .word 0xAB, 0xB4, 2
    .word 0xB6, 0xB8, 2
    .word 0xBB, 0xBB, 2
    .word 0xBF, 0xBF, 2
    .word 0xD7, 0xD7, 2
    .word 0xF7, 0xF7, 2
    .word 0x300, 0x36F, 2
    .word 0x2000, 0x2BFF, 2
    .word 0x3001, 0x303F, 2
    .word 0xE000, 0xF8FF, 2
    .word 0xFE00, 0xFE0F, 2
    .word 0xFE30, 0xFE6F, 2
    .word 0xFF00, 0xFF0F, 2
    .word 0xFF1A, 0xFF20, 2
    .word 0xFFFD, 0xFFFD, 2
    .word 0x1F000, 0x1FAFF, 2
cls_end:
// Non-ASCII punctuation (Unicode category P) inside the blocks cls_tab marks as symbols: lo, hi.
pun_tab:
    .word 0xA1, 0xA1
    .word 0xA7, 0xA7
    .word 0xAB, 0xAB
    .word 0xB6, 0xB7
    .word 0xBB, 0xBB
    .word 0xBF, 0xBF
    .word 0x2010, 0x2027
    .word 0x2030, 0x2043
    .word 0x2045, 0x2051
    .word 0x2053, 0x205E
    .word 0x207D, 0x207E
    .word 0x208D, 0x208E
    .word 0x2308, 0x230B
    .word 0x2329, 0x232A
    .word 0x2768, 0x2775
    .word 0x27C5, 0x27C6
    .word 0x27E6, 0x27EF
    .word 0x2983, 0x2998
    .word 0x29D8, 0x29DB
    .word 0x29FC, 0x29FD
    .word 0x3001, 0x3003
    .word 0x3008, 0x3011
    .word 0x3014, 0x301F
    .word 0x3030, 0x3030
    .word 0x303D, 0x303D
    .word 0xFE30, 0xFE52
    .word 0xFE54, 0xFE61
    .word 0xFE63, 0xFE63
    .word 0xFE68, 0xFE68
    .word 0xFE6A, 0xFE6B
    .word 0xFF01, 0xFF03
    .word 0xFF05, 0xFF0A
    .word 0xFF0C, 0xFF0F
    .word 0xFF1A, 0xFF1B
    .word 0xFF1F, 0xFF20
pun_end:
.section .bss
.balign 16
tkc:    .skip TC_SIZE
