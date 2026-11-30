#include "platform.inc"
// Model file contract, shared by model.S, modelblob.S and mmu.S.
//
// Delivery, chosen at build time:
//   default          the firmware loads the model file at MODEL_BASE. boot/config-pi5.txt has
//                    "initramfs model.bin 0x00800000" (no "=" in that line).
//   -DMODEL_LINKED   modelblob.S .incbin's MODEL_FILE into the .model section, which
//                    link.ld puts on a 2MB boundary.
// Either way the file starts with this 256-byte little-endian v2 header (docs/model-format.md
// has the full description). All model dimensions live in the file, none in the code.
//    0 u64 magic "TERNLLM\0"       8 u32 version         12 u32 header size
//   16 u64 total file size (header included, multiple of 64)
//   24 u32 n_layers   28 hidden   32 ffn   36 n_heads   40 n_kv_heads   44 head_dim
//   48 u32 vocab      52 ctx_len  56 f32 rope_theta   60 f32 norm_eps
//   64 u32 flags (bit0 tied embeddings, bit1 sub-LN norms, bit2 gated MLP, bit3 qkv bias,
//      bit4 qk-norm, bit5 qact)
//   68 u32 act_bits (8, or 0 for float activations)   72 activation kind (0 silu)
//   76 tokenizer kind (0 sentencepiece, 1 byte-level BPE with the GPT-2 scanner, 2 byte-level
//      BPE with the Falcon pre-tokenizer, 3 byte-level BPE with the Qwen pre-tokenizer)   80 n_tensors
//   84 i32 bos id   88 i32 eos id   92 i32 unk id (-1 = none)   96 u32 reserved
//  104 u64 tensor table offset   112 u64 tokenizer offset   120 u64 tokenizer size
//  128 u64 rope table offset (0 = none)   136 u64 rope table size
//  144 u32 chat kind (0 none = continuation model, 1 = template)   148 i32 stop token id
//      (e.g. <|im_end|>, -1 none)   152 u64 template blob offset (0 none)   160 u64 size
//      Template blob = three NUL-terminated strings: user-turn prefix, user-turn suffix
//      (ends with the assistant prefix), separator put before every turn after the first.
//      Chat kind 2 = FIM-capable base model (template blob strings are the fim prefix, suffix,
//      middle tokens).
//  168 u32 stop-min id + 1 (first special id that ends a FIM completion, 0 = none)
//  192 32-byte NUL-terminated model name (slot name, e.g. chat or coder)
//      172..191 and 224..255 reserved (zero). Old files have zeros in 144..255, so they stay valid.
//   flags: bit3 q/k/v biases, bit4 per-head q/k RMSNorm, bit5 int8-activation 4-bit layers.
// Tensor table entry, 64 bytes, all data offsets 64-byte aligned:
//    0 u32 id ((layer << 8) | role, layer 0xFFFF for global tensors)   4 u32 type
//    8 u32 rows   12 u32 cols   16 u64 data offset   24 u64 size in bytes (padded)
//   32 f32 per-tensor scale   36 u32 row stride in bytes   40 u64 per-row f32 scale offset (0 = none)
//   48 u32 group size (TT_INT4 only, 0 otherwise)   52..63 reserved
//   TT_INT4: two signed nibbles per byte (element 2j in the low nibble of byte j, values
//   -7..7), row stride = ceil(cols/2) rounded up to 64, value = q * scale[row][col/group],
//   f32 scales, rows * ceil(cols/group) of them at the per-row scale offset (T_RSCALE).
// MODEL_BASE is 2MB aligned and sits above the kernel, .bss, stack and guard arena
// (0x80000 to 0x600000). MODEL_MAX is the most mmu.S will map read-only there.
// Several files may follow each other, each at the next 2 MiB boundary (zero padded); mmu.S maps all of
// them read-only and the heap starts above the last. Everything above MODEL_BASE + MODEL_MAX up to
// RAM_END is read-write heap.
// MODEL_BASE, MODEL_MAX, RAM_BASE and RAM_END come from platform.inc (the values below are the
// Pi 5 ones: base 0x00800000, MODEL_MAX RAM_MB - 1024 MiB).
.equ MODEL_VERSION,  2
.equ MODEL_HDR_SIZE, 256
.equ MODEL_MAGIC,    0x004D4C4C4E524554
// Header offsets.
.equ H_VERSION,   8
.equ H_HDRSIZE,   12
.equ H_TOTAL,     16
.equ H_LAYERS,    24
.equ H_HIDDEN,    28
.equ H_FFN,       32
.equ H_HEADS,     36
.equ H_KVHEADS,   40
.equ H_HEADDIM,   44
.equ H_VOCAB,     48
.equ H_CTX,       52
.equ H_THETA,     56
.equ H_EPS,       60
.equ H_FLAGS,     64
.equ H_ACTBITS,   68
.equ H_ACTKIND,   72
.equ H_TOKKIND,   76
.equ H_NTENSORS,  80
.equ H_BOS,       84
.equ H_EOS,       88
.equ H_UNK,       92
.equ H_TABLE,     104
.equ H_TOK,       112
.equ H_TOKSZ,     120
.equ H_ROPE,      128
.equ H_ROPESZ,    136
.equ H_CHAT,      144
.equ H_STOP,      148
.equ H_TMPL,      152
.equ H_TMPLSZ,    160
.equ H_STOPMIN1, 168             // u32 id+1 of the first stop-class special id (0 none)
.equ H_NAME,      192             // 32-byte NUL-terminated slot name
.equ HP_BYTES,    80              // header bytes 24..103 are copied to model_state+16
// Flags.
.equ FLAG_TIED,   1
.equ FLAG_SUBLN,  2
.equ FLAG_GATED,  4
.equ FLAG_QKVBIAS, 8              // q/k/v projections have F32 biases (Qwen2)
.equ FLAG_QKNORM, 16              // per-head q/k RMSNorm before RoPE (Qwen3)
.equ FLAG_QACT,   32              // 4-bit layers with int8 group-quantised activations (FEAT-002)
// Tensor table entry.
.equ T_SIZE_ENT,  64
.equ T_ID,        0
.equ T_TYPE,      4
.equ T_ROWS,      8
.equ T_COLS,      12
.equ T_OFF,       16
.equ T_BYTES,     24
.equ T_SCALE,     32
.equ T_STRIDE,    36
.equ T_RSCALE,    40
.equ T_GROUP,     48
// Tensor types.
.equ TT_TERN2,    0               // 2-bit ternary, 00=0 01=+1 11=-1, 64 weights per 16 bytes
.equ TT_INT8,     1
.equ TT_F32,      2
.equ TT_F16,      3
.equ TT_INT4,     4               // see the tensor entry notes above
// Tensor roles (id low byte); global tensors use layer 0xFFFF.
.equ R_EMBD,      0
.equ R_OUTPUT,    1
.equ R_FNORM,     2
.equ R_ANORM,     3
.equ R_Q,         4
.equ R_K,         5
.equ R_V,         6
.equ R_O,         7
.equ R_FFNNORM,   8
.equ R_GATE,      9
.equ R_UP,        10
.equ R_DOWN,      11
.equ R_ASUBNORM,  12
.equ R_FSUBNORM,  13
.equ R_QBIAS,     14              // F32 [q dim], FLAG_QKVBIAS
.equ R_KBIAS,     15              // F32 [kv dim]
.equ R_VBIAS,     16              // F32 [kv dim]
.equ R_QNORM,     17              // F32 [head_dim], FLAG_QKNORM
.equ R_KNORM,     18              // F32 [head_dim]
.equ GLOBAL_ID,   0xFFFF00
// model_state (.bss in model.S). Offsets 16..95 mirror header offsets 24..103 minus 8, so
// S_LAYERS = H_LAYERS - 8 and so on. The engine reads dimensions from here.
.equ S_BASE,      0
.equ S_SIZE,      8
.equ S_LAYERS,    16
.equ S_HIDDEN,    20
.equ S_FFN,       24
.equ S_HEADS,     28
.equ S_KVHEADS,   32
.equ S_HEADDIM,   36
.equ S_VOCAB,     40
.equ S_CTX,       44
.equ S_THETA,     48
.equ S_EPS,       52
.equ S_FLAGS,     56
.equ S_ACTBITS,   60
.equ S_ACTKIND,   64
.equ S_TOKKIND,   68
.equ S_NTENSORS,  72
.equ S_BOS,       76
.equ S_EOS,       80
.equ S_UNK,       84
.equ S_TABLE,     96              // absolute pointers from here on
.equ S_TOK,       104
.equ S_TOKSZ,     112
.equ S_ROPE,      120
.equ S_ROPESZ,    128
.equ S_EMBD,      136             // tensor entry pointers
.equ S_OUT,       144
.equ S_FNORM,     152
.equ S_KV,        160             // KV cache base (heap above MODEL_BASE+MODEL_MAX), engine-sized
.equ S_KVSZ,      168
.equ S_POS,       176
.equ S_RNG,       184
.equ S_SCRATCH,   192
.equ S_SCRATCHSZ, 200
.equ S_LOADED,    208
.equ S_TOKW,      216             // tokenizer work area (engine_init carves it from the heap)
.equ S_TOKWSZ,    224
.equ S_STATE_SZ,  256
.equ HEAP_BASE,   (MODEL_BASE + MODEL_MAX)
// Tokenizer (src/tokenizer.S, blob format in docs/model-format.md). TOK_MAXTEXT is the longest
// text tok_encode accepts; the work area is TOK_WORK bytes (36 bytes per text byte plus slack).
// Model slots (FEAT-003): model_scan walks files placed back to back, each starting at the next
// 2 MiB boundary after the previous file, and fills slot_tab (model.S), MODEL_SLOTS entries of
// SL_SIZE bytes: file base, file size, pointer to the name (header 192), arena start (0 = the
// slot has not been initialised yet; src/chat.S fills it).
.equ MODEL_SLOTS, 32
.equ SL_SIZE,     32
.equ SL_FSIZE,    8
.equ SL_NAME,     16
.equ SL_ARENA,    24
.equ TOK_MAXTEXT, 16384
.equ TOK_WORK,    (36 * TOK_MAXTEXT + 256)
// Slot arena (src/chat.S slot_arena_get): bytes asked from the memory map for a slot's scratch,
// tokenizer work area and prefill buffers on top of its KV cache (ctx * kv bytes per token).
// ARENA_MIN: the least headroom (on top of the KV cache of the full context) the largest free extent must
// hold before slot_arena_get settles for it instead of evicting a card model (measured need on the 7B: 4.5 MiB).
// ARENA_SLACK_MB / ARENA_MIN_MB (test kernels only) override both so tiny models can run in a few MiB.
#ifdef ARENA_SLACK_MB
.equ ARENA_SLACK, (ARENA_SLACK_MB << 20)
#else
.equ ARENA_SLACK, (48 << 20)
#endif
#ifdef ARENA_MIN_MB
.equ ARENA_MIN,   (ARENA_MIN_MB << 20)
#else
.equ ARENA_MIN,   (16 << 20)
#endif
// Card models (src/loader.S, FEAT-004): slot_x holds SX_SIZE bytes per slot next to slot_tab. Initramfs
// slots keep flags 0 (never evicted); a card slot has SXF_CARD and is loaded on demand.
.equ SX_SIZE,     128
.equ SX_FLAGS,    0               // u32, bit 0 = SXF_CARD
.equ SX_NPIECES,  4               // u32 files STEM.BIN, STEM.B01 ...
.equ SX_TICK,     8               // u64 use tick (set on every switch-in, smallest = least recently used)
.equ SX_TOTAL,    16              // u64 bytes of all pieces (= header H_TOTAL)
.equ SX_STEM,     24              // 16 bytes, NUL-terminated 8.3 stem
.equ SX_PLACED,   40              // u32, scan candidate already placed by MODELS.TXT
.equ SX_OVRF,     44              // u32, SX_OVR holds a MODELS.TXT name
.equ SX_NAME,     48              // 32 bytes, NUL-terminated display name (SL_NAME points here)
.equ SX_OVR,      80              // 32 bytes, MODELS.TXT name override
.equ SXF_CARD,    1
.equ CARD_MAXCAND, 32
