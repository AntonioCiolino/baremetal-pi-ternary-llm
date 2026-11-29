# Model file format v2

One file, little endian, produced on the host by `tools/pack_model.py` (real models) or
`tools/gen_tiny_model.py` (tests). The Pi code (`src/model.S`) reads every dimension from it
at runtime; no model dimension is an assembly constant. Constants and offsets are named in
`src/model.inc`; the Python mirror is `tools/modelfile.py`.

Layout: header (256 bytes) | tensor table (`n_tensors` x 64 bytes) | tensor data, row scales,
tokenizer blob, RoPE table. Every block starts 64-byte aligned and is zero padded to a
multiple of 64 bytes. The total file size is a multiple of 64.

## Header
| Offset | Type | Field |
|---|---|---|
| 0 | u64 | magic `"TERNLLM\0"` |
| 8 | u32 | version = 2 |
| 12 | u32 | header size = 256 |
| 16 | u64 | total file size |
| 24 | u32 | n_layers |
| 28 | u32 | hidden |
| 32 | u32 | ffn (intermediate size) |
| 36 | u32 | n_heads |
| 40 | u32 | n_kv_heads (n_heads % n_kv_heads == 0; GQA when smaller) |
| 44 | u32 | head_dim (even; need not equal hidden / n_heads) |
| 48 | u32 | vocab |
| 52 | u32 | ctx_len |
| 56 | f32 | rope_theta |
| 60 | f32 | norm_eps |
| 64 | u32 | flags: bit0 tied embeddings (head = embedding), bit1 sub-LN norms present, bit2 gated MLP, bit3 q/k/v biases (`FLAG_QKVBIAS`, Qwen2), bit4 per-head q/k RMSNorm (`FLAG_QKNORM`, Qwen3), bit5 4-bit layers with int8 group-quantised activations (`FLAG_QACT`: act_bits must be 0, every layer matmul tensor TT_INT4 with group 64 and cols a multiple of 64, otherwise `engine_init` fails with 1; see docs/model-notes.md section 14) |
| 68 | u32 | act_bits: 8 = int8 per-token absmax activations before every ternary matmul, 0 = float activations |
| 72 | u32 | activation kind: 0 = SiLU (gate*up when gated) |
| 76 | u32 | tokenizer kind: 0 = SentencePiece (Llama), 1 = byte-level BPE (GPT-2 pre-tokeniser), 2 = byte-level BPE with the Falcon pre-tokeniser, 3 = byte-level BPE with the Qwen2 pre-tokeniser (Qwen2.5, Qwen3) |
| 80 | u32 | n_tensors |
| 84 | i32 | bos id (-1 = none, do not prepend) |
| 88 | i32 | eos id |
| 92 | i32 | unk id |
| 96 | u32 | reserved |
| 104 | u64 | tensor table offset (64-aligned) |
| 112 | u64 | tokenizer blob offset (0 = none) |
| 120 | u64 | tokenizer blob size |
| 128 | u64 | RoPE table offset (0 = none, engine computes it) |
| 136 | u64 | RoPE table size |
| 144 | u32 | `H_CHAT`: 0 = continuation model (default, old files), 1 = instruct model with a chat template, 2 = FIM-capable base model (template strings: the `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>` tokens; `model_check` accepts it; `/fim` in `src/chat.S` uses it, ordinary lines take the continuation path) |
| 148 | i32 | `H_STOP`: stop id that ends an instruct reply (`<|im_end|>`; -1 = none) |
| 152 | u64 | `H_TMPL`: offset of the chat template block (0 when `H_CHAT` is 0) |
| 160 | u64 | `H_TMPLSZ`: size of the template block |
| 168 | u32 | `H_STOPMIN1`: id + 1 of the first stop-class special id (Qwen: `<|endoftext|>` + 1; ids at or above it end a FIM completion); 0 = none |
| 172..191 | | reserved, zero |
| 192 | 32 bytes | `H_NAME`: NUL-terminated slot name (`chat`, `coder`); empty = none |
| 224..255 | | reserved, zero |

Roles 14..18 (`R_QBIAS`, `R_KBIAS`, `R_VBIAS`: F32 vectors of the q / kv dimension; `R_QNORM`, `R_KNORM`: F32 vectors of head_dim) follow the roles 0..13 of model.inc; the engine's per-layer pointer table holds 32 roles. Qwen3 can have `n_heads * head_dim != hidden`. Files may be zero-padded to a multiple of 2 MiB after `total size` (`pack_model.py --pad-2mb`). Several files on one card sit back to back: the kernel (`model_scan`) expects file N+1 at `align_up(base_N + total size_N, 2 MiB)`, so every file but the last must be padded (`prep-sd-pi5.sh` does it); the scan stops at the first word that is not the magic and reports a header with the magic that fails validation as `MODEL invalid at slot N`. Header 192 (`name`) is the label `/model NAME` matches; files without a name are listed as `model<N>`.

Fields 144..167 were reserved zero in the first v2 files, so an old file reads as a continuation model and stays valid (the version stays 2).
## Chat template block
Three NUL-terminated strings in this order: user prefix, user suffix (which ends with the assistant prefix), separator. The prompt loop (`src/chat.S`) builds each instruct turn as `[separator when the context is not empty] + prefix + line + suffix`. Falcon-E-1B-Instruct: prefix `<|im_start|>user\n`, suffix `<|im_end|>\n<|im_start|>assistant\n`, separator `\n`; the chat template renders no BOS (header bos -1), eos 11, stop id 228 (`<|im_end|>`). `model_check` requires the block inside the file with at least 3 NULs, `H_CHAT` 0, 1 or 2, and a stop id of -1 or below the vocabulary size. Chat kind 2 (FIM base model, `pack_model.py --fim`): the three strings are `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, stop id `<|endoftext|>`, and `H_STOPMIN1` = `<|endoftext|>` + 1 (151644 for Qwen2.5-Coder). Packed real files of this format: docs/model-notes.md section 15.

## Tensor table entry (64 bytes)
| Offset | Type | Field |
|---|---|---|
| 0 | u32 | id = (layer << 8) \| role. Layer 0xFFFF for global tensors |
| 4 | u32 | type (below) |
| 8 | u32 | rows (output features) |
| 12 | u32 | cols (input features) |
| 16 | u64 | data offset (64-aligned) |
| 24 | u64 | data size in bytes, including padding (multiple of 64) |
| 32 | f32 | per-tensor scale (ternary: the weight magnitude s; 0 otherwise) |
| 36 | u32 | row stride in bytes |
| 40 | u64 | offset of per-row f32 scales (0 = none); rows x 4 bytes |
| 48 | u32 | `T_GROUP`: INT4 group size (columns per scale), 0 for other types |
| 52..63 | | reserved |

Types: **0 TERN2** 2-bit ternary, codes 00=0, 01=+1, 11=-1 (10 reserved, reads as 0 in the
kernel, never written). 64 weights per 16 bytes, laid out as in `src/ternary.S`: weight i of
16-weight block k (k = 0..3) of a group is in bits [2k+1:2k] of byte i. Each row has
`ceil(cols/64)` groups, zero padded, and the row stride is that size rounded up to 64 bytes.
The kernel is called per row with `nblocks = cols/16`. Effective weight = code x per-tensor scale.
**1 INT8** signed bytes, row stride = cols rounded up to 64, effective value = q x per-row scale
(row scale array at the row-scale offset). **4 INT4** (Falcon embedding and head) two's complement nibbles, two per byte (element 2j in the low nibble of byte j; the packer writes -7..7, per group scale = max|w|/7), row stride = ceil(cols/2) rounded up to 64; effective value = q x scale, with one f32 scale per `T_GROUP` columns (group 64, a nonzero multiple of 16) stored row-major at the row-scale offset: `rows x ceil(cols/group)` f32. **2 F32** a vector (rows 1, cols n). **3 F16** reserved
for later, accepted by the validator, unused by the packer.

Roles: 0 token embedding, 1 output head (absent when tied), 2 final norm, 3 attention
norm, 4 q, 5 k, 6 v, 7 o, 8 FFN norm, 9 gate (absent when not gated), 10 up, 11 down,
12 attention sub-norm (before o), 13 FFN sub-norm (before down; absent without flag bit1).
Embedding and head are INT8 with row scales (`max|row|/127`), or INT4 with group scales (Falcon). Norms are F32. q/k/v/o/gate/up/down
are TERN2, or INT8 with per-row scales when `act_bits` is 0 (conventional models such as TinyLlama; the type is per tensor, `engine_init` accepts either for these seven roles in that case, with row stride = cols rounded up to 64). With `act_bits` 8 the layer tensors must be TERN2. Shapes: q is (n_heads*head_dim, hidden), k and v (n_kv_heads*head_dim, hidden),
o (hidden, n_heads*head_dim), gate and up (ffn, hidden), down (hidden, ffn), embedding (vocab, hidden).
Example, TinyLlama-1.1B-Chat-v1.0 (`pack_model.py --quant int8 --arch llama`, 1,103,322,496 bytes, 201 tensors): `n_layers 22, hidden 2048, ffn 5632, n_heads 32, n_kv_heads 4, head_dim 64, vocab 32000, ctx_len 2048, rope_theta 10000, norm_eps 1e-5, flags GATED (untied head, no sub-LN), act_bits 0, tok_kind 0, bos 1, eos 2`. Embedding, head and all 154 layer matmul tensors INT8 with row scales, 45 F32 norms (2 per layer plus the final one), chat block kind 1 with stop id 2 and the zephyr template strings.
The packer writes global tensors first, then layers in order; the engine finds tensors with
`model_find_tensor(id)` (linear search) or by walking the table, and should cache the pointers.

## RoPE table
f32 cos block then sin block, each `[ctx_len][head_dim/2]` row-major, angle = pos * theta^(-2i/head_dim),
NEOX pairing (element i with i + head_dim/2). Optional for `model_load`, required by the engine
(`src/engine.S` has no sin/cos; `engine_init` fails without a table of at least ctx_len x head_dim x 4 bytes).

## Tokenizer blob
Little endian, all offsets from the blob start, every part 4-byte aligned, opaque to `model.S`
(parsed by `src/tokenizer.S`, written by `tools/modelfile.py tok_blob`). Header (56 bytes): u32
n_tokens (equals the header vocab), n_merges, n_index, n_added, then ten u32 offsets, in this
order: token offsets (u32[n_tokens+1], into the string pool), token strings, scores (f32[n_tokens]),
types (u8[n_tokens], llama.cpp token_type: 1 normal, 2 unknown, 3 control, 4 user defined, 6 byte),
merge offsets (u32[n_merges+1]), merge strings (`"left right"`, informational), sorted index,
merge table, byte table, added ids.
- Sorted index (SentencePiece only; empty for BPE): ids of the normal (type 1) tokens ordered by
  (string bytes, id). `tk_find` binary searches it; no hash tables.
- Merge table (BPE only): n entries of 16 bytes `{left id, right id, rank, result id}` sorted by
  (left, right); rank is the position in the merge list (lowest merges first). Merges whose pieces
  are not all vocabulary tokens are dropped. The entry count is derived from the offsets.
- Byte table: u32[256]. SentencePiece: id of `<0xNN>` (type 6). BPE: id of the GPT-2 byte
  character of byte NN. 0xFFFFFFFF = missing (encode then uses the unk id).
- Added ids: tokens that are matched literally in the raw text before tokenising (HF
  `added_tokens`: `<s>`, `</s>`, and TriLM's runs of 2 to 24 spaces), longest first. `pack_model.py`
  takes them from tokenizer.json, uses the HF string for their id (the GGUF converter swaps
  `<pad>` and `</line>`), and sets the type of `special` ones to 3 so decode skips them.
Strings are the GGUF strings (UTF-8; SentencePiece pieces use U+2581, the BPE vocab uses the
GPT-2 byte-to-unicode mapping). The tokenizer work area (`TOK_WORK` = 36 x `TOK_MAXTEXT` + 256
bytes, `TOK_MAXTEXT` = 16384, raised from 4096 for `/fim` blocks, about 590 KB per model slot) is carved by `engine_init` from the heap and published in
`model_state` (S_TOKW, S_TOKWSZ). Algorithms and deviations: header comment of `src/tokenizer.S`
and `docs/model-notes.md` section 8.
## Validation (`model_check`, run by `model_locate` and `model_load`)
Magic, version 2, header size 256, total size >= 256, multiple of 64 and not above the window;
layers, hidden, ffn, vocab, ctx, n_heads, n_kv_heads, head_dim, n_tensors nonzero; n_heads %
n_kv_heads == 0; head_dim even; table 64-aligned and inside the file; for every tensor: type <= 4 (INT4 also needs a row-scale offset and a group that is a nonzero multiple of 16, with the scale table inside the file),
rows and cols nonzero, offset 64-aligned, offset + size inside the file, row scales inside; tokenizer
and RoPE blobs inside. `model_load` also needs the embedding and final norm, and the head when untied.
`model_state` (.bss) then holds the parsed fields (S_* offsets), table/tokenizer/RoPE pointers,
embedding/head/final-norm entry pointers, and reserved KV (S_KV = heap base), position and sampler
fields that `model_unload` zeroes. `engine_init` then sets S_KV/S_KVSZ (int8 KV cache) and
S_SCRATCH/S_SCRATCHSZ, carved from the heap that starts at the first 2 MB block after the model
file (`heap_start`, mmu.S) up to RAM_END. The engine also requires hidden, ffn and n_heads x head_dim
to be multiples of 16 and checks every layer tensor's type, shape and row stride.

## Expressing another model
Set the header fields and emit the tensors; nothing else changes. Examples: bitnet_b1_58-large is
24 layers, hidden 1536, ffn 4096, 16/16 heads, head_dim 96, vocab 32002, tied, sub-LN, gated, act_bits 8,
tokenizer 0. TriLM_560M is 24 layers, hidden 1280, ffn 3072, 20/20 heads, head_dim 64, vocab 50304,
untied, no sub-LN, gated, act_bits 0, tokenizer 1, bos -1. Falcon-E-1B-Instruct is 24 layers, hidden 2048,
ffn 9216, 16 heads with 2 kv heads (GQA), head_dim 128, vocab 32768, ctx 2048 (the model allows 32768),
rope_theta 1e6, eps 1e-5, untied, no sub-LN, gated, act_bits 8, tokenizer 2, bos -1, eos 11, stop 228,
H_CHAT 1, INT4 embedding and head (group 64); file 474,718,592 bytes, 219 tensors.

## Switching models
Supported: reboot with a different `model.bin` on the SD card. Also works, tested under QEMU by
`make test-llm` (model_switch: tiny-base at MODEL_BASE and tiny-odd at 16 MB in one run): several
models loaded at boot at different offsets, switched with `model_unload`, `model_load(new_base)`,
`engine_init`. The heap then starts above the highest loaded model's end; a second model must lie
above the first model's heap use. The firmware path (one `initramfs` file) loads only one model.

## Scale conventions
Per-tensor ternary scale is the value the host quantiser used: bitnet_b1_58-large `mean|W|` (checked
equal to the GGUF I2_S scale to float32 rounding), TriLM `max|W|` (weights are exactly {-s, 0, +s}).
