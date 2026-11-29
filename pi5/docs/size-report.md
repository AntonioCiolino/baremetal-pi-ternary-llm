# Size report

**Current (after /system, /time and the SMP start-up check):** `build/kernel8.img` 37,812 bytes, `llvm-size` text 35,640 (code + read-only data), bss 2,216,792 (not in the image). The sections below record earlier measurements.

Default build (separate model file, no embedded model), `./build.sh`, measured with `llvm-size` on `build/kernel8.elf`.

| Item | Bytes |
|---|---|
| `build/kernel8.img` | 36,956 (26,981 before the Falcon and 4-core work) |
| `.text` | 20,356 |
| `.rodata` | 6,501 |
| `.data` | 0 |
| `.bss` | 82,368 (not in the image) |
| `.guard` arena | 2,097,152 (NOLOAD, not in the image) |

Text + rodata = 26,857 bytes (llvm-size "text"). The image is 124 bytes larger than that, which is alignment padding between sections.

## Per object (text bytes; bss in parentheses)

boot 696, mmu 824 (24,576), vectors 2,065, ternary 444, main/self-test 3,016 (37,120), fmath 1,116, matvec 760, engine 3,277 (448), tokenizer 3,936 (192), model loader 1,560 (256), chat 806 (1,840). The remaining text is `llmtests`/job glue and the test-only data in `.rodata`.

## Comparison

The x86-64 reference (alesha-pro/llm.asm) is about 24 KB. This kernel is about 26 KB, 2.5 KB larger, and also contains the MMU with W^X, exception vectors, the self-test, a tokenizer for two schemes (SentencePiece and byte-level BPE), and the UART prompt loop. The self-test and its data account for part of the size and are not needed for a production image.

The model is not part of the image by default. It is a separate file loaded by firmware (`initramfs`). With `-DMODEL_LINKED` the model file is added to the image after a 2 MB alignment gap.

## Final measurements (Mac, clang + ld.lld, `make`, default build)
The default build already contains no model (no `-DMODEL_LINKED`; `modelblob.o` is empty and `.model` is 0 bytes), so the "normal" and "model-less" kernels are the same binary: **`build/kernel8.img` = 36,956 bytes** (26,981 before the Falcon work: INT4 kernels, tokenizer kind 2, instruct loop; 32,797 before the 4-core work: smp.S, per-core stacks, wfi). `llvm-size build/kernel8.elf`: text 34,784, data 0, bss 2,196,296 (including the 2 MB `.guard` arena, not in the image). `make test`: `SELFTEST PASS`, 210 PASS lines. The older sizes in this report (26,857 text, the LLM_JOB kernel 31,333 bytes) are from before that work. The `-DLLM_JOB` test kernel (used by `make test-llm`) is 31,333 bytes image, text 29,161, bss 2,232,768.

## Packed models (`/Volumes/FastDisk/ai/bitnet-baremetal/`, not in git, tools/pack_model.py format v2 with tokenizer blob)
| model | file bytes |
|---|---|
| bitnet_b1_58-large.bin | 221,424,960 (211.2 MiB) |
| TriLM_560M.bin | 242,288,832 (231.1 MiB) |
| TriLM_830M.bin | 327,863,488 (312.7 MiB) |
All files load at `MODEL_BASE` 0x00800000 and fit `MODEL_MAX` (now 464 MiB, raised from 256 MB for TriLM 830M and again for Falcon). Embedding/head are int8 with a per-row scale. With `-DMODEL_LINKED` the same bytes go into `kernel8.img` after a 2 MB alignment gap (image would be about 2 MB + model size).

## Runtime memory budget (heap above the model file, below `RAM_END` = 496 MB; from QEMU runs, docs/model-notes.md section 7)
| item | bitnet_b1_58-large | TriLM 560M |
|---|---|---|
| heap start | 0x0DC00000 | 0x0F000000 |
| heap free | 276 MiB | 256 MiB |
| KV bytes/token (int8 K,V + scales) | 76,800 | 65,280 |
| KV at ctx 2048 | 157,286,400 (150 MiB) | 133,693,440 (127.5 MiB) |
| scratch (activations, logits, scores, pointers) | 229,440 (before 4 cores) | 283,136 (before 4 cores) |
| heap high-water | 157,515,840 | 133,976,576 |
| tokenizer work area | about 144 KB (carved by `engine_init`, included in the high-water mark) | same |
With four cores the attention score buffer (`E_SC`) is allocated once per core. Measured from the `ENGINE ok` line of the 4-core runs, used minus KV is 401,728 bytes (bitnet), 455,424 (TriLM 560M) and 469,248 (Falcon); this is 172,288 bytes above the table for the two models in it (the per-core score buffers plus the tokenizer work area carved by `engine_init`). Heap margins above shrink by that amount only. Both fit in 496 MB with ctx 2048 (bitnet leaves about 126 MiB of heap, TriLM about 128 MiB). The 2 MB kernel guard arena and `.bss` sit below the model.

## Greedy-token match (QEMU, fp32 HF reference, 6 prompts x 16 tokens)
bitnet_b1_58-large 6/6, TriLM 560M 5/6 (one near tie moved by int8 embedding/head; `tools/ref_engine.py` on the packed file agrees with the engine). Tokenizer 39/39 prompts equal HF for both models. Speed under QEMU TCG only: 1.73 tok/s (bitnet), 0.29 tok/s (TriLM); real-hardware speed is unmeasured.

## Comparison with the 24 KB x86-64 reference
github.com/alesha-pro/llm.asm is a different ISA (x86-64) and a different design (Qwen3-0.6B Q8, no ternary); it is a design reference only, nothing is ported. Its ~24 KB is a figure from that project and was not re-measured here. Our kernel is 26,981 bytes (about 2.9 KB more, 12%) and additionally holds the MMU with W^X, exception vectors, a self-test (a part of the size, removable for production), two tokenizers and a UART prompt loop. Model weights are outside both figures.

## Unverified
Since this report was written, boot, `gpu_mem=16` with `RAM_END` = 496 MB, UART RX, a 453 MiB `initramfs` file and real tok/s for bitnet_b1_58-large and Falcon have been verified on a Zero 2 W (see results.md). Still unverified on hardware: the TriLM models.

## TriLM 830M (measured under QEMU, int8 embedding and head, ctx 2048, no clamp) [V under QEMU only]
| item | value |
|---|---|
| model file | 327,863,488 bytes (0x138ACCC0), 219 tensors; embedding and untied head 50304 x 1536 each |
| heap start | 0x14200000 (model end rounded up to 2 MB) |
| heap free | 182,452,224 bytes (174 MiB) up to RAM_END 0x1F000000 |
| KV per token | 78,336 bytes (24 layers x (2 x 1536 int8 + 2 x 24 f32 scales)) |
| ctx chosen | 2048 (header ctx; the clamp was not needed), KV 160,432,128 bytes |
| scratch + tokenizer work | about 450 KB (used 0x996DF00 total with KV) |
| high-water (heap end) | 0x1DB6DF00; 21.5 MB spare below RAM_END |
| int8 clamp limit | the heap would hold 2323 tokens at most: (182,452,224 - 450,304) / 78,336 |
- Greedy vs the fp32 HF reference: 5/6 identical (`tests/run-llmtests.sh --real $FD/TriLM_830M.bin tests/ref/TriLM_830M-greedy.txt`). The miss ("The capital of France is", first diff at token 5) is a near tie: HF has 1533 where the engine takes 5112; `tools/ref_engine.py` on the packed file gives the same 5112, so the difference comes from int8 embedding/head quantisation, as for the 560M. Speed under QEMU 0.19 tok/s (not Pi speed). Tokenizer 39/39. Prompt loop (`run-llmtests.sh --chat`): three turns incl. `/clear` match the `tools/chat_test.py` simulation (greedy with the 1.1 repetition penalty and first-sentence stop); the `-DCHAT_NOSTOP` mutation check is skipped on 830M because its first sentence runs past 16 tokens.
- Int4 embedding/head (note only, not implemented, not needed): saves about 77 MB (155 MB int8 -> 77 MB), would leave about 99 MB more heap. Not needed since 2048 tokens fit.
- Margin: the 21.5 MB spare is only about 270 tokens of KV. `gpu_mem=16` works on hardware; if the firmware or GPU takes more, the engine clamps ctx (tested by `ctx_clamp` in `make test-llm`) instead of failing. A 1.1B model is out of scope.
## Falcon-E-1B-Instruct (measured under QEMU, INT4 embedding and head group 64, ctx 2048, no clamp) [V under QEMU only]
| item | value |
|---|---|
| model file | 474,718,592 bytes (0x1c4ba180 = 452.73 MiB), 219 tensors; embedding and untied head 32768 x 2048, INT4 (1024 B per row + 32 f32 scales per row) |
| load address | 0x00800000; the file ends at 460.73 MiB |
| heap start | 0x1CE00000 (462 MiB) |
| heap free | 34 MiB up to RAM_END 0x1F000000 |
| KV per token | 12,672 bytes (24 layers x (2 x 256 int8 + 2 x 2 f32 scales)) |
| ctx chosen | 2048 (the model's own limit is 32768; the file carries a 2048 RoPE table), KV 25,952,256 bytes (24.75 MiB) |
| scratch + logits + tokenizer work | 444,672 bytes (logits 131,072) |
| engine total | 0x0192c900 = 26,331,392 bytes (25.1 MiB) |
| high-water (heap end) | 0x1E72C900; 9,254,656 bytes (8.8 MiB) left below RAM_END |
| why INT4 | int8 embedding and head would add about 76 MB (file about 530 MB), which does not fit in 496 MB |
- Greedy vs the fp32 HF reference: 3/6 identical (France, def fib, quick brown fox); the misses are near ties (margins 0.06 to 0.35 logits) and the engine equals `tools/ref_engine.py` on the packed file for 6/6 prompts. Speed under QEMU 0.94 to 0.95 tok/s (not Pi speed). Tokenizer 74/74. INT4 study (group 64): wikitext perplexity 11.2186 to 11.2764 (+0.058; int8 +0.035).
- Verified on hardware (2026-11-28): the firmware loaded the 453 MiB file, `gpu_mem=16` at this memory use works, speed 1.1 to 1.3 tok/s.
## Pi 5: model window and the Qwen card layouts (FEAT-005 of pi5-qwen-coder) [V under QEMU virt only]
- Window: `RAM_MB` 8128 (8 GB board minus 64 MB unmapped at the top), `MODEL_MAX` = `RAM_MB - 1024` MiB = 7104 MiB for all model files together, from `MODEL_BASE` 0x00800000. The last 1 GiB holds every slot's arena (KV cache, scratch, tokenizer work area). `prep-sd-pi5.sh --ram-mb N` shrinks both (3072 on a 4 GB board gives a 2048 MiB window).
- KV per token (int8 K and V, one scale per token and kv head): Qwen2.5-Coder-7B 28,672 B (115.5 MiB at ctx 4096, the `ENGINE ok kv=0x7380000` line), Qwen3-4B-Instruct-2507 73,728 B (288 MiB at 4096), Qwen2.5-Coder-1.5B 28 x 2 x 2 x 128 = 14,336 B, Qwen3-1.7B 28 x 2 x 8 x 128 = 57,344 B.
- 7B coder + 4B chat: 4,294,967,296 + 2,273,312,768 = 6,568,280,064 bytes (6264 MiB) of the 7104 MiB window; heap from 0x1C8000000 under virt (= 0x188000000 on the Pi 5, RAM at 0); the 7B arena uses 0x775D0C0 bytes (119.4 MiB) at ctx 4096, the 4B about 290 MiB, together about 410 MiB of the 1 GiB.
- Packed sizes (padded to 2 MiB): Qwen2.5-Coder-7B 4,294,967,296 (header total 4,294,343,744), Qwen3-4B-Instruct-2507 2,273,312,768, Qwen2.5-Coder-1.5B 878,706,688, Qwen3-1.7B 979,369,984, Qwen2.5-Coder-0.5B 287,309,824, Falcon-Coder-3B 809,500,672. INT4 group 64 costs 4.5 bits per weight (4 bits plus one f32 scale per 64).
