# Size report

Default build (separate model file, no embedded model), `./build.sh`, measured with `llvm-size` on `build/kernel8.elf`.

| Item | Bytes |
|---|---|
| `build/kernel8.img` | 26,981 |
| `.text` | 20,356 |
| `.rodata` | 6,501 |
| `.data` | 0 |
| `.bss` | 82,368 (not in the image) |
| `.guard` arena | 2,097,152 (NOLOAD, not in the image) |

Text + rodata = 26,857 bytes (llvm-size "text"). The image is 124 bytes larger than that, which is alignment padding between sections.

## Per object (text bytes; bss in parentheses)

boot 696, mmu 824 (24,576), vectors 2,065, ternary 444, main/self-test 3,016 (37,120), fmath 1,116, matvec 760, engine 3,277 (448), tokenizer 3,936 (192), model loader 1,560 (256), chat 806 (1,840). The remaining text is `llmtests`/job glue and the test-only data in `.rodata`.

## Comparison

The x86-64 reference (alesha-pro/llm.asm) is about 24 KB. This kernel is about 26 KB, 2.5 KB larger, and also contains the MMU with W^X, exception vectors, the self-test, a tokenizer for two schemes (SentencePiece and byte-level BPE), and the UART chat loop. The self-test and its data account for part of the size and are not needed for a production image.

The model is not part of the image by default. It is a separate file loaded by firmware (`initramfs`). With `-DMODEL_LINKED` the model file is added to the image after a 2 MB alignment gap.

## Final measurements (Mac, clang + ld.lld, `make`, default build)
The default build already contains no model (no `-DMODEL_LINKED`; `modelblob.o` is empty and `.model` is 0 bytes), so the "normal" and "model-less" kernels are the same binary: **`build/kernel8.img` = 26,981 bytes**. `llvm-size build/kernel8.elf`: text 26,857 (`.text` 20,356 + `.rodata` 6,501), data 0, bss 2,179,520 (`.bss` 82,368 + 2 MB `.guard` arena, neither in the image). `make test`: `SELFTEST PASS`, 175 PASS lines. The `-DLLM_JOB` test kernel (used by `make test-llm`) is 31,333 bytes image, text 29,161, bss 2,232,768.

## Packed models (`/Volumes/FastDisk/ai/bitnet-baremetal/`, not in git, tools/pack_model.py format v2 with tokenizer blob)
| model | file bytes |
|---|---|
| bitnet_b1_58-large.bin | 221,424,960 (211.2 MiB) |
| TriLM_560M.bin | 242,288,832 (231.1 MiB) |
Both files load at `MODEL_BASE` 0x00800000 and fit `MODEL_MAX` (256 MB). Embedding/head are int8 with a per-row scale. With `-DMODEL_LINKED` the same bytes go into `kernel8.img` after a 2 MB alignment gap (image would be about 2 MB + model size).

## Runtime memory budget (heap above the model file, below `RAM_END` = 496 MB; from QEMU runs, docs/model-notes.md section 7)
| item | bitnet_b1_58-large | TriLM 560M |
|---|---|---|
| heap start | 0x0DC00000 | 0x0F000000 |
| heap free | 276 MiB | 256 MiB |
| KV bytes/token (int8 K,V + scales) | 76,800 | 65,280 |
| KV at ctx 2048 | 157,286,400 (150 MiB) | 133,693,440 (127.5 MiB) |
| scratch (activations, logits, scores, pointers) | 229,440 | 283,136 |
| heap high-water | 157,515,840 | 133,976,576 |
| tokenizer work area | about 144 KB (carved by `engine_init`, included in the high-water mark) | same |
Both fit in 496 MB with ctx 2048 (bitnet leaves about 126 MiB of heap, TriLM about 128 MiB). The 2 MB kernel guard arena and `.bss` sit below the model.

## Greedy-token match (QEMU, fp32 HF reference, 6 prompts x 16 tokens)
bitnet_b1_58-large 6/6, TriLM 560M 5/6 (one near tie moved by int8 embedding/head; `tools/ref_engine.py` on the packed file agrees with the engine). Tokenizer 39/39 prompts equal HF for both models. Speed under QEMU TCG only: 1.73 tok/s (bitnet), 0.29 tok/s (TriLM); real-hardware speed is unmeasured.

## Comparison with the 24 KB x86-64 reference
github.com/alesha-pro/llm.asm is a different ISA (x86-64) and a different design (Qwen3-0.6B Q8, no ternary); it is a design reference only, nothing is ported. Its ~24 KB is a figure from that project and was not re-measured here. Our kernel is 26,981 bytes (about 2.9 KB more, 12%) and additionally holds the MMU with W^X, exception vectors, a self-test (a part of the size, removable for production), two tokenizers and a UART chat loop. Model weights are outside both figures.

## Unverified
Nothing here has run on real hardware. Unverified: boot on a Zero 2 W, the firmware `initramfs` size limit for a 221 to 242 MB file, `gpu_mem=16` with `RAM_END` = 496 MB, UART RX at 115200, real tok/s.
