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
