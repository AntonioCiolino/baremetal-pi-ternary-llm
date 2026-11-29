---
inclusion: always
---

# Project context: bare-metal ternary LLM on Raspberry Pi Zero 2 W

This file carries the project history so any Kiro session (cloud agent or local on the Mac) starts with full context. Update it when decisions change.

## Goal
Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53, 512 MB) that runs a ternary (1.58-bit, weights -1/0/+1) LLM. The model is planned to be embedded in `kernel8.img` through the `.model` linker section and `.incbin`. A ~100M-parameter model is about 25 MB packed at 2 bits per weight. There is no SD driver in the code. The Pi firmware loads the kernel from the SD card.

## Status
Tested under QEMU, and stage 1 has run on real hardware (2026-11-28): a Pi Zero 2 W booted kernel8.img from SD, printed the banner, `NEON OK`, `SMP cores=4`, 210 PASS and `SELFTEST PASS` over the ESP32-S3 serial bridge (`tools/esp32s3-bridge/`) with `gpu_mem=16`. Falcon-E-1B-Instruct (474,718,784 bytes) then loaded from one `initramfs` file (no split), and the prompt loop answered over UART (RX and TX both work). Hardware fixes: `uart_getc` now enables RTIM as well as RXIM (the real PL011 raises RXIM only at the half-full FIFO level, so keystrokes lagged tens of seconds; QEMU hid this), and `chat.S` strips trailing spaces from input lines. Details in docs/hardware-bringup.md, section Findings.
- Boot: QEMU raspi3b enters at EL2. `boot.S` drops to EL1, sets `CPACR_EL1.FPEN` to enable NEON, and sets `SCTLR_EL1` explicitly. Cores 1-3 are woken from the spin table (0xe0/0xe8/0xf0) with their own 64 KB stacks, shared page tables and SMPEN; the engine splits matvec, head and attention over all four cores (`smp.S`), bit-identical to `-DSINGLE_CORE`. Waits use `wfi` and ARM-local mailboxes (`wfe` hung about 1 run in 8). The UART prompt wait is `wfi` too (idle QEMU 0% CPU). Real-hardware behaviour of all of this is unverified.
- MMU (`mmu.S`): identity map with W^X (WXN set): `.text` RX, `.rodata` RO, `.data`/`.bss`/heap RW NX, `.model` RO NX on a 2 MB boundary. Unmapped page 0..0x80000 and an unmapped page between `.bss` and the stack. RAM up to `RAM_END` = 512 MB - `GPU_MEM_MB` (496 MB, `gpu_mem=16` in config.txt) is Normal write-back cacheable. Peripherals at 0x3F000000 and 0x40000000 are Device. A 2 MB guard arena has an unmapped last page.
- Exception vectors (`vectors.S`) print ESR and full 64-bit FAR and ELR, then `SELFTEST FAIL`.
- Kernels (`ternary.S`): `ternary_dot_i8` and `ternary_dot_packed2`. Packed codes: 00=0, 01=+1, 11=-1, 10 reserved (counts as 0). Both take `nblocks` = elements/16, handle the tail without over-reading, and use no multiply instructions. Packed stream size is `ceil(nblocks/4)*16` bytes with `00` padding.
- Tests: `make test` or `./build.sh test` runs a QEMU self-test. Expect 210 PASS lines (121 kernel + 54 matvec/quantiser/float-library cases from `src/llmtests.S` + 34 INT4 dot/axpy cases + 1 four-share smp case) and `SELFTEST PASS`. It includes guard-page over-read tests, including `nblocks == 0`. `make test-faults` runs 8 negative tests for the memory protections plus a `gpu_mem` consistency check. Mutation checks (e.g. `cmlt` to `cmgt`, dropping the final subtraction) make it fail.
- Tokenizer (`tokenizer.S`, FEAT-005): encode/decode for SentencePiece (bitnet) and byte-level BPE (TriLM) from the model file's tokenizer blob (sorted index, pair table, byte table, added ids); 39/39 prompts equal HF ids and round-trip for both real models and the tiny vocabularies (`make test-llm`, `tests/run-llmtests.sh --tok`); mutation `-DTOK_MUTATE` detected. Deviations: Unicode classes exact for ASCII only, no NFC. Packed models must be repacked with the current `tools/pack_model.py` (blob extended). `engine_init` carves the tokenizer work area (TOK_WORK). Details: docs/model-notes.md section 8.
- Engine (`engine.S`, FEAT-004): generic forward pass driven only by the header/tensor table; int8 KV cache (K after RoPE and V, one scale per token and kv head), runtime-sized from the heap that starts at the first 2 MB block after the model file (`heap_start`; mmu.S maps the model RO only up to its real end); greedy `engine_argmax`. `make test-llm` (`tests/run-llmtests.sh`, kernel built with `-DLLM_JOB`, job file at RAM_END-64KB): 6 tiny variants + model switch + 2 mutation checks vs `tools/ref_engine.py`. `tests/run-llmtests.sh --real`: bitnet_b1_58-large 6/6 greedy prompts identical to the fp32 reference, 1.73 tok/s under QEMU; TriLM 560M (same binary) 5/6, 0.29 tok/s, the miss is a near tie moved by the int8 embedding/head (ref_engine on the packed file agrees with the engine). Details: docs/model-notes.md section 7.

- Prompt loop (`chat.S`, FEAT-006; called chat in file names only): after `SELFTEST PASS`, if a valid model is found, prints `ctx=0/N` and runs a UART prompt loop (`> `, line edit, encode, greedy generate with a 1.1 repetition penalty over the last 64 context tokens, stop after the first sentence or at a newline, cap 64 tokens, eos ends; decode each token, `ctx=P/N`; `/clear` empties the context). `scripts/run-chat.sh [MODEL.bin]` runs it interactively under QEMU. KV and position persist across turns; at `pos == ctx` it prints `ctx full, reset`, re-runs `engine_init` and continues at position 0. `uart_getc` in `boot.S` polls RXFE and sleeps in `wfi` (RXIM|RTIM). No model: behaviour unchanged. `make test-llm` now also drives it over QEMU stdio serial (`tools/chat_test.py`, tiny SentencePiece/BPE, ctx-24 reset case, no-model case); `tests/run-llmtests.sh --chat [MODEL.bin]` runs three real turns incl. `/clear` against the `tools/chat_test.py` simulation. UART RX works on hardware. Models swap by replacing `model.bin` and rebooting; several-models-at-boot is a design note only. Kernel text is 26,857 bytes (llvm-size, default build).

## Design decisions and fixes to the original snippet
The user supplied conceptual material, a NEON ternary dot-product snippet and a `start.s`. Corrections made:
- `vzr` is not a register.
- The `sadalp`, `saddw` and `ssubw` operand shapes were invalid.
- Widening must be sign-correct (-128 * -1 = +128), so the subtraction happens in 32 bits.
- Use separate positive and negative 32-bit accumulators.
- Cortex-A53 has no `sdot`.
- `arm_control=0x200` is legacy. Use `arm_64bit=1`.

## Decisions (model layer)
- Terminology (user): bitnet_b1_58-large and the TriLM models are continuation (base) models, not chat models. They suit program-built, templated prompts; free-form interaction needs an instruct model. Do not call the UART loop a chat interface. Keep the continuation-model path working when instruct support is added (template only for instruct models).
- Falcon-E-1B-Instruct (done, FEAT-005 of task falcon-e-1b-instruct): instruct model, INT4 embedding/head (group 64, int8 would not fit), tokenizer kind 2 (Falcon pre-tokeniser), chat template stored in the model file (header H_CHAT/H_STOP/H_TMPL). `chat.S` instruct path: turn text = [separator when pos > 0] + prefix + line + suffix, BOS only at pos 0 (Falcon has none), no sentence or newline stop, ends at eos or the stop id `<|im_end|>` (fed, not printed), cap `CHAT_MAXGEN_I` 256, penalty 1.1 kept; continuation models (H_CHAT 0) unchanged. Done check passed under QEMU: `scripts/run-chat.sh Falcon-E-1B-Instruct.bin` answered 'What is the capital of France?' with 'The capital of France is Paris.', a follow-up used the context, `/clear` worked (docs/model-notes.md section 11). License: TII Falcon LLM License, weights not in git. 4 cores are used by default, bit-identical to single core (done).
- Assembly only. No C, no libc, no libm. Anything the model needs (expf, rsqrt, sin/cos or a RoPE table, softmax, tokenizer, sampler, memory layout) is written in assembly. The goal is a minimal working item, not a convenient one.
- llama.cpp / bitnet.cpp (local build in `~/bitnet/BitNet/build/bin`) is host-side tooling only: weight conversion, reference outputs (`llama-eval-callback` per-layer dumps), perplexity baseline. It never runs on the Pi.
- Model target: `1bitLLM/bitnet_b1_58-large` (0.7B, 24 layers, hidden 1536, MLP 4096, 16 heads MHA, vocab 32002, tied embeddings, context 2048, `input_bits: 8`). Estimated about 370 MB with a 2k context. BitNet-b1.58-2B-4T does not fit in 496 MB. TriLM 560M is a possible second check. Open: embedding/head at int8 vs 4-bit; confirm the model converts and runs in the local build.

- Model delivery: BOTH modes are implemented (`src/model.inc`, `model.S`, `modelblob.S`, `make test-model`, 51 PASS). Default is a separate file on the SD card, loaded by the firmware with `initramfs <file> <address>` in `boot/config.txt` (documented in the Raspberry Pi config.txt docs). `-DMODEL_LINKED -DMODEL_FILE=...` embeds it instead (the `.model` section, 2 MB aligned). Model file format v2 (256-byte header, 64-byte tensor table entries, `docs/model-format.md`) carries all hyperparameters; `model_load`/`model_unload` and `tools/pack_model.py`, `gen_tiny_model.py`, `ref_engine.py` exist. The kernel validates header and tensor table before use. Packed models (not in git): `/Volumes/FastDisk/ai/bitnet-baremetal/bitnet_b1_58-large.bin` 221 MB and `TriLM_560M.bin` 241 MB, both validate under QEMU. Not yet verified on hardware: firmware size limit for a ramfs file on the Zero 2 W (about 170-250 MB). Fallback if rejected: the linked mode.
- Reference for design: github.com/alesha-pro/llm.asm (MIT, x86-64, Qwen3-0.6B Q8 in pure assembly, bare-metal OS variant loads the model as a Multiboot module). Design reference only, nothing portable.

## Open items
- Falcon-E-1B-Instruct: file 474,718,592 bytes (452.73 MiB), heap 0x1CE00000, 34 MiB free, KV 12,672 B/token (24.75 MiB at ctx 2048), 8.8 MiB spare at the high-water mark (tight); engine greedy 3/6 vs fp32 (near ties), tokenizer 74/74, 0.94 tok/s under QEMU; firmware `initramfs` limit for a 453 MiB file unverified (likely too large; fallback linked mode or a smaller model).
- Model load address is `0x00800000` (MODEL_BASE), up to 464 MiB (MODEL_MAX, raised for Falcon; was 336 MB for TriLM 830M); read-only up to the file's end rounded to 2 MB, heap/KV above that up to RAM_END (bitnet: heap 0x0DC00000, 276 MiB free, KV 157 MB at ctx 2048; TriLM 830M 327,863,488 bytes: heap 0x14200000, 174 MiB free, KV 78,336 B/token, 160 MB at ctx 2048, high-water 0x1DB6DF00, no clamp needed, greedy 5/6, QEMU 0.19 tok/s, in-between model viable under QEMU, hardware unverified).
- `gpu_mem=16` and `RAM_END` = 496 MB are untried on hardware. Fallback: `gpu_mem=32`, `GPU_MEM_MB=32`.
- Real-hardware boot has never been tried. QEMU raspi3b is the only emulator in use.
- Firmware file-size limit for `initramfs` is unknown (files are 221 to 453 MB). If one large file is rejected, split it (packer option, e.g. 128 MB pieces) and list them comma-separated: `initramfs m1.bin,m2.bin,... 0x00800000`. Newer firmware concatenates multiple ramfs files in memory, so the kernel sees one contiguous file and needs no change. This helps only if the limit is per file. Paging from SD at run time is not an option for inference (each token reads the whole model) and needs an SD driver.
- Serial bridge for hardware bring-up: an ESP32-C6 running a USB-serial to UART forwarding sketch (3.3 V, no level shifting): GND to Pi pin 6, ESP TX to Pi pin 10 (GPIO15 RX), ESP RX to Pi pin 8 (GPIO14 TX), 115200 8N1.
- Split files are supported by `scripts/prep-sd.sh --split MB` (names m0, m1, ...; initramfs line under 80 characters). `gpu_mem=16` needs the cut-down firmware `start_cd.elf`/`fixup_cd.dat` (official config.txt docs); prep-sd.sh copies both pairs. `--gpu-mem 32` rebuilds with `GPU_MEM_MB_SET=32`.
- Next step (user, in progress): real-hardware bring-up with docs/hardware-bringup.md (stages: banner, BitNet, Falcon, timing with `/time`, 4 cores default, `--single-core` for comparison). `SMP cores=N` at boot; if cores 1-3 do not start the engine runs serially on core 0.
## Future work (parked by the user: "not the core need right now")
- Prompt-loop UX: a `/note` command that stores facts and prepends them as a "Notes:" block in the same turn as each question (host test: Falcon recalls facts given that way, but refuses "my dog's name" from earlier turns; `tools/falcon_recall_probe.py`); rewriting "my" to "the user's".
- Context management: two tiers (full transcript as text, compacted working KV context), `/compact` and `/context full`; rule-based compaction (dedupe repeated turns, shorten old answers, lift facts to notes) instead of 1B summaries; sliding window of whole turns with re-prefill instead of the full reset.
- Retrieval sidecar for lore: all-MiniLM-L6 (22 MiB int8) matches nomic at top-5 (97% vs 97%) on the lore-rag eval, BM25 alone 69% top-3 (`tools/bm25_eval.py`, `tools/embed_small_eval.py`); a BERT-style encoder in the engine plus a vector search would be needed.
- More models: Falcon-Coder-3B (about 805 MB packed, needs two boards with a layer split, PiTorch-style), BitNet-b1.58-2B-4T (839 MB, two boards). Ternary Qwen needs QAT/distillation on a GPU (no working ternary Qwen found; `tools/ternary_probe.py`). Model routing between several resident models.

## Layout
- `src/` (also `engine.S`, `fmath.S`, `matvec.S`, `tokenizer.S`, `chat.S`, `model.S`): `boot.S`, `mmu.S`, `vectors.S`, `ternary.S`, `main.S` (self-test)
- `linker/link.ld`: load address 0x80000, `.model` section, guard arena
- `boot/config.txt`: Pi boot config (`arm_64bit=1`, `kernel=kernel8.img`, UART enabled, `disable-bt`)
- `tests/run-selftest.sh`, `scripts/run-qemu.sh`, `scripts/debug-gdb.sh`
- `docs/debugging.md`: emulation, GDB and SD boot notes
- `README.md`: kernel, memory map and model embedding details

## Environments and workflow
- Testing (user rule): use the fastest check that answers the question; see docs/testing-notes.md "How to test a change". Kernel features: tiny models with `make test-llm` (seconds). Model behaviour (answers, refusals, prompts): the host (HF bf16 or `llama-completion`), never QEMU with a real model. Real-model QEMU runs only in `make test-llm-real`, once per change. Interactive runs with real models are the user's sign-off, so give them the command instead of driving it.
- Kiro cloud agent: `/projects/sandbox`. QEMU 9.2.2 and GDB 15.2 live in `.tools/` (not in git).
- Local Kiro on the user's M2 MacBook: `brew install qemu llvm lld`, then `./build.sh`. `build.sh` adds the keg-only llvm and lld to PATH.
- Toolchain: `aarch64-none-elf-gcc` if present, else clang + ld.lld + llvm-objcopy.
- GitHub `main` (AntonioCiolino/baremetal-pi-ternary-llm) is the source of truth. Pull before working and push after.
- Committing directly to `main` is allowed, except CI workflow files, which go through a PR. The user prefers `main` as the branch name.
- The `.agents/` directory (subagent plans and reviews) is tracked in git. Feature files are at `.agents/tasks/<task-id>/features/FEAT-*.json` (tasks: `task-ternary-neon-kernel`, `task-ternary-hardening`).
- Only `.kiro/steering/` is tracked. `.kiro/settings/` is environment-specific.

## Notes
Running on old Apple Watch S3/S4 hardware was judged impractical (secure boot, undocumented hardware).

## Final measured results (Mac, QEMU only)
- Current counts: `make test` 210 PASS + SELFTEST PASS; `make test-faults` 10 negative tests + gpu_mem; `make test-model` 51 PASS; `make test-llm` 44 PASS lines in 3-4 s (tiny models only; real models are in the slow tier `make test-llm-real`, about 6 min for four on 4 cores, up to 3 QEMUs at once) (incl. tiny-instruct, tiny-instructsmall reset, CHAT_NOTMPL mutation). `build/kernel8.img` is now 36,956 bytes (text 34,784); the 26,981-byte figures below predate INT4 and the instruct loop.
- `build/kernel8.img` 26,981 bytes (llvm-size text 26,857: .text 20,356, .rodata 6,501, data 0, bss 82,368 plus 2 MB guard arena); the default build already has no model inside. `make test` gives SELFTEST PASS with 175 PASS lines.
- Packed models: bitnet_b1_58-large 221,424,960 bytes, TriLM 560M 242,288,832 bytes. Budget at ctx 2048: KV 157,286,400 / 133,693,440 bytes, scratch 229,440 / 283,136 bytes, both fit below RAM_END. Details in `docs/size-report.md`.
- Greedy match vs fp32 HF reference: bitnet 6/6, TriLM 5/6 (near tie from int8 embedding/head); tokenizer 39/39.
- Versus llm.asm (x86-64, ~24 KB): different ISA and design, design reference only.
- Verified on hardware (2026-11-28): boot, 4 cores, `gpu_mem=16` / RAM_END 496 MB, 210 PASS, a 453 MiB `initramfs` file, UART TX and RX. Real speed, Falcon-E-1B-Instruct on 4 cores: 1.1 tok/s reply, about 1.2 tok/s prompt, boot to prompt 27 s.
