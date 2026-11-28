# Pi Zero 2 W bare-metal

Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53). Goals: SD card access, standard I/O (UART), and eventually an LLM running in assembly.

## Layout
- `src/` assembly sources (`boot.S`: parks cores 1-3, drops EL2 to EL1, enables NEON, sets `SCTLR_EL1`, sets stack, clears .bss, UART helpers; `mmu.S`: identity map, MMU and caches; `vectors.S`: exception vectors; `ternary.S`: NEON ternary dot-product kernels; `matvec.S`: ternary_matvec, quantize_act, int8_matvec; `fmath.S`: expf, softmax, silu, rmsnorm, vector helpers; `llmtests.S`: their tests; `engine.S`: generic transformer forward pass; `llmjob.S`: engine test mode (`-DLLM_JOB`); `tokenizer.S`: encode/decode; `chat.S`: UART prompt loop; `main.S`: self-test)
- `tests/run-selftest.sh` QEMU self-test, run with `make test`; `tests/run-llmtests.sh` engine tests, `make test-llm`
- `linker/link.ld` linker script, load address 0x80000
- `boot/config.txt` Pi boot partition config
- `scripts/` `run-qemu.sh`, `debug-gdb.sh`
- `docs/debugging.md` emulation, debug, and SD boot notes
- `build/` outputs (`kernel8.img`, ignored by git)

## Build and run
`./build.sh` (or `make`) builds `build/kernel8.img`. On macOS run `brew install qemu llvm lld` first; `build.sh` adds the keg-only llvm and lld to PATH. The toolchain is aarch64-none-elf-gcc if present, else clang + ld.lld. `make run` and `make debug` need QEMU and gdb-multiarch, see `docs/debugging.md`.

## Ternary dot-product kernels (`src/ternary.S`)
`ternary_dot_i8(act, w, nblocks)` and `ternary_dot_packed2(act, packed, nblocks)` (`nblocks` = elements / 16 for both) compute `sum(act[i] * w[i])` as an int32 with `w[i]` in {-1, 0, +1} and int8 activations, using no multiply instructions. Masks pick the activations where the weight is +1 and -1. Each is summed with widening pairwise adds (`saddlp` 8 to 16 bit, `sadalp` 16 to 32 bit), then the negative sum is subtracted. Int8 -128 with weight -1 gives +128 because the subtraction happens in 32 bits, and the 16-bit stage holds at most 2 * 128 per lane.

Packed encoding (2 bits per weight): `00` = 0, `01` = +1, `11` = -1, `10` reserved (counts as 0). 64 weights take 16 bytes: weight i of 16-element block k (0..3) is in bits `[2k+1:2k]` of byte i.

Sizes and padding:
- The packed stream is `ceil(nblocks/4) * 16` bytes. Unused fields in the last group are padding and must be `00`. The kernel handles `nblocks % 4` with a tail path that loads one full padded packed group but only 16 activation bytes per real block.
- Both kernels read exactly `nblocks * 16` activation bytes and never past the end. `nblocks == 0` returns 0 without any load.
- `ternary_dot_i8` only looks at the sign of each weight byte, so arbitrary int8 weights work.
- Alignment: boot leaves `SCTLR_EL1.A = 0`, so any alignment is legal in Normal memory. Use 16 bytes, or 64 for whole cache lines. Never pass pointers into Device memory (unaligned Device accesses fault). The linker script and `main.S` buffers use 64-byte alignment and sizes.

## Memory map, MMU and caches (`src/mmu.S`)
`mmu_init` builds an identity map before enabling the MMU, D-cache and I-cache (`SCTLR_EL1` M, C, I, WXN set, A clear). No page is both writable and executable:
- `0` to `0x80000`: unmapped, so null pointers fault.
- `.text`: read-only, executable. `.rodata`: read-only. `.data`: read-write, never executable. These use 4 KB pages in the first 2 MB block and must fit in it (`link.ld` asserts this).
- `.model`: starts on a 2 MB boundary (so the image can carry up to 1.5 MB of zero padding before it), mapped read-only with 2 MB blocks. An empty `.model` costs nothing.
- `.bss`, the page tables and the stack share one 2 MB block with 4 KB pages. The page between `.bss` and the stack (`__stack_guard`) is invalid, so a stack overflow faults before it can reach the page tables. The stack is 64 KB.
- Other RAM up to `RAM_END`: read-write, never executable (heap, KV cache, activations), Normal write-back cacheable, inner shareable.
- `RAM_END` = `512 MB - GPU_MEM_MB`, 496 MB (`0x1F000000`) now. `GPU_MEM_MB` (in `src/model.inc`) must equal `gpu_mem` in `boot/config.txt` (currently 16, the firmware minimum). `make test-faults` checks they match. `gpu_mem=16` has not been tried on hardware; if the Pi does not boot, raise it to 32 and change `GPU_MEM_MB` to 32. From `RAM_END` to `0x3F000000` is unmapped and faults.
- `0x3F000000` to `0x40000000` (peripherals) and `0x40000000` (ARM local peripherals, 1 GB block): Device-nGnRnE.
- A 2 MB guard arena (`__guard_start` to `__guard_end`, NOLOAD) is mapped with 4 KB pages and the last page is invalid, so the self-test can place buffers right before it and catch over-reads.
- `vectors.S` installs `VBAR_EL1`. Any exception prints `EXCEPTION esr= far= elr=` (full 64-bit FAR and ELR) and `SELFTEST FAIL`, then parks.
`make test-faults` (`tests/run-faulttests.sh`, cases in `src/faulttest.S`) builds one kernel per forbidden access and checks the syndrome and fault address: write to `.text`, write to `.rodata`, execute from `.data`, execute from heap, stack overflow, null read, read at `RAM_END`.
## Model file (`src/model.inc`, `src/model.S`)
Two delivery modes, same header, same reading code:
- **Default: separate file.** `boot/config.txt` has `initramfs model.bin 0x00800000` (no `=` in that line), so the firmware loads `model.bin` from the SD card at `MODEL_BASE`. `mmu.S` reads the header total size before the MMU is on and maps the file read-only and never executable up to its end rounded up to 2 MB (the whole `MODEL_MAX` = 336 MB window if there is no valid header). The heap (`heap_start`) begins right after it. Swap models by changing the file. Whether the Zero 2 W firmware accepts a file this large is untested.
- **Linked: `-DMODEL_LINKED -DMODEL_FILE=\"path\"`.** `modelblob.S` `.incbin`s the file into the `.model` section (2 MB aligned, read-only). Example: `make EXTRA_CFLAGS='-DMODEL_LINKED -DMODEL_FILE=\"build/m.bin\"'`.
Header v2 (256 bytes) carries all hyperparameters and a tensor table; the format is in `docs/model-format.md`. `model_locate` returns ok, none (first word zero) or invalid; `model_load(base)` fills `model_state`, `model_unload` clears it. `main` prints `MODEL none`, `MODEL invalid`, or `MODEL ok size=<hex>`, `MODEL cfg L=.. H=.. ...` and `MODEL unload ok`. Host tools (`tools/`, numpy, run from the FastDisk venv): `pack_model.py` (HF + GGUF tokenizer -> model.bin), `gen_tiny_model.py` (random test models), `ref_engine.py` (numpy reference of the engine math), `ref_tokenizer.py` (HF and blob tokenizer references).

`src/tokenizer.S` is the tokenizer (SentencePiece with byte fallback, or GPT-2 byte-level BPE, chosen by the header; encode, decode, added tokens) driven by the model file's tokenizer blob. `make test-llm` checks it against HF ids on both real vocabularies (when the packed models exist) and tiny synthetic ones; see `docs/model-notes.md` section 8 for the deviations (ASCII-exact Unicode classes, no NFC).
`make test-model` (`tests/run-modeltests.sh`) loads valid tiny models (four variants, cfg line checked) and 16 broken files at `MODEL_BASE` with QEMU's loader device and builds the linked variant too. The heap starts at the first 2 MB block after the model file (`heap_start`, set by `mmu_init`; in the linked build, after the guard arena).
## Engine (`src/engine.S`)
`engine_init(model_state)` reads every dimension from the loaded header and tensor table (no model constants in the code), checks each layer tensor's type, shape and stride, and carves from the heap: per-layer tensor pointers, activation scratch, logits, scores and the KV cache. The KV cache is int8 (K after RoPE and V, one absmax scale per token and kv head), `n_layers * (2 * kv_dim + 8 * n_kv_heads)` bytes per token. If it does not fit below `RAM_END` the context is clamped and `ENGINE ctx clamped` is printed. `engine_forward(token, pos)` returns the logits; `engine_argmax` is the greedy sampler (ties to the lowest id); `model_unload` resets the engine. Order of operations and quantisation follow `docs/model-notes.md`. Both activation modes are supported: int8 per-token activations (`act_bits 8`, bitnet) and float activations with a multiply-free ternary kernel (`act_bits 0`, TriLM). A RoPE table in the model file is required.
`make test-llm` builds one kernel with `-DLLM_JOB` and runs six tiny model variants, a model switch (two models with different dimensions at two bases in one run) and two mutation checks under QEMU, comparing with `tools/ref_engine.py` (greedy tokens exact, top-5 logits within 1e-4 of max |logit|). `tests/run-llmtests.sh --real [MODEL.bin REF.txt]` runs a packed real model on the fixed prompts: bitnet_b1_58-large and TriLM 560M results are in `docs/model-notes.md` section 7 (QEMU only, real-hardware speed unmeasured).
## Chat loop (`src/chat.S`)
After `SELFTEST PASS`, `chat_main` runs if `model_locate` finds a valid model (otherwise the kernel idles as before). It loads the model, runs `engine_init`, prints `ctx=0/<ctx_len>` and loops: `> ` prompt, one line from the UART (`uart_getc` polls `UARTFR.RXFE`; echo, Backspace/DEL, CR or LF ends, 255 characters at most), `tok_encode` (BOS only while the context is empty), `engine_forward` over the new tokens, greedy generation until the model's eos id or 64 tokens, each token decoded and printed as it is produced, then `ctx=<pos>/<ctx>`. The KV cache and position persist across turns. A token that would land at `pos == ctx` first prints `ctx full, reset`, re-runs `engine_init` (position 0, same heap areas) and is fed at position 0, so older context is dropped. Every generated token except eos is fed back so the next turn sees it. Connect to the Pi's UART (115200 8N1) with a terminal; `make run` shows it on stdio under QEMU.
Swap models by replacing `model.bin` on the SD card and rebooting. Future option (design note only, not built): load several small models at different offsets at boot and switch the `model_state` pointer. Memory map with a model: `0x00800000` model file (read-only, up to `MODEL_MAX` 336 MB, rounded up to 2 MB), heap above it up to `RAM_END` holding tensor pointers, activation scratch, logits, tokenizer work area (about 144 KB) and the int8 KV cache (bitnet_b1_58-large: heap at `0x0DC00000`, KV 157 MB at ctx 2048; TriLM 830M: heap `0x14200000`, KV 160 MB at ctx 2048, fits, see docs/size-report.md).
Test: `make test-llm` drives the loop through QEMU's stdio serial (`tools/chat_test.py`): two turns on a SentencePiece and a BPE tiny model, four turns on a ctx-24 model that forces a reset, and a model-less run that must not start the loop; prompt ids, generated ids, printed text and the `ctx=` counter equal a host simulation built from `tools/ref_engine.py`. `tests/run-llmtests.sh --chat [MODEL.bin]` runs one turn on a real model.
The packed ternary weights themselves are as described above: 100M parameters at 2 bits are about 25 MB. The file must already be padded to `ceil(nblocks/4)*16` bytes per row with `00` fields.
MMU and cache setup has only been run under QEMU. It is untested on real hardware.

`make test` builds, runs `src/main.S` under QEMU raspi3b, and requires `SELFTEST PASS`. The self-test compares both kernels with a scalar reference on zero, all +1, all -1, -128 with -1, 1024-block 127 and -128 cases (16-bit overflow), random data, nblocks 0, 1, 2, 17, arbitrary int8 weights, reserved code `10`, and guard-page cases (`guard_act_*`, `guard_w_*`, plus unaligned variants) where buffers end at an unmapped page so any over-read faults. Changing `cmlt` to `cmgt` or dropping the final subtraction makes it fail.

Notes:
- Boot enters at EL2 (QEMU and Pi firmware), so `boot.S` sets `HCR_EL2.RW`, clears `CPTR_EL2` traps, drops to EL1, and sets `CPACR_EL1.FPEN = 0b11` before any NEON instruction.
- Caches and MMU are on after `mmu_init` (see above), so NEON loads run at cached speed on real hardware.
- `boot/config.txt` uses `arm_64bit=1`. `arm_control=0x200` is a legacy Pi 2/3 option and is not used.
- The SD card needs `bootcode.bin`, `start.elf` and `fixup.dat` next to `kernel8.img` and `config.txt`.

## Final results and status
- Size: `build/kernel8.img` 26,981 bytes (text 26,857, no model inside); packed models bitnet_b1_58-large 221,424,960 bytes, TriLM 560M 242,288,832 bytes. Memory budgets and the comparison with the 24 KB x86-64 llm.asm (different ISA, design reference only) are in `docs/size-report.md`.
- Greedy match under QEMU against the fp32 HF reference: bitnet 6/6, TriLM 5/6 (near tie, int8 embedding/head); tokenizer 39/39. Speed under QEMU 1.73 and 0.29 tok/s.
- Decisions: assembly only; separate `model.bin` loaded by the firmware by default, linked mode optional; model format v2 (`docs/model-format.md`); int8 KV cache; int8 embedding/head.
- **Unverified (never run on real hardware):** booting on a Zero 2 W, the firmware `initramfs` size limit for a 220 to 240 MB file (fallback: linked mode), `gpu_mem=16` with `RAM_END` = 496 MB (fallback `gpu_mem=32`), UART RX, real tokens per second.
