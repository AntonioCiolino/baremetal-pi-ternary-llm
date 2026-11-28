# Pi Zero 2 W bare-metal

Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53). Goals: SD card access, standard I/O (UART), and eventually an LLM running in assembly.

## Layout
- `src/` assembly sources (`boot.S`: parks cores 1-3, drops EL2 to EL1, enables NEON, sets `SCTLR_EL1`, sets stack, clears .bss, UART helpers; `mmu.S`: identity map, MMU and caches; `vectors.S`: exception vectors; `ternary.S`: NEON ternary dot-product kernels; `matvec.S`: ternary_matvec, quantize_act, int8_matvec; `fmath.S`: expf, softmax, silu, rmsnorm, vector helpers; `llmtests.S`: their tests; `main.S`: self-test)
- `tests/run-selftest.sh` QEMU self-test, run with `make test`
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
- `RAM_END` = `512 MB - GPU_MEM_MB`, 496 MB (`0x1F000000`) now. `GPU_MEM_MB` in `mmu.S` must equal `gpu_mem` in `boot/config.txt` (currently 16, the firmware minimum). `make test-faults` checks they match. `gpu_mem=16` has not been tried on hardware; if the Pi does not boot, raise it to 32 and change `GPU_MEM_MB` to 32. From `RAM_END` to `0x3F000000` is unmapped and faults.
- `0x3F000000` to `0x40000000` (peripherals) and `0x40000000` (ARM local peripherals, 1 GB block): Device-nGnRnE.
- A 2 MB guard arena (`__guard_start` to `__guard_end`, NOLOAD) is mapped with 4 KB pages and the last page is invalid, so the self-test can place buffers right before it and catch over-reads.
- `vectors.S` installs `VBAR_EL1`. Any exception prints `EXCEPTION esr= far= elr=` (full 64-bit FAR and ELR) and `SELFTEST FAIL`, then parks.
`make test-faults` (`tests/run-faulttests.sh`, cases in `src/faulttest.S`) builds one kernel per forbidden access and checks the syndrome and fault address: write to `.text`, write to `.rodata`, execute from `.data`, execute from heap, stack overflow, null read, read at `RAM_END`.
## Model file (`src/model.inc`, `src/model.S`)
Two delivery modes, same header, same reading code:
- **Default: separate file.** `boot/config.txt` has `initramfs model.bin 0x00800000` (no `=` in that line), so the firmware loads `model.bin` from the SD card at `MODEL_BASE`. `mmu.S` maps the `MODEL_MAX` (256 MB) bytes from there read-only and never executable. Swap models by changing the file. Whether the Zero 2 W firmware accepts a file this large is untested.
- **Linked: `-DMODEL_LINKED -DMODEL_FILE=\"path\"`.** `modelblob.S` `.incbin`s the file into the `.model` section (2 MB aligned, read-only). Example: `make EXTRA_CFLAGS='-DMODEL_LINKED -DMODEL_FILE=\"build/m.bin\"'`.
Header v2 (256 bytes) carries all hyperparameters and a tensor table; the format is in `docs/model-format.md`. `model_locate` returns ok, none (first word zero) or invalid; `model_load(base)` fills `model_state`, `model_unload` clears it. `main` prints `MODEL none`, `MODEL invalid`, or `MODEL ok size=<hex>`, `MODEL cfg L=.. H=.. ...` and `MODEL unload ok`. Host tools (`tools/`, numpy, run from the FastDisk venv): `pack_model.py` (HF + GGUF tokenizer -> model.bin), `gen_tiny_model.py` (random test models), `ref_engine.py` (numpy reference of the engine math).
`make test-model` (`tests/run-modeltests.sh`) loads valid tiny models (four variants, cfg line checked) and 16 broken files at `MODEL_BASE` with QEMU's loader device and builds the linked variant too. The heap starts above `MODEL_BASE + MODEL_MAX`.
The packed ternary weights themselves are as described above: 100M parameters at 2 bits are about 25 MB. The file must already be padded to `ceil(nblocks/4)*16` bytes per row with `00` fields.
MMU and cache setup has only been run under QEMU. It is untested on real hardware.

`make test` builds, runs `src/main.S` under QEMU raspi3b, and requires `SELFTEST PASS`. The self-test compares both kernels with a scalar reference on zero, all +1, all -1, -128 with -1, 1024-block 127 and -128 cases (16-bit overflow), random data, nblocks 0, 1, 2, 17, arbitrary int8 weights, reserved code `10`, and guard-page cases (`guard_act_*`, `guard_w_*`, plus unaligned variants) where buffers end at an unmapped page so any over-read faults. Changing `cmlt` to `cmgt` or dropping the final subtraction makes it fail.

Notes:
- Boot enters at EL2 (QEMU and Pi firmware), so `boot.S` sets `HCR_EL2.RW`, clears `CPTR_EL2` traps, drops to EL1, and sets `CPACR_EL1.FPEN = 0b11` before any NEON instruction.
- Caches and MMU are on after `mmu_init` (see above), so NEON loads run at cached speed on real hardware.
- `boot/config.txt` uses `arm_64bit=1`. `arm_control=0x200` is a legacy Pi 2/3 option and is not used.
- The SD card needs `bootcode.bin`, `start.elf` and `fixup.dat` next to `kernel8.img` and `config.txt`.
