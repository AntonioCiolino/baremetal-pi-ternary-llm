# Pi Zero 2 W bare-metal

Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53). Goals: SD card access, standard I/O (UART), and eventually an LLM running in assembly.

## Layout
- `src/` assembly sources (`boot.S`: parks cores 1-3, drops EL2 to EL1, enables NEON, sets `SCTLR_EL1`, sets stack, clears .bss, UART helpers; `mmu.S`: identity map, MMU and caches; `vectors.S`: exception vectors; `ternary.S`: NEON ternary dot-product kernels; `main.S`: self-test)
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
`mmu_init` builds an identity map before enabling the MMU, D-cache and I-cache (`SCTLR_EL1` M, C, I set, A clear):
- `0` to `RAM_END` (`0x1C000000`, 448 MB): Normal, write-back cacheable, inner shareable (MAIR index 1). `RAM_END` is a constant in `mmu.S`. The Zero 2 W has 512 MB shared with the GPU, and the `gpu_mem` setting sets the split (`boot/config.txt` does not set it yet, so the firmware default applies), so RAM_END must stay at or below `512 MB - gpu_mem`. Raise or lower it together with `gpu_mem`. The area from `RAM_END` to `0x3F000000` is unmapped and faults.
- `0x3F000000` to `0x40000000` (peripherals) and `0x40000000` (ARM local peripherals, 1 GB block): Device-nGnRnE (MAIR index 0).
- A 2 MB guard arena (`__guard_start` to `__guard_end`, NOLOAD) is mapped with 4 KB pages and the last page is invalid, so the self-test can place buffers right before it and catch over-reads.
- `vectors.S` installs `VBAR_EL1`. Any exception prints `EXCEPTION esr= far= elr=` and `SELFTEST FAIL`, then parks.

## Embedding model weights
The linker script has a `.model` output section (64-byte aligned start, zero-padded to a multiple of 64 at the end, symbols `__model_start` and `__model_end`). Embed a packed weight file with:
```
.section .model, "a"
.balign 64
model_weights:
    .incbin "weights.bin"
```
100M ternary parameters at 2 bits each are about 25 MB, so the whole model fits in the 448 MB RAM_END map with room for activations and stacks. `kernel8.img` grows by the same amount and is loaded by the firmware at 0x80000. The file must already be padded to `ceil(nblocks/4)*16` bytes with `00` fields.

MMU and cache setup has only been run under QEMU. It is untested on real hardware.

`make test` builds, runs `src/main.S` under QEMU raspi3b, and requires `SELFTEST PASS`. The self-test compares both kernels with a scalar reference on zero, all +1, all -1, -128 with -1, 1024-block 127 and -128 cases (16-bit overflow), random data, nblocks 0, 1, 2, 17, arbitrary int8 weights, reserved code `10`, and guard-page cases (`guard_act_*`, `guard_w_*`, plus unaligned variants) where buffers end at an unmapped page so any over-read faults. Changing `cmlt` to `cmgt` or dropping the final subtraction makes it fail.

Notes:
- Boot enters at EL2 (QEMU and Pi firmware), so `boot.S` sets `HCR_EL2.RW`, clears `CPTR_EL2` traps, drops to EL1, and sets `CPACR_EL1.FPEN = 0b11` before any NEON instruction.
- Caches and MMU are on after `mmu_init` (see above), so NEON loads run at cached speed on real hardware.
- `boot/config.txt` uses `arm_64bit=1`. `arm_control=0x200` is a legacy Pi 2/3 option and is not used.
- The SD card needs `bootcode.bin`, `start.elf` and `fixup.dat` next to `kernel8.img` and `config.txt`.
