# Pi Zero 2 W bare-metal

Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53). Goals: SD card access, standard I/O (UART), and eventually an LLM running in assembly.

## Layout
- `src/` assembly sources (`boot.S`: parks cores 1-3, drops EL2 to EL1, enables NEON, sets stack, clears .bss, UART helpers; `ternary.S`: NEON ternary dot-product kernels; `main.S`: self-test)
- `tests/run-selftest.sh` QEMU self-test, run with `make test`
- `linker/link.ld` linker script, load address 0x80000
- `boot/config.txt` Pi boot partition config
- `scripts/` `run-qemu.sh`, `debug-gdb.sh`
- `docs/debugging.md` emulation, debug, and SD boot notes
- `build/` outputs (`kernel8.img`, ignored by git)

## Build and run
`make` builds `build/kernel8.img` (aarch64-none-elf-gcc if present, else clang + ld.lld). `make run` and `make debug` need QEMU and gdb-multiarch, see `docs/debugging.md`.

## Ternary dot-product kernels (`src/ternary.S`)
`ternary_dot_i8(act, w, nblocks)` and `ternary_dot_packed2(act, packed, ngroups)` compute `sum(act[i] * w[i])` as an int32 with `w[i]` in {-1, 0, +1} and int8 activations, using no multiply instructions. Masks pick the activations where the weight is +1 and -1. Each is summed with widening pairwise adds (`saddlp` 8 to 16 bit, `sadalp` 16 to 32 bit), then the negative sum is subtracted. Int8 -128 with weight -1 gives +128 because the subtraction happens in 32 bits, and the 16-bit stage holds at most 2 * 128 per lane.

Packed encoding (2 bits per weight): `00` = 0, `01` = +1, `11` = -1, `10` reserved (counts as 0). 64 weights take 16 bytes: weight i of 16-element block k (0..3) is in bits `[2k+1:2k]` of byte i.

`make test` builds, runs `src/main.S` under QEMU raspi3b, and requires `SELFTEST PASS`. The self-test compares both kernels with a scalar reference on zero, all +1, all -1, -128 with -1, 1024-block 127 and -128 cases (16-bit overflow), random data, and nblocks 0, 1, 2, 17. Changing `cmlt` to `cmgt` or dropping the final subtraction makes it fail.

Notes:
- Boot enters at EL2 (QEMU and Pi firmware), so `boot.S` sets `HCR_EL2.RW`, clears `CPTR_EL2` traps, drops to EL1, and sets `CPACR_EL1.FPEN = 0b11` before any NEON instruction.
- Caches and MMU are off, so NEON throughput will be low on real hardware until they are enabled. That is not done yet.
- `boot/config.txt` uses `arm_64bit=1`. `arm_control=0x200` is a legacy Pi 2/3 option and is not used.
- The SD card needs `bootcode.bin`, `start.elf` and `fixup.dat` next to `kernel8.img` and `config.txt`.
