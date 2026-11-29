# Debugging and emulation

## Tools to install (not present in the initial sandbox)
- `qemu-system-aarch64` (Debian/Ubuntu: `qemu-system-arm`)
- an AArch64 bare-metal toolchain (`aarch64-none-elf-*`, or `gcc-aarch64-linux-gnu`). Clang + `ld.lld` + `llvm-objcopy` also work and are what the Makefile falls back to.
- `gdb-multiarch`

## Emulation
QEMU has no `raspi zero2w` machine. Check with `qemu-system-aarch64 -M help`.
- `raspi3b`: BCM2837 (Cortex-A53 x4). Closest match to the Zero 2 W's BCM2710A1 (same peripheral base 0x3F000000). Use this. Older QEMU (before 6.x) only lists `raspi3`.
- `raspi4b` (QEMU 9.0+): different SoC and peripheral base, not suitable.
- Newer QEMU also has `raspi0`/`raspi1ap`/`raspi2b` for older chips, not relevant here.

Limits: QEMU's model has UART0 (PL011), mini UART, GPIO, mailbox, and an SDHOST/EMMC device. Not all of them are complete, and RAM is 1 GiB (the Zero 2 W has 512 MB). The GPU firmware boot is skipped, so the kernel is loaded at 0x80000 directly. `-kernel` with a raw image works. `-sd sdcard.img` attaches an SD image (size must be a power of two).

Run: `make run`. GDB: `make debug` (QEMU `-s -S`, then `target remote :1234`).

## Real hardware
- UART: USB-serial adapter on GPIO14 (TXD, pin 8), GPIO15 (RXD, pin 10), GND (pin 6), 115200 8N1. `config.txt` uses `dtoverlay=disable-bt` so PL011 owns these pins. Alternatively use the mini UART (`0x3F215000`), whose baud rate depends on the core clock.
- JTAG: ARM JTAG is available on GPIO22-27 via `enable_jtag_gpio=1` in config.txt (ALT4 on GPIO22-27). Use OpenOCD with a Cortex-A53 target config and a JTAG adapter (e.g. FT2232H). Pins on the Zero 2 W are test pads or need soldering.

## SD card boot files (FAT32 boot partition)
`bootcode.bin`, `start.elf`, `fixup.dat` (from the [raspberrypi/firmware](https://github.com/raspberrypi/firmware/tree/master/boot) repo), plus `config.txt` (see `boot/config.txt`) and `kernel8.img` (from `make`). The `.dtb` file is optional with `disable_commandline_tags=1` but the firmware still loads `bcm2710-rpi-zero-2-w.dtb` if present.

## Build hosts
The project builds on Linux (cloud instance) or on an Apple Silicon Mac.
- macOS (M2, unverified, not tested on a Mac): `brew install qemu llvm lld`. Clang and `ld.lld` build AArch64 targets, so no GCC is needed. Homebrew's `llvm` and `lld` are keg-only. The Makefile adds `$(brew --prefix llvm)/bin` and `$(brew --prefix lld)/bin` to PATH when `brew` is available. If the build still cannot find them, run `export PATH="$(brew --prefix llvm)/bin:$(brew --prefix lld)/bin:$PATH"`. If your llvm bundles `ld.lld` or `llvm-objcopy` elsewhere, check with `which ld.lld llvm-objcopy`.
- macOS optional GNU toolchain (unverified): an `aarch64-elf` GCC from a tap, for example `brew install --cask gcc-aarch64-embedded`. The cask name may differ. Do not use `gcc-arm-embedded`, which is the 32-bit ARM toolchain. The Makefile looks for `aarch64-none-elf-gcc`, so with `aarch64-elf-*` tools pass `CC=aarch64-elf-gcc LD=aarch64-elf-ld OBJCOPY=aarch64-elf-objcopy`.
- macOS gdb (unverified): `brew install aarch64-elf-gdb`, used in place of `gdb-multiarch` (edit `scripts/debug-gdb.sh`).
- QEMU's raspi machines run under TCG emulation on both hosts. Apple's hypervisor acceleration does not apply to them.
- Linux: `apt install qemu-system-arm gdb-multiarch clang lld llvm`.

## Self-test and the corrected snippet
`make test` (`tests/run-selftest.sh`) runs the kernel under QEMU raspi3b with the serial port captured to a file, waits up to 20 s for `SELFTEST PASS` or `SELFTEST FAIL`, then stops QEMU. QEMU starts at EL2, so `boot.S` drops to EL1 and enables NEON through `CPACR_EL1`.

The original kernel snippet had bugs that were not copied:
- `vzr` is not a register. Zero a vector with `movi v0.16b, #0`.
- `cmgt v3, vzr, v2` is replaced by `cmlt v.16b, v.16b, #0` and `cmgt v.16b, v.16b, #0`.
- `sadalp v0.4s, v6.16b` is invalid: a `.16b` source needs an `.8h` destination, and an `.8h` source needs `.4s`. The kernel uses `saddlp` to `.8h`, then `sadalp` to `.4s`.
- `saddw`/`ssubw` operand shapes did not match (`saddw v.8h, v.8h, v.8b` is the valid form).
- `arm_control=0x200` is not used with `arm_64bit=1`.

The MMU and caches are enabled by `mmu_init` (identity map, Normal cacheable RAM, Device peripherals). QEMU does not model cache timing, so it cannot show the speedup. Optional check on real hardware: print `SCTLR_EL1` over the UART early in `main` and confirm bits M (0), C (2) and I (12) are 1 and A (1) is 0 (expect `0x30d01805`). MMU and cache setup is verified on a real Zero 2 W (2026-11-28). An exception prints `EXCEPTION esr= far= elr=` over the UART from `vectors.S`.
