# Pi Zero 2 W bare-metal

Bare-metal AArch64 assembly for the Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53). Goals: SD card access, standard I/O (UART), and eventually an LLM running in assembly.

## Layout
- `src/` assembly sources (`boot.S`: parks cores 1-3, sets stack, clears .bss, prints over PL011)
- `linker/link.ld` linker script, load address 0x80000
- `boot/config.txt` Pi boot partition config
- `scripts/` `run-qemu.sh`, `debug-gdb.sh`
- `docs/debugging.md` emulation, debug, and SD boot notes
- `build/` outputs (`kernel8.img`, ignored by git)

## Build and run
`make` builds `build/kernel8.img` (aarch64-none-elf-gcc if present, else clang + ld.lld). `make run` and `make debug` need QEMU and gdb-multiarch, see `docs/debugging.md`.
