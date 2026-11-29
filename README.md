# Bare-metal LLMs on Raspberry Pi boards

Small kernels in AArch64 assembly that boot a Raspberry Pi straight from the SD card and run a
language model on the serial console. There is no operating system, no C and no libc. The Pi's
firmware loads the kernel and a model file; the kernel runs a self-test and then answers prompts
typed over the UART.

Each board has its own directory with its own code, tests, scripts and documentation. They share
no files, so work on one board cannot change the other.

| Directory | Board | Models | Status |
|---|---|---|---|
| [`zero2w/`](zero2w/README.md) | Raspberry Pi Zero 2 W (4x Cortex-A53, 512 MB) | ternary (1.58-bit): Falcon-E-1B-Instruct, bitnet_b1_58-large, TriLM 560M / 830M | runs on real hardware: Falcon 1.1 tok/s, bitnet 2.4 tok/s |
| [`pi5/`](pi5/README.md) | Raspberry Pi 5, 8 GB (4x Cortex-A76) | ternary plus conventional int8 models (TinyLlama-1.1B-Chat, Falcon-E-3B-Instruct) | tested under QEMU `virt` only; not yet run on a Pi 5 |

Deployment is by SD card for both boards: `zero2w/scripts/prep-sd.sh` (or `prep-sd-multi.sh` for
one partition per model and `/model`), and `pi5/scripts/prep-sd-pi5.sh`. Each script builds its
own board's kernel. Model files are not in git.

To build or test, work inside one directory, for example `cd zero2w && ./build.sh test`.

`pi5/` was split off the merged tree and still contains the Zero 2 W platform code it was built
from (`PLATFORM=zero2w` in its Makefile). That copy is not used to make Zero 2 W cards; the
Zero 2 W lives in `zero2w/`.
