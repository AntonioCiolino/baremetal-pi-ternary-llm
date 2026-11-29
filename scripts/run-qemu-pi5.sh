#!/bin/sh
# Run the Pi 5 code on QEMU virt (cortex-a76, 4 cores, starts at EL2). QEMU has no raspi5 machine,
# so this is an emulation of the CPU and the PL011 only, not of the board. Serial on stdio
# (quit with Ctrl-A then X).
#   scripts/run-qemu-pi5.sh [MODEL.bin] [extra qemu args]
# The model file is loaded at MODEL_BASE (src/platform.inc, 0x40800000 on virt), like the
# firmware's initramfs line does on the Pi.
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
export PLATFORM=virt
. tests/platform.sh || exit 1
make >/dev/null || exit 1
DEV=""
if [ -n "$1" ] && [ -f "$1" ]; then
    DEV="-device loader,file=$1,addr=$MODEL_BASE,force-raw=on"
    shift
fi
# shellcheck disable=SC2086
exec qemu-system-aarch64 $QEMU_MACHINE -kernel $BD/kernel8.elf $DEV \
    -serial mon:stdio -display none -monitor none "$@"
