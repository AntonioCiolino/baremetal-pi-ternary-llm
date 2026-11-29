#!/bin/sh
# Start QEMU halted with a gdb stub on :1234, then attach gdb-multiarch.
cd "$(dirname "$0")/.." || exit 1
qemu-system-aarch64 -M raspi3b -kernel build/kernel8.img -serial stdio -display none -s -S &
QPID=$!
trap 'kill $QPID 2>/dev/null' EXIT
gdb-multiarch build/kernel8.elf -ex 'set architecture aarch64' -ex 'target remote :1234'
