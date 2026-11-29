#!/bin/sh
# Run kernel in QEMU's raspi3b (BCM2837, closest to Zero 2 W's BCM2710A1).
# Serial goes to the terminal. Pass extra args (e.g. -s -S for gdb) through.
cd "$(dirname "$0")/.." || exit 1
exec qemu-system-aarch64 -M raspi3b -kernel build/kernel8.img -serial stdio -display none "$@"
