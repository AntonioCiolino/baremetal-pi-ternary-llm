#!/bin/sh
# Interactive chat with a packed model on the emulated Pi (QEMU raspi3b, or QEMU virt with PLATFORM=virt). Type a line, press
# Enter, read the reply. The kernel runs its self-test first, then prints "ctx=0/2048" and "> ".
#   scripts/run-chat.sh [MODEL.bin]       default: bitnet_b1_58-large on FastDisk
# Continuation models (bitnet, TriLM; the default): replies stop after the first sentence or at a
# newline, repetition penalty 1.1. Instruct models (e.g. Falcon-E-1B-Instruct.bin): the line is
# wrapped in the model's chat template and the reply runs until <|im_end|> (up to 256 tokens),
# same penalty. Context persists across turns; type /clear to empty it. Quit with Ctrl-A then X. QEMU loads the file at 0x00800000 like the Pi firmware would
# (initramfs model.bin 0x00800000). Speed is emulation speed, not the Pi's.
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
MODEL=${1:-/Volumes/FastDisk/ai/bitnet-baremetal/bitnet_b1_58-large.bin}
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }
. tests/platform.sh || exit 1          # PLATFORM=virt runs the Pi 5 code on QEMU virt
rm -rf $BD/run-chat && make BUILD=$BD/run-chat >/dev/null || exit 1
# shellcheck disable=SC2086
exec qemu-system-aarch64 $QEMU_MACHINE -kernel $BD/run-chat/kernel8.$KEXT \
    -device "loader,file=$MODEL,addr=$MODEL_BASE,force-raw=on" \
    -serial mon:stdio -display none -monitor none
