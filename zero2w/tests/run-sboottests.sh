#!/bin/sh
# Serial boot stub (src/sboot.S) under QEMU raspi3b: make test-sboot.
# A = card kernel (-DSERIAL_BOOT), B = kernel sent over the UART (-DSERIAL_BOOT -DKERNEL_TAG_B).
# Cases: nothing sent (A continues), B sent (B boots, starts cores 1-3, finds the model), bad CRC
# and truncated transfer (both reset the board, which listens again). The four cases run in
# parallel; each is a separate QEMU.
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
make BUILD=build/sb-a EXTRA_CFLAGS="-DSERIAL_BOOT" >/dev/null || exit 1
make BUILD=build/sb-b EXTRA_CFLAGS="-DSERIAL_BOOT -DKERNEL_TAG_B" >/dev/null || exit 1
A=build/sb-a/kernel8.img
B=build/sb-b/kernel8.img
M=build/llmtest/tiny-base.bin
[ -f "$M" ] || M=""
T=build/sboottest
mkdir -p $T
rc=0
python3 tools/sboot_qemu_test.py none $A - > $T/none.txt 2>&1 &
python3 tools/sboot_qemu_test.py send $A $B $M > $T/send.txt 2>&1 &
python3 tools/sboot_qemu_test.py badcrc $A $B > $T/badcrc.txt 2>&1 &
python3 tools/sboot_qemu_test.py truncated $A $B > $T/truncated.txt 2>&1 &
wait
for c in none send badcrc truncated; do cat $T/$c.txt; done
cat $T/*.txt | grep -q '^FAIL' && rc=1
[ -n "$M" ] || echo "note: $M not found (run make test-llm once), send case ran without a model"
exit $rc
