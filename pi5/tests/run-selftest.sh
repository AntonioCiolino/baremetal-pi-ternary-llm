#!/bin/sh
# Build the kernel and run the ternary self-test under QEMU (raspi3b, or virt with PLATFORM=virt).
# Exits 0 only if the serial output has "SELFTEST PASS" and no "FAIL".
cd "$(dirname "$0")/.." || exit 1
. tests/platform.sh || exit 1
make >/dev/null || exit 1
out=$(mktemp) || exit 1
qemu-system-aarch64 $QEMU_MACHINE -kernel $BD/kernel8.$KEXT -serial "file:$out" \
    -display none -monitor none >/dev/null 2>&1 &
pid=$!
i=0
# Poll up to 20 s for the final verdict, then stop QEMU.
while [ "$i" -lt 200 ]; do
    grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" && break
    sleep 0.1
    i=$((i + 1))
done
kill "$pid" 2>/dev/null
wait "$pid" 2>/dev/null
cat "$out"
if grep -aq 'SELFTEST PASS' "$out" && ! grep -aq 'FAIL' "$out" && grep -aq 'SMP cores=4' "$out"; then
    rc=0
else
    echo "selftest did not pass" >&2
    rc=1
fi
rm -f "$out"
exit $rc
