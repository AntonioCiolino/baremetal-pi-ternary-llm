#!/bin/sh
# USB CDC-ACM console, hardware independent part: make test-usb.
#  1. default build: tools/usb_desc_check.py validates the descriptors in the image, then the
#     QEMU self-test must print SELFTEST PASS with the usb_* PASS lines and no FAIL;
#  2. mutants (-DUSB_MUTATE=1 wrong wTotalLength, =2 wrong union slave), each in its own BUILD
#     dir: the checker must fail and the QEMU self-test must print SELFTEST FAIL and FAIL usb_.
#  3. tools/usb_regcheck.py: the DWC_ .equ lines in src/usbcdc.S against an independent table.
# QEMU raspi3b has no DWC2 device mode, so the register driver runs on hardware only.
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
T=build/usbtest
mkdir -p $T
rc=0
fail() { echo "FAIL usb-test: $*"; rc=1; }

# run_qemu IMAGE OUTFILE: boot the image, wait up to 20 s for the verdict
run_qemu() {
    qemu-system-aarch64 -M raspi3b -kernel "$1" -serial "file:$2" -display none -monitor none \
        >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt 200 ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$2" && break
        sleep 0.1
        i=$((i + 1))
    done
    kill "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
}

make >/dev/null || exit 1
python3 tools/usb_regcheck.py src/usbcdc.S || fail "register constants differ from the DWC2 table"
python3 tools/usb_desc_check.py build || fail "descriptor check on the default build"
: > $T/default.txt
run_qemu build/kernel8.img $T/default.txt
n=$(grep -ac '^PASS usb_' $T/default.txt)
grep -aq 'SELFTEST PASS' $T/default.txt || fail "default build: no SELFTEST PASS"
grep -aq 'FAIL' $T/default.txt && fail "default build: FAIL in the self-test output"
[ "$n" -ge 100 ] || fail "default build: only $n usb PASS lines"
echo "default build: $n usb PASS lines"

for m in 1 2; do
    d=build/usb-mut$m
    make BUILD=$d EXTRA_CFLAGS="-DUSB_MUTATE=$m" >/dev/null || exit 1
    if python3 tools/usb_desc_check.py $d >$T/mut$m.check 2>&1; then
        fail "mutant $m: usb_desc_check.py did not detect it"
    else
        echo "mutant $m: descriptor checker detected it ($(head -1 $T/mut$m.check | cut -c1-80))"
    fi
    : > $T/mut$m.txt
    run_qemu $d/kernel8.img $T/mut$m.txt
    if grep -aq 'SELFTEST FAIL' $T/mut$m.txt && grep -aq '^FAIL usb_' $T/mut$m.txt; then
        echo "mutant $m: self-test detected it ($(grep -a '^FAIL usb_' $T/mut$m.txt | head -1 | cut -c1-60))"
    else
        fail "mutant $m: self-test did not fail on a usb_ case"
    fi
done
[ $rc -eq 0 ] && echo "USB TESTS PASS"
exit $rc
