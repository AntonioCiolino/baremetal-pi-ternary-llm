#!/bin/sh
# Header UART (src/hdruart.S, console fan-out in src/boot.S) on QEMU virt. The header console is
# QEMU's second PL011 (-DHDR_TEST); the RP1 itself cannot be emulated, see docs/hardware-bringup-pi5.md.
#   H1  two serials: banner, the HDR line and SELFTEST PASS on both, identical output (fan-out)
#   H2  failure paths: RP1 read aborts (-DHDR_TEST_BAD, a real translation fault the vector stub must
#       recover from), chip id 0 (-DHDR_TEST_ZERO), PCIe link down (-DHDR_TEST_DOWN), no second
#       serial at all; the boot must always reach SELFTEST PASS without EXCEPTION
#   H3  tools/hdr_test.py: input from either console, output on both (tiny model, chat kernel)
#   H4  a real fault (null read) is reported unchanged on both consoles with the probe stubs built in
#       (tests/run-faulttests.sh runs the same case; here it is asserted with two serials)
#   H6  tools/pi5_client.py chat over the second console (TCP), default port order usbmodem before usbserial
#   H5  host check of the register sequence (tests/hdr_regcheck.py) against the pi5 build
#   H7  header TX that never drains (-DHDR_TEST_STUCK): the timeout warning appears on the debug UART,
#       the kernel carries on to SELFTEST PASS
#   M1-M6 mutations (-DHDR_MUTATE=n) must each be detected
# Exits 0 only if every case behaves.
cd "$(dirname "$0")/.." || exit 1
. tests/platform.sh || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
T=$BD/hdrtest
mkdir -p "$T"
bld() { # name flags... -> $T/name/kernel8.elf
    n=$1; shift
    make PLATFORM=$PLATFORM BUILD="$T/$n" EXTRA_CFLAGS="$*" >"$T/build-$n.log" 2>&1 || { fail "build $n (see $T/build-$n.log)"; return 1; }
}
# run_ser name nserial until-pattern [secs]: boots $T/name/kernel8.elf, serial n -> $T/name.A, .B
run_ser() {
    n=$1; ns=$2; pat=$3; secs=${4:-20}
    rm -f "$T/$n.A" "$T/$n.B"
    ser="-serial file:$T/$n.A"
    [ "$ns" = 2 ] && ser="$ser -serial file:$T/$n.B"
    # shellcheck disable=SC2086
    qemu-system-aarch64 $QEMU_MACHINE -kernel "$T/$n/kernel8.$KEXT" $ser -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt $((secs * 10)) ]; do
        grep -aqE "$pat" "$T/$n.A" 2>/dev/null && break
        sleep 0.1; i=$((i + 1))
    done
    sleep 0.5
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
upto() { sed '/SELFTEST \(PASS\|FAIL\)/q' "$1" | tr -d '\r'; }   # output up to the verdict line
VERD='SELFTEST (PASS|FAIL)|EXCEPTION'
# Parallel builds of the kernels used below.
for spec in h1:-DHDR_TEST h2bad:-DHDR_TEST_BAD h2zero:-DHDR_TEST_ZERO h2down:-DHDR_TEST_DOWN \
            h4:"-DHDR_TEST -DFAULT_TEST=6" h3:"-DNO_SELFTEST -DCHAT_TRACE -DHDR_TEST" \
            m1:-DHDR_MUTATE=1 m2:"-DHDR_TEST -DHDR_MUTATE=2" m3:"-DNO_SELFTEST -DCHAT_TRACE -DHDR_TEST -DHDR_MUTATE=3" \
            m5:"-DHDR_TEST_BAD -DHDR_MUTATE=5" h7:"-DHDR_TEST -DHDR_TEST_STUCK" \
            m6:"-DHDR_TEST -DHDR_TEST_STUCK -DHDR_MUTATE=6"; do
    # shellcheck disable=SC2046
    bld "${spec%%:*}" ${spec#*:} &
done
wait
for n in h1 h2bad h2zero h2down h4 h3 m1 m2 m3 m5 h7 m6; do [ -f "$T/$n/kernel8.$KEXT" ] || { echo "missing build $n" >&2; exit 1; }; done

# H1: fan-out with a second serial.
run_ser h1 2 "$VERD"
a=$(upto "$T/h1.A"); b=$(upto "$T/h1.B")
if echo "$a" | grep -q '^Hello from bare-metal Pi 5' && echo "$a" | grep -q '^HDR: RP1 chip_id=0x00000011 uart clk=50000000Hz 115200 8N1 ok' \
    && echo "$a" | grep -q '^SELFTEST PASS' && [ "$a" = "$b" ]; then
    echo "PASS H1 two consoles: banner, HDR line and $(echo "$a" | grep -c '^PASS') self-test PASS lines identical on both"
else
    fail "H1 fan-out: UART A and B differ or lack the banner / HDR line / SELFTEST PASS"; echo "--A"; echo "$a" | head -8; echo "--B"; echo "$b" | head -8
fi
# H2: failure paths. The boot must reach SELFTEST PASS and never print EXCEPTION.
h2() { # name serials expected-A-regex B-regex(or "-" for none) label
    n=$1; ns=$2
    run_ser "$n" "$ns" "$VERD"
    a=$(upto "$T/$n.A")
    ok=1
    echo "$a" | grep -q '^SELFTEST PASS' || ok=0
    echo "$a" | grep -q 'EXCEPTION' && ok=0
    echo "$a" | grep -qE "$3" || ok=0
    if [ "$ns" = 2 ]; then
        b=$(upto "$T/$n.B")
        case "$4" in
            -)   [ -z "$(tr -d '\r\n' <"$T/$n.B")" ] || ok=0 ;;
            same) [ "$a" = "$b" ] || ok=0 ;;
        esac
    fi
    if [ $ok = 1 ]; then echo "PASS H2 $5"; else fail "H2 $5"; echo "$a" | head -6; fi
}
h2 h2bad 1 '^HDR: RP1 not usable \(chip_id=0x00000000 or access aborted; step=[0-9]+ pid0=0x[0-9a-f]{8}\); header UART off' - "RP1 read aborts (caught translation fault), one serial: warning, kernel carries on"
h2 h2bad 2 '^HDR: RP1 not usable' - "RP1 read aborts, two serials: warning on the debug UART only, header console stays silent"
h2 h2zero 2 '^HDR: RP1 chip_id=0x00000000 looks wrong but the UART answers; header UART on' same "chip id 0 but the UART answers: header console on, warning on both"
h2 h2down 2 '^HDR: RP1 link down \(pcie status=0x00000011\); header UART off. config.txt needs pciex4_reset=0' - "PCIe link down: RP1 untouched, warning on the debug UART only"
# H2 (no second serial with the test double enabled): QEMU virt returns 0 for the unassigned UART address (no abort), so
# the chip id check reads 0, the UART PeriphID check fails and the header stays off. Either outcome is fine here
# as long as the boot completes, so the pattern accepts the skip line or the ok line.
h2 h1 1 '^HDR: RP1 (not usable|chip_id)' - "header test double without a second serial: boot completes (no hang, no EXCEPTION)"
# H7: header TX that never drains: warning on the debug UART, boot completes.
run_ser h7 2 "$VERD"
a=$(upto "$T/h7.A")
if echo "$a" | grep -q '^HDR: header UART transmit timed out; header UART off' && echo "$a" | grep -q '^SELFTEST PASS' && ! echo "$a" | grep -q EXCEPTION; then
    echo "PASS H7 header TX timeout: warning on the debug UART, console off, boot completes"
else
    fail "H7 header TX timeout warning"; echo "$a" | head -8
fi
# H3: input from either console.
mkdir -p "$T/model"
"$PY" tools/gen_tiny_model.py --all "$T/model" >/dev/null 2>&1 || fail "gen_tiny_model.py"
if "$PY" tools/hdr_test.py "$T/model/tiny-base.bin" "$T/h3/kernel8.$KEXT" >"$T/h3.txt" 2>&1; then
    echo "PASS H3 input from either console, output on both (tiny model prompt loop)"
else
    cat "$T/h3.txt"; fail "H3 console fan-in"
fi
# H6: tools/pi5_client.py over the header console (UART 1 on a TCP port), and its default port order.
if "$PY" tools/hdr_test.py --client "$T/model/tiny-base.bin" "$T/h3/kernel8.$KEXT" >"$T/h6.txt" 2>&1 \
    && "$PY" tools/hdr_test.py --port-order >>"$T/h6.txt" 2>&1; then
    grep '^PASS' "$T/h6.txt" | sed 's/^PASS/PASS H6/'
else
    cat "$T/h6.txt"; fail "H6 pi5_client over the header console"
fi
# H4: a null read faults; the handler's report must be unchanged and appear on both consoles.
run_ser h4 2 "$VERD"
la=$(grep -a EXCEPTION "$T/h4.A" | tr -d '\r'); lb=$(grep -a EXCEPTION "$T/h4.B" | tr -d '\r')
want="EXCEPTION esr=96000007 far=$(printf '%016x' "$RAM_BASE") "
case "$la" in "$want"*" core=0") [ "$la" = "$lb" ] && echo "PASS H4 null read: EXCEPTION report unchanged and identical on both consoles" || fail "H4 consoles differ: '$la' / '$lb'" ;;
    *) fail "H4 want '$want...', got '$la'" ;;
esac
# H5: register sequence of the Pi 5 build against the documented values.
make PLATFORM=pi5 BUILD="$T/pi5" EXTRA_CFLAGS="" >"$T/build-pi5.log" 2>&1 || fail "build pi5"
python3 tests/hdr_regcheck.py "$T/pi5/kernel8.elf" || fail "H5 register sequence"
# Mutations.
run_ser m1 1 "$VERD"
if grep -aq '^FAIL hdr_baud' "$T/m1.A" && ! grep -aq 'SELFTEST PASS' "$T/m1.A"; then echo "PASS M1 HDR_MUTATE=1 (no FBRD rounding) detected by the self-test"; else fail "M1 not detected"; fi
run_ser m2 2 "$VERD"
a=$(upto "$T/m2.A"); b=$(upto "$T/m2.B")
if [ "$a" != "$b" ]; then echo "PASS M2 HDR_MUTATE=2 (header output dropped) detected: consoles differ"; else fail "M2 not detected"; fi
if "$PY" tools/hdr_test.py "$T/model/tiny-base.bin" "$T/m3/kernel8.$KEXT" --timeout 10 >"$T/m3.txt" 2>&1; then
    fail "M3 not detected (input on the header console was answered)"
else
    echo "PASS M3 HDR_MUTATE=3 (header input ignored) detected by the console test"
fi
make PLATFORM=pi5 BUILD="$T/pi5m4" EXTRA_CFLAGS="-DHDR_MUTATE=4" >"$T/build-pi5m4.log" 2>&1 || fail "build pi5m4"
if python3 tests/hdr_regcheck.py "$T/pi5m4/kernel8.elf" >/dev/null; then fail "M4 not detected"; else echo "PASS M4 HDR_MUTATE=4 (GPIO14 function 5) detected by the register check"; fi
run_ser m5 1 "$VERD"
if grep -aq '^EXCEPTION' "$T/m5.A"; then echo "PASS M5 HDR_MUTATE=5 (abort stub never matches) detected: H2 really exercises the recovery"; else fail "M5 not detected"; fi
run_ser m6 2 "$VERD"
if ! grep -aq 'transmit timed out' "$T/m6.A" && grep -aq 'SELFTEST PASS' "$T/m6.A"; then echo "PASS M6 HDR_MUTATE=6 (no timeout warning) detected by H7"; else fail "M6 not detected"; fi
exit $rc
