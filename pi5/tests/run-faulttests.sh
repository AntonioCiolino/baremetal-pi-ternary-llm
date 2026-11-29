#!/bin/sh
# Builds one kernel per forbidden access (src/faulttest.S), runs it under QEMU (raspi3b, or virt with PLATFORM=virt) and
# checks the exception syndrome and fault address. Also checks that GPU_MEM_MB in
# src/platform.inc matches gpu_mem in boot/config.txt. Exits 0 only if every case behaves.
cd "$(dirname "$0")/.." || exit 1
. tests/platform.sh || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
# ESR: EC 0x25 data abort same EL, 0x21 instruction abort same EL; low bits = fault status
# (0x0f permission level 3, 0x07 translation level 3, 0x04 translation level 0). WnR (bit 6)
# is set for writes. Expected FAR is a symbol address, a prefix, or a literal.
run_case() { # n name esr far-pattern [core]
    n=$1; name=$2; want_esr=$3; want_far=$4; want_core=$5
    dir=$BD/ft-$n
    make BUILD=$dir EXTRA_CFLAGS="-DFAULT_TEST=$n" >/dev/null 2>&1 || { fail "$name: build"; return; }
    out=$(mktemp)
    qemu-system-aarch64 $QEMU_MACHINE -kernel $dir/kernel8.$KEXT -serial "file:$out" \
        -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt 100 ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" && break
        sleep 0.1
        i=$((i + 1))
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    line=$(grep -a 'EXCEPTION' "$out" | tr -d '\r')
    rm -f "$out"
    case $want_far in
        sym:*) sym=${want_far#sym:}
               want_far=$(llvm-nm $dir/kernel8.elf | awk -v s="$sym" '$3==s {printf "%016s", $1}' | tr ' ' 0) ;;
    esac
    case "$line" in
        "EXCEPTION esr=$want_esr far=$want_far"*" core=${want_core:-0}") echo "PASS $name: $line" ;;
        *) fail "$name: want esr=$want_esr far=$want_far, got '${line:-no exception}'" ;;
    esac
}
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
run_case 1 write_text      9600004f sym:fault_test
run_case 2 write_rodata    9600004f sym:ro_word
run_case 3 exec_data       8600000f sym:data_code
hex16() { printf '%016x' "$1"; }
# The first stack guard page sits in the kernel's 2 MB block above RAM_BASE + 0x200000.
STK=$(hex16 $((RAM_BASE + 0x200000)) | cut -c1-11)
# Reading RAM_END: translation fault level 2 (0x06) inside the first GB L2 table (Zero 2 W), level 1 (0x05) when
# RAM_END is a GB boundary with no L1 entry (Pi 5 code).
if [ $((RAM_END & 0x3FFFFFFF)) -eq 0 ]; then GAP=96000005; else GAP=96000006; fi
run_case 4 exec_heap       8600000e $(hex16 $((RAM_END - 0x1000000)))
run_case 5 stack_overflow  96000047 $STK
run_case 6 null_read       96000007 $(hex16 $RAM_BASE)
run_case 7 unmapped_gap    $GAP $(hex16 $RAM_END)
run_case 8 write_model     9600004e $(hex16 $MODEL_BASE)
run_case 9 core1_stack_overflow 96000047 $STK 1
run_case 10 core3_null_read 96000007 $(hex16 $RAM_BASE) 3
if [ "$PLATFORM" = zero2w ]; then
    gpu=$(sed -n 's/^\.equ GPU_MEM_MB, *\([0-9][0-9]*\).*/\1/p' src/platform.inc)
    cfg=$(sed -n 's/^gpu_mem=\([0-9]*\).*/\1/p' boot/config.txt)
    if [ -n "$gpu" ] && [ "$gpu" = "$cfg" ]; then echo "PASS gpu_mem $cfg MB matches RAM_END"
    else fail "GPU_MEM_MB in platform.inc ('$gpu') != gpu_mem in config.txt ('$cfg')"; fi
fi
exit $rc
