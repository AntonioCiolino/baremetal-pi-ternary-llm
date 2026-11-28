#!/bin/sh
# Checks model file detection in both delivery modes under QEMU raspi3b.
#   file mode:   QEMU's loader device puts the file at MODEL_BASE like the firmware does
#   linked mode: the file is .incbin'd into the kernel
# Cases: valid header, bad magic, bad size, bad version, no file. Exits 0 only if every
# case prints the right MODEL line.
cd "$(dirname "$0")/.." || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
T=build/modeltest
mkdir -p "$T"
python3 - "$T" <<'PY'
import struct, sys
d = sys.argv[1]
good = b"TERNLLM\0" + struct.pack("<IIQ", 1, 64, 4096) + bytes(40)
good += bytes(4096 - len(good))
open(d + "/good.bin", "wb").write(good)
open(d + "/badmagic.bin", "wb").write(b"NOTAMODL" + good[8:])
open(d + "/badsize.bin", "wb").write(good[:16] + struct.pack("<Q", 8) + good[24:])
open(d + "/badversion.bin", "wb").write(good[:8] + struct.pack("<I", 7) + good[12:])
PY
run_qemu() { # kernel [extra qemu args...] -> prints the MODEL line
    k=$1; shift
    out=$(mktemp)
    qemu-system-aarch64 -M raspi3b -kernel "$k" "$@" -serial "file:$out" \
        -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt 100 ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" && break
        sleep 0.1
        i=$((i + 1))
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    grep -a '^MODEL' "$out" | tr -d '\r'
    rm -f "$out"
}
expect() { # name want got
    case "$3" in "$2"*) echo "PASS $1: $3" ;; *) fail "$1: want '$2', got '${3:-nothing}'" ;; esac
}
make BUILD=$T/file >/dev/null 2>&1 || fail "file-mode build"
K=$T/file/kernel8.img
loader() { echo "-device loader,file=$T/$1,addr=0x00800000,force-raw=on"; }
expect file_none     "MODEL none"                     "$(run_qemu $K)"
expect file_good     "MODEL ok size=0000000000001000" "$(run_qemu $K $(loader good.bin))"
expect file_badmagic "MODEL invalid"                  "$(run_qemu $K $(loader badmagic.bin))"
expect file_badsize  "MODEL invalid"                  "$(run_qemu $K $(loader badsize.bin))"
expect file_badver   "MODEL invalid"                  "$(run_qemu $K $(loader badversion.bin))"
for f in good badmagic; do
    make BUILD=$T/linked-$f EXTRA_CFLAGS="-DMODEL_LINKED -DMODEL_FILE=\\\"$T/$f.bin\\\"" >/dev/null 2>&1 \
        || fail "linked-$f build"
done
expect linked_good     "MODEL ok size=0000000000001000" "$(run_qemu $T/linked-good/kernel8.img)"
expect linked_badmagic "MODEL invalid"                  "$(run_qemu $T/linked-badmagic/kernel8.img)"
exit $rc
