#!/bin/sh
# Checks model file detection in both delivery modes under QEMU raspi3b.
#   file mode:   QEMU's loader device puts the file at MODEL_BASE like the firmware does
#   linked mode: the file is .incbin'd into the kernel
# Cases: valid v2 files (four tiny variants from tools/gen_tiny_model.py, checking the
# "MODEL cfg" line and "MODEL unload ok"), bad magic, bad size, bad version, bad table
# offset, bad tensor offset/type, zero n_heads/n_layers, n_kv_heads not dividing n_heads,
# no file; linked mode for good, badmagic and bad tensor offset. Exits 0 only if every case
# prints the right MODEL lines.
cd "$(dirname "$0")/.." || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
# gen_tiny_model.py needs numpy; use the FastDisk venv if it exists.
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
T=build/modeltest
mkdir -p "$T"
"$PY" tools/gen_tiny_model.py --all "$T" || fail "gen_tiny_model.py"
python3 - "$T" <<'PY'
import struct, sys
d = sys.argv[1]
good = open(d + "/tiny-base.bin", "rb").read()
total = len(good)
def put(name, data): open(d + "/" + name, "wb").write(data)
def patch(off, fmt, *v):
    b = bytearray(good); struct.pack_into(fmt, b, off, *v); return bytes(b)
table = struct.unpack_from("<Q", good, 104)[0]
put("badmagic.bin", b"NOTAMODL" + good[8:])
put("badsize.bin", patch(16, "<Q", 8))
put("badsize3.bin", patch(16, "<Q", total - 1))           # not a multiple of 64
put("badversion.bin", patch(8, "<I", 1))
put("badhdrsize.bin", patch(12, "<I", 64))
put("badtableoff.bin", patch(104, "<Q", total))           # table beyond the file
put("badtensoroff.bin", patch(table + 16, "<Q", total))   # first tensor offset beyond the file
put("badtensoralign.bin", patch(table + 16, "<Q", 0x1001))
put("badtensortype.bin", patch(table + 4, "<I", 9))
put("zeroheads.bin", patch(36, "<I", 0))
put("zerolayers.bin", patch(24, "<I", 0))
put("badkv.bin", patch(40, "<I", 3))                      # 4 heads % 3 kv heads != 0
put("oddhead.bin", patch(44, "<I", 15))
put("nohead.bin", patch(64, "<I", 6))                  # untied flag but no output tensor
put("zerotensors.bin", patch(80, "<I", 0))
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
expect() { # name want(fixed string, one output line) got
    if printf '%s\n' "$3" | grep -qxF -- "$2"; then echo "PASS $1: $2"; else fail "$1: want '$2', got '${3:-nothing}'"; fi
}
expect_prefix() { # name want-prefix got
    if printf '%s\n' "$3" | grep -qF -- "$2"; then echo "PASS $1: $2"; else fail "$1: want '$2', got '${3:-nothing}'"; fi
}
expect_invalid() { # name got
    case "$2" in *"MODEL ok"*) fail "$1: accepted an invalid file: $2" ;; *) expect "$1" "MODEL invalid" "$2" ;; esac
}
make BUILD=$T/file >/dev/null 2>&1 || fail "file-mode build"
K=$T/file/kernel8.img
loader() { echo "-device loader,file=$T/$1,addr=0x00800000,force-raw=on"; }
size_of() { printf 'MODEL ok size=%016x' "$(wc -c < "$T/$1" | tr -d ' ')"; }
expect file_none "MODEL none" "$(run_qemu $K)"
CFG='MODEL cfg L=2 H=64 F=128 NH=4 NKV=4 HD=16 V=300 CTX=128 THETA=0x461c4000 EPS=0x3727c5ac'
for v in base gqa untied nosubln; do
    out=$(run_qemu $K $(loader tiny-$v.bin))
    expect "file_$v" "$(size_of tiny-$v.bin)" "$out"
    expect "unload_$v" "MODEL unload ok" "$out"
    case $v in
    base)    want="$CFG FL=7 AB=8 ACT=0 TOK=0 NT=24 BOS=1 EOS=2" ;;
    gqa)     want="MODEL cfg L=2 H=64 F=128 NH=4 NKV=2 HD=16 V=300 CTX=128 THETA=0x461c4000 EPS=0x3727c5ac FL=7 AB=8 ACT=0 TOK=0 NT=24 BOS=1 EOS=2" ;;
    untied)  want="$CFG FL=6 AB=8 ACT=0 TOK=0 NT=25 BOS=1 EOS=2" ;;
    nosubln) want="$CFG FL=5 AB=0 ACT=0 TOK=1 NT=20 BOS=-1 EOS=2" ;;
    esac
    expect "cfg_$v" "$want" "$out"
done
for f in badmagic badsize badsize3 badversion badhdrsize badtableoff badtensoroff \
         badtensoralign badtensortype zeroheads zerolayers badkv oddhead zerotensors; do
    expect_invalid "file_$f" "$(run_qemu $K $(loader $f.bin))"
done
expect file_nohead_loadfail "MODEL load FAIL" "$(run_qemu $K $(loader nohead.bin))"
for f in tiny-base badmagic badtensoroff; do
    make BUILD=$T/linked-$f EXTRA_CFLAGS="-DMODEL_LINKED -DMODEL_FILE=\\\"$T/$f.bin\\\"" >/dev/null 2>&1 \
        || fail "linked-$f build"
done
out=$(run_qemu $T/linked-tiny-base/kernel8.img)
expect linked_good "$(size_of tiny-base.bin)" "$out"
expect linked_cfg "$CFG FL=7 AB=8 ACT=0 TOK=0 NT=24 BOS=1 EOS=2" "$out"
expect_invalid linked_badmagic "$(run_qemu $T/linked-badmagic/kernel8.img)"
expect_invalid linked_badtensoroff "$(run_qemu $T/linked-badtensoroff/kernel8.img)"
exit $rc
