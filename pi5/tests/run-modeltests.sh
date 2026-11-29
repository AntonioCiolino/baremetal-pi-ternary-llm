#!/bin/sh
# Checks model file detection in both delivery modes under QEMU virt.
#   file mode:   QEMU's loader device puts the file at MODEL_BASE like the firmware does
#   linked mode: the file is .incbin'd into the kernel
# Cases: valid v2 files (four tiny variants from tools/gen_tiny_model.py, checking the
# "MODEL cfg" line and "MODEL unload ok"), bad magic, bad size, bad version, bad table
# offset, bad tensor offset/type, zero n_heads/n_layers, n_kv_heads not dividing n_heads,
# no file; INT4 tensor group size 0 / not a multiple of 16, chat template block outside the
# file / without three strings / stop id >= vocab (all rejected), a valid INT4 and a valid
# chat-template file; linked mode for good, badmagic and bad tensor offset. Optional real
# model case: if FALCON (default /Volumes/FastDisk/ai/bitnet-baremetal/Falcon-E-1B-Instruct.bin)
# exists it is loaded at MODEL_BASE and must print the MODEL cfg line of Falcon-E-1B (SKIP if
# the file is absent). Exits 0 only if every case prints the right MODEL lines.
cd "$(dirname "$0")/.." || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
# gen_tiny_model.py needs numpy; use the FastDisk venv if it exists.
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
. tests/platform.sh || exit 1
T=$BD/modeltest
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
# INT4 cases patch the first tensor entry that has per-row scales (rows x 4 bytes; with
# cols <= group the INT4 scale span rows x ceil(cols/group) x 4 is the same size).
nt = struct.unpack_from("<I", good, 80)[0]
ent = [table + 64 * i for i in range(nt)
       if struct.unpack_from("<Q", good, table + 64 * i + 40)[0] != 0][0]
cols = struct.unpack_from("<I", good, ent + 12)[0]
assert cols <= 64
def patch2(*pp):
    b = bytearray(good)
    for off, fmt, v in pp: struct.pack_into(fmt, b, off, v)
    return bytes(b)
put("int4group0.bin", patch2((ent + 4, "<I", 4), (ent + 48, "<I", 0)))
put("int4group24.bin", patch2((ent + 4, "<I", 4), (ent + 48, "<I", 24)))
put("int4ok.bin", patch2((ent + 4, "<I", 4), (ent + 48, "<I", 64)))
tmpl = b"<|im_start|>user\n\0<|im_end|>\n<|im_start|>assistant\n\0\n\0"
def with_tmpl(blob, kind=1, stop=5, off=None):
    b = bytearray(good) + blob + b"\0" * (-len(blob) % 64)
    struct.pack_into("<Q", b, 16, len(b))
    struct.pack_into("<IiQQ", b, 144, kind, stop, total if off is None else off, len(blob))
    return bytes(b)
put("chatok.bin", with_tmpl(tmpl))
put("chatstopneg.bin", with_tmpl(tmpl, stop=-1))
put("chatbadoff.bin", with_tmpl(tmpl, off=total + 4096))
put("chattwo.bin", with_tmpl(b"a\0b\0"))                # only two NULs
put("chatstop.bin", with_tmpl(tmpl, stop=300))           # stop id == vocab (300)
put("chatstopbad.bin", with_tmpl(tmpl, stop=-2))
put("chatkind3.bin", with_tmpl(tmpl, kind=3))
put("chatkind2.bin", with_tmpl(tmpl, kind=2))
PY
# Qwen packer (tools/pack_model.py --arch qwen2|qwen3) on synthetic HF checkpoints: int8 layers,
# 4-bit layers with the FIM header (kind 2) and the slot name, padded to 2 MiB.
for q in qwen2 qwen3; do
    "$PY" tools/gen_tiny_hf_qwen.py "$T/hf-$q" $q || fail "gen_tiny_hf_qwen $q"
done
"$PY" tools/pack_model.py "$T/hf-qwen2" "$T/pk-qwen2.bin" --arch qwen2 --instruct chatml >/dev/null || fail "pack qwen2"
"$PY" tools/pack_model.py "$T/hf-qwen3" "$T/pk-qwen3.bin" --arch qwen3 >/dev/null || fail "pack qwen3"
"$PY" tools/pack_model.py "$T/hf-qwen2" "$T/pk-qwen2-fim.bin" --arch qwen2 --layers int4g64 --fim --name coder --pad-2mb >/dev/null || fail "pack qwen2 fim"
"$PY" - "$T" <<'PY' || fail "packed qwen header fields"
import os, sys
sys.path.insert(0, "tools")
import modelfile as mf
d = sys.argv[1]
c, _ = mf.read_model(open(d + "/pk-qwen2-fim.bin", "rb").read())
assert c["name"] == "coder" and c["stop_min1"] == 281 and c["chat_kind"] == 2 and c["stop"] == 280, c
assert c["flags"] == mf.FLAG_GATED | mf.FLAG_QKVBIAS | mf.FLAG_QACT and c["tok_kind"] == 3 and c["ctx_len"] == 256
assert os.path.getsize(d + "/pk-qwen2-fim.bin") % (1 << 21) == 0
c, t = mf.read_model(open(d + "/pk-qwen2.bin", "rb").read())
assert c["chat_kind"] == 1 and c["name"] == "" and c["tmpl"][0] == b"<|im_start|>user\n" and c["sys"][2].startswith(b"You are Qwen")
assert t[(0, mf.R_QBIAS)]["cols"] == 64 and t[(1, mf.R_VBIAS)]["cols"] == 32
c, t = mf.read_model(open(d + "/pk-qwen3.bin", "rb").read())
assert t[(0, mf.R_QNORM)]["cols"] == 16 and c["head_dim"] * c["n_heads"] == 96
PY
run_qemu() { # kernel [extra qemu args...] -> prints the MODEL line
    k=$1; shift
    out=$(mktemp)
    qemu-system-aarch64 $QEMU_MACHINE -kernel "$k" "$@" -serial "file:$out" \
        -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt "${TMAX:-100}" ]; do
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
K=$T/file/kernel8.$KEXT
loader() { echo "-device loader,file=$T/$1,addr=$MODEL_BASE,force-raw=on"; }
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
         badtensoralign badtensortype zeroheads zerolayers badkv oddhead zerotensors \
         int4group0 int4group24 chatbadoff chattwo chatstop chatstopbad chatkind3; do
    expect_invalid "file_$f" "$(run_qemu $K $(loader $f.bin))"
done
for f in int4ok chatok chatstopneg chatkind2; do
    out=$(run_qemu $K $(loader $f.bin))
    expect "file_$f" "$(size_of $f.bin)" "$out"
    expect "cfg_$f" "$CFG FL=7 AB=8 ACT=0 TOK=0 NT=24 BOS=1 EOS=2" "$out"
    expect "unload_$f" "MODEL unload ok" "$out"
done
# Packed Qwen files: the header must validate, with the right shape and flags.
for spec in "pk-qwen2 FL=12 NT=27 V=300 NKV=2 NH=4" "pk-qwen3 FL=21 NT=24 V=300 NKV=2 NH=6" "pk-qwen2-fim FL=44 NT=27 V=300 NKV=2 NH=4"; do
    set -- $spec
    out=$(run_qemu $K $(loader $1.bin))
    expect_prefix "qwen_$1_ok" "MODEL ok size=" "$out"
    expect_prefix "qwen_$1_dims" "L=2 H=64 F=128 NH=${6#NH=} NKV=2 HD=16 V=300 CTX=256" "$out"
    expect_prefix "qwen_$1_flags" "$2 AB=0 ACT=0 TOK=3 $3 BOS=-1 EOS=282" "$out"
    expect "qwen_$1_unload" "MODEL unload ok" "$out"
done
FALCON=${FALCON:-/Volumes/FastDisk/ai/bitnet-baremetal/Falcon-E-1B-Instruct.bin}
if [ -f "$FALCON" ]; then
    out=$(TMAX=600 run_qemu $K -device loader,file="$FALCON",addr=$MODEL_BASE,force-raw=on)
    expect falcon_ok "MODEL ok size=$(printf '%016x' "$(wc -c < "$FALCON" | tr -d ' ')")" "$out"
    expect falcon_cfg "MODEL cfg L=24 H=2048 F=9216 NH=16 NKV=2 HD=128 V=32768 CTX=2048 THETA=0x49742400 EPS=0x3727c5ac FL=4 AB=8 ACT=0 TOK=2 NT=219 BOS=-1 EOS=11" "$out"
    expect falcon_unload "MODEL unload ok" "$out"
else
    echo "SKIP falcon: $FALCON not found"
fi
expect file_nohead_loadfail "MODEL load FAIL" "$(run_qemu $K $(loader nohead.bin))"
for f in tiny-base badmagic badtensoroff; do
    make BUILD=$T/linked-$f EXTRA_CFLAGS="-DMODEL_LINKED -DMODEL_FILE=\\\"$T/$f.bin\\\"" >/dev/null 2>&1 \
        || fail "linked-$f build"
done
out=$(run_qemu $T/linked-tiny-base/kernel8.$KEXT)
expect linked_good "$(size_of tiny-base.bin)" "$out"
expect linked_cfg "$CFG FL=7 AB=8 ACT=0 TOK=0 NT=24 BOS=1 EOS=2" "$out"
expect_invalid linked_badmagic "$(run_qemu $T/linked-badmagic/kernel8.$KEXT)"
expect_invalid linked_badtensoroff "$(run_qemu $T/linked-badtensoroff/kernel8.$KEXT)"
exit $rc
