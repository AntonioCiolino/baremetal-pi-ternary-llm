#!/bin/sh
# SD loader tests (task pi5-sd-loader), QEMU virt. One group per feature, run with
#   tests/run-sdtests.sh [--mem]        (no argument: every group that exists)
#
# Group mem (FEAT-001: memory map and allocator, src/fdt.S fdt_memmap, src/memmap.S, src/memtest.S,
# mmu_set_ro/rw, tools/mkfdt.py):
#   M1  one -DMEM_TEST kernel boots once per test DTB (tools/mkfdt.py: cells 2/2 and 1/1, several
#       banks, memreserve, reserved-memory children with / without reg / no-map, own cell sizes and the
#       2/2 default, unaligned ranges, look-alike nodes, odd reg lengths, bad cells value, truncated
#       blob, wrong magic, no DTB). The memory map report and a fixed allocator sequence (first fit,
#       shrink, free by owner, largest extent) must equal the manifest computed in Python.
#   M2  mmu_set_ro / mmu_set_rw change the L2 descriptor, data stays readable / writable, refused
#       requests change nothing (PASS lines printed by the kernel)
#   M3  mutation -DMEM_MUTATE (reserved list ignored) must make M1 fail
#   M4  chat kernel with a DTB that reserves the place of the first slot arena plus two tiny models:
#       the conversation equals the single-model simulation (tools/multi_test.py), and /mem shows the
#       arena above the reservation (without the DTB it follows the chain directly)
# Prints PASS / FAIL lines and a summary; exits 0 only if everything passed.
cd "$(dirname "$0")/.." || exit 1
. tests/platform.sh || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
rc=0
npass=0
nfail=0
pass() { echo "PASS $1"; npass=$((npass + 1)); }
fail() { echo "FAIL $1"; nfail=$((nfail + 1)); rc=1; }
T=$BD/sdtest
mkdir -p "$T"
want=${1:-all}
bld() { # name flags... -> $T/name/kernel8.elf
    n=$1; shift
    make PLATFORM=$PLATFORM BUILD="$T/$n" EXTRA_CFLAGS="$*" >"$T/build-$n.log" 2>&1 || { fail "build $n (see $T/build-$n.log)"; return 1; }
}
# run_k kernel out secs pattern [extra qemu args...]: boots, stops at the pattern or the timeout
run_k() {
    k=$1; out=$2; secs=$3; pat=$4; shift 4
    rm -f "$out"
    # shellcheck disable=SC2086
    qemu-system-aarch64 $QEMU_MACHINE -kernel "$k" "$@" -serial "file:$out" -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt $((secs * 10)) ]; do
        grep -aqE "$pat" "$out" 2>/dev/null && break
        sleep 0.1; i=$((i + 1))
    done
    sleep 0.3
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
g_mem() {
    FDT_ADDR=$(hexadd "$RAM_BASE" 0x10001000)       # 256 MiB + 4 KiB into RAM, outside the kernel's own range
    bld mem -DMEM_TEST -DFDT_TEST="$FDT_ADDR" &
    bld memnodtb -DMEM_TEST -DFDT_TEST=0 &
    bld memmut -DMEM_TEST -DFDT_TEST="$FDT_ADDR" -DMEM_MUTATE &
    bld memchat -DNO_SELFTEST -DCHAT_TRACE -DFDT_TEST="$FDT_ADDR" &
    wait
    for n in mem memnodtb memmut memchat; do [ -f "$T/$n/kernel8.$KEXT" ] || return 1; done
    rm -rf "$T/fdt"
    cases=$("$PY" tools/mkfdt.py "$T/fdt" --ram-base "$RAM_BASE" --ram-end "$RAM_END" --model-base "$MODEL_BASE" --fdt-addr "$FDT_ADDR") \
        || { fail "M1 tools/mkfdt.py"; return 1; }
    for c in $cases; do
        case $c in
            nodtb) k=$T/memnodtb/kernel8.$KEXT; dev="" ;;
            *)     k=$T/mem/kernel8.$KEXT; dev="-device loader,file=$T/fdt/$c.dtb,addr=$FDT_ADDR,force-raw=on" ;;
        esac
        # shellcheck disable=SC2086
        run_k "$k" "$T/m-$c.txt" 30 'SELFTEST (PASS|FAIL)|EXCEPTION' $dev
        sed -n '/^MEMTEST BEGIN/,/^MEMTEST END/p' "$T/m-$c.txt" | tr -d '\r' >"$T/m-$c.got"
        if cmp -s "$T/m-$c.got" "$T/fdt/$c.expected" && grep -aq '^SELFTEST PASS' "$T/m-$c.txt" \
            && ! grep -aqE '^FAIL|EXCEPTION' "$T/m-$c.txt"; then
            pass "M1 mem $c: memory map and allocator sequence equal the manifest ($(grep -a '^mem free' "$T/m-$c.got" | head -1))"
        else
            fail "M1 mem $c: output differs from the manifest (diff $T/m-$c.got $T/fdt/$c.expected)"
            diff "$T/m-$c.got" "$T/fdt/$c.expected" | head -8
        fi
    done
    # M2: the kernel's own PASS lines (same in every run; the no-DTB run is used)
    np=$(grep -ac '^PASS mem ' "$T/m-nodtb.txt")
    if [ "$np" = 3 ] && ! grep -aq '^FAIL' "$T/m-nodtb.txt"; then
        grep -a '^PASS mem ' "$T/m-nodtb.txt" | tr -d '\r' | sed 's/^PASS mem /M2 /' | while read -r l; do echo "PASS $l"; done
        npass=$((npass + 3))
    else
        fail "M2 mmu_set_ro/rw kernel checks ($np PASS lines, want 3)"; grep -a 'mem ' "$T/m-nodtb.txt" | head
    fi
    # M3: mutation
    run_k "$T/memmut/kernel8.$KEXT" "$T/m-mut.txt" 30 'SELFTEST (PASS|FAIL)|EXCEPTION' \
        -device "loader,file=$T/fdt/cells22.dtb,addr=$FDT_ADDR,force-raw=on"
    sed -n '/^MEMTEST BEGIN/,/^MEMTEST END/p' "$T/m-mut.txt" | tr -d '\r' >"$T/m-mut.got"
    if cmp -s "$T/m-mut.got" "$T/fdt/cells22.expected"; then
        fail "M3 MEM_MUTATE kernel produced the expected map (mutation not detected)"
    else
        pass "M3 MEM_MUTATE (reserved ranges ignored) detected: map differs from the manifest"
    fi
    # M4: reserved range under the first arena, chat kernel, two tiny models
    mkdir -p "$T/model"
    "$PY" tools/gen_tiny_model.py --all "$T/model" >/dev/null 2>&1 || { fail "M4 gen_tiny_model.py"; return 1; }
    arena0=$(hexadd "$MODEL_BASE" 0x400000)         # two tiny models, 2 MiB each: the first arena starts here
    resend=$(hexadd "$MODEL_BASE" 0x4400000)        # e2e DTB reserves arena0 .. arena0 + 64 MiB
    CK=$T/memchat/kernel8.$KEXT
    TERN_QEMU_ARGS="$QEMU_MACHINE -device loader,file=$T/fdt/e2e.dtb,addr=$FDT_ADDR,force-raw=on" \
        "$PY" tools/multi_test.py "$CK" --models "$T/model/tiny-base.bin,$T/model/tiny-instruct.bin" --names a,b \
        --script "the world|/model 1|hello in|/model 0|in a" --maxgen 8 --maxgen-i 12 --timeout 60 >"$T/e2e-multi.txt" 2>&1
    if [ $? -eq 0 ] && ! grep -q '^FAIL' "$T/e2e-multi.txt"; then
        pass "M4 chat with the reserved range: conversations equal the simulation ($(grep -c '^PASS' "$T/e2e-multi.txt") steps)"
    else
        cat "$T/e2e-multi.txt"; fail "M4 chat with the reserved range"
    fi
    # /mem output: run the chat kernel with and without the DTB, type /mem
    for v in dtb nodtb; do
        "$PY" - "$T" "$v" "$MODEL_BASE" "$FDT_ADDR" "$CK" "$T/model/tiny-base.bin" "$T/model/tiny-instruct.bin" "$T/fdt/e2e.dtb" "$QEMU_MACHINE" <<'EOF' || true
import subprocess, sys, time
T, v, mb, fa, ck, m1, m2, dtb, machine = sys.argv[1:10]
mb = int(mb, 0)
MB2 = 1 << 21
def padded(p):
    b = open(p, "rb").read()
    return b + bytes(-len(b) % MB2)
import tempfile, os
chain = padded(m1) + padded(m2)
f = tempfile.NamedTemporaryFile(suffix=".bin", delete=False); f.write(chain); f.close()
args = ["qemu-system-aarch64"] + machine.split() + ["-kernel", ck, "-device", f"loader,file={f.name},addr={mb:#x},force-raw=on"]
if v == "dtb":
    args += ["-device", f"loader,file={dtb},addr={fa},force-raw=on"]
args += ["-serial", "stdio", "-display", "none", "-monitor", "none"]
p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
out = b""
import select
def rd(until, secs):
    global out
    end = time.time() + secs
    while time.time() < end and not out.endswith(until):
        r, _, _ = select.select([p.stdout], [], [], 0.2)
        if r:
            out += os.read(p.stdout.fileno(), 65536)
rd(b"\r\n> ", 20)
out = b""
p.stdin.write(b"/mem\n"); p.stdin.flush()
rd(b"\r\n> ", 20)
p.kill(); p.wait(); os.unlink(f.name)
open(os.path.join(T, f"mem-{v}.txt"), "wb").write(out)
EOF
    done
    # arena of slot 0: the run of slot 0 that starts after the model file
    a_nodtb=$(tr -d '\r' <"$T/mem-nodtb.txt" | awk '/^slot 0 /{split($3,a,"-"); print a[1]}' | sed -n 2p)
    a_dtb=$(tr -d '\r' <"$T/mem-dtb.txt" | awk '/^slot 0 /{split($3,a,"-"); print a[1]}' | sed -n 2p)
    if [ -n "$a_nodtb" ] && [ "$(printf '%d' "$a_nodtb")" = "$(printf '%d' "$arena0")" ] \
        && tr -d '\r' <"$T/mem-nodtb.txt" | grep -q '^slot 1 '; then
        pass "M4 /mem without a DTB: slot 0 arena $a_nodtb directly after the model chain"
    else
        fail "M4 /mem without a DTB: arena '$a_nodtb', want $arena0 (see $T/mem-nodtb.txt)"
    fi
    if [ -n "$a_dtb" ] && [ "$(printf '%d' "$a_dtb")" -ge "$(printf '%d' "$resend")" ] \
        && tr -d '\r' <"$T/mem-dtb.txt" | grep -q "^rsv 0x$(printf '%016x' "$arena0")-0x$(printf '%016x' "$resend")"; then
        pass "M4 /mem with the DTB: reserved $arena0-$resend, slot 0 arena $a_dtb above it"
    else
        fail "M4 /mem with the DTB: arena '$a_dtb' not above $resend (see $T/mem-dtb.txt)"
    fi
}
case $want in
    all|--mem) g_mem ;;
    *) echo "usage: tests/run-sdtests.sh [--mem]" >&2; exit 2 ;;
esac
echo "sd tests: $npass PASS, $nfail FAIL"
exit $rc
