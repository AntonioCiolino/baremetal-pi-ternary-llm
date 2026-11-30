#!/bin/sh
# SD loader tests (task pi5-sd-loader), QEMU virt. One group per feature, run with
#   tests/run-sdtests.sh [--mem|--sd|--fat|--loader]   (no argument: every group that exists)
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
# Group sd (FEAT-002: SDHCI driver src/sdhci.S, test kernel src/sdtest.S, tools/mkfat32.py --raw-pattern):
#   D1  256 MiB pattern image (QEMU makes it a byte-addressed card, ccs 0): full init, single and multi-block reads
#       (1, 2, 255, 2048, 2049, 4097 blocks) equal the pattern, last blocks, out-of-range requests fail fast,
#       the second sd_init takes the adopt path; capacity equals the image size; the sum of 4097 blocks equals
#       the one computed in Python
#   D2  the same on a 4 GiB image (block-addressed card, ccs 1)
#   D3  sdhci-pci without a card: sd_init returns 2 in bounded time; D4 without any controller: returns 1, silent
#   D5  mutations -DSD_MUTATE=1 (no capacity check) and =2 (bytes reversed) are detected
#   D6  PLATFORM=pi5 builds with sdhci.S linked, also with -DHDR_OFF, and the 0x1000000000 block (PCIE_RC_BASE
#       literal in mmu.o) is present in the HDR_OFF build
# Group fat (FEAT-003: FAT32 reader src/fat32.S, test kernel src/fattest.S, tools/mkfat32.py images):
#   F1  one image per scenario (tools/mkfat32.py --list: cluster sizes 1/8/64 sectors, fragmented chains,
#       a directory of 300 entries over many clusters, long-name + deleted entries + NT case bits) is read
#       by the -DFAT_TEST kernel: mount line, then every file's crc32 and size in directory order; the text
#       must equal IMG.expected from the Python builder (a 3 MB file goes through the coalesced path). The
#       kernel also prints 3 PASS lines (missing name, fat_next range, fat_read bad first cluster).
#       When mtools is installed, `mcopy` reads two files of each image and their crc32 must equal the manifest.
#   F2  negative images: FAT16, small FAT32 (< 65525 clusters), bytes/sector 1024, zero FATs, bad MBR
#       signature, no FAT32 partition: the exact "fat: ..." message and "FAT mount failed rc N", no hang
#   F3  damaged chains (free entry, bad cluster, early end of chain, cycle, size beyond the volume): the
#       damaged file reports its message and rc, the other files still read with the right crc32
#   F4  mutation -DFAT_MUTATE (FAT chain ignored) must differ from the manifest on fragmented images
# Group loader (FEAT-004: card models, src/loader.S, chat.S slot_switch/slot_evict_lru, tools/card_test.py, tiny models):
#   L1  basic: MODELS.TXT order, names, comments, CRLF, bad lines, boot=; /model lists `card N MiB`, loads on demand with
#       progress, one `card: loading` per model; chat traces equal the simulation; the card trace equals an initramfs run
#   L2  evict: DTB-limited memory and small arena constants: LRU eviction (`evicted NAME`), `card` again, reload starts a
#       fresh conversation, the active and the initramfs model are never evicted, `no room for NAME` changes nothing
#   L3  split: 6 MiB model in 3 pieces equals the unsplit trace; missing piece, 3 MiB pieces, a non-model file are
#       reported and skipped (`card: STEM incomplete|bad piece size|invalid`)
#   L4  dtb reservation inside the model window is skipped; controller without a card: `SD: init failed rc 2`, initramfs ok
#   L5  mutations -DLOADER_MUTATE=1 (no eviction) and =2 (pieces at the wrong place) are detected
# Slow tier `tests/run-sdtests.sh --real` (not part of the default run): real models from /Volumes/FastDisk on the card.
# QEMU needs `highmem-ecam=off` so the PCI shim finds the host bridge at 0x3f000000 (sdhci.S).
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
g_sd() {
    SDM=$(echo "$QEMU_MACHINE" | sed 's/virtualization=on/virtualization=on,highmem-ecam=off/')
    bld sd -DSD_TEST &
    bld sdm1 -DSD_TEST -DSD_MUTATE=1 &
    bld sdm2 -DSD_TEST -DSD_MUTATE=2 &
    wait
    for n in sd sdm1 sdm2; do [ -f "$T/$n/kernel8.$KEXT" ] || return 1; done
    "$PY" tools/mkfat32.py --raw-pattern "$T/pat256m.img" 256M || { fail "D1 mkfat32.py 256M"; return 1; }
    "$PY" tools/mkfat32.py --raw-pattern "$T/pat4g.img" 4G || { fail "D2 mkfat32.py 4G"; return 1; }
    want_sum=$("$PY" tools/mkfat32.py --sum 7 4097)
    # sd_run kernel img out [secs]: img is a card image, "none" (sdhci-pci without a card) or "nodev"
    sd_run() {
        k=$1; img=$2; out=$3; secs=${4:-40}
        qm=$QEMU_MACHINE
        QEMU_MACHINE=$SDM
        case $img in
            none)  run_k "$k" "$out" "$secs" 'SELFTEST (PASS|FAIL)|EXCEPTION' -device sdhci-pci ;;
            nodev) run_k "$k" "$out" "$secs" 'SELFTEST (PASS|FAIL)|EXCEPTION' ;;
            *)     run_k "$k" "$out" "$secs" 'SELFTEST (PASS|FAIL)|EXCEPTION' -device sdhci-pci -device sd-card,drive=sd0 -drive "if=none,id=sd0,format=raw,file=$img" ;;
        esac
        QEMU_MACHINE=$qm
    }
    for spec in "D1:pat256m.img:268435456:0" "D2:pat4g.img:4294967296:1"; do
        id=${spec%%:*}; r=${spec#*:}; img=${r%%:*}; r=${r#*:}; size=${r%%:*}; ccs=${r#*:}
        sd_run "$T/sd/kernel8.$KEXT" "$T/$img" "$T/$id.txt"
        tr -d '\r' <"$T/$id.txt" >"$T/$id.clean"
        np=$(grep -c '^PASS sd ' "$T/$id.clean")
        cap=$(sed -n 's/^SDTEST capacity 0x//p' "$T/$id.clean" | head -1)
        capb=$(( 0x${cap:-0} * 512 ))
        sum=$(sed -n 's/^SDTEST sum lba 7 count 4097 0x0*//p' "$T/$id.clean" | head -1)
        wsum=$(printf '%x' "$want_sum")
        paths=$(sed -n 's/^SDTEST path //p' "$T/$id.clean" | tr '\n' ' ')
        if [ "$np" = 15 ] && ! grep -q '^FAIL' "$T/$id.clean" && grep -q '^SELFTEST PASS' "$T/$id.clean" \
            && grep -q "^SDTEST ccs $ccs\$" "$T/$id.clean" && [ "$capb" = "$size" ] && [ "$sum" = "$wsum" ] \
            && [ "$paths" = "full adopt " ]; then
            pass "$id sd $((size >> 20)) MiB image (ccs $ccs): $np PASS, capacity $capb bytes, 4097-block sum 0x$sum equals Python, paths: $paths"
        else
            fail "$id sd image $img: $np PASS (want 15), capacity $capb, sum '$sum' (want $wsum), paths '$paths' (see $T/$id.clean)"
            grep -aE '^FAIL|^SDTEST' "$T/$id.clean" | head -12
        fi
    done
    # D3: no card
    t0=$(date +%s)
    sd_run "$T/sd/kernel8.$KEXT" none "$T/D3.txt" 20
    t1=$(date +%s)
    tr -d '\r' <"$T/D3.txt" >"$T/D3.clean"
    if grep -q '^SDTEST init rc 2$' "$T/D3.clean" && grep -q '^PASS sd init without card or controller' "$T/D3.clean" \
        && grep -q '^SELFTEST PASS' "$T/D3.clean" && [ $((t1 - t0)) -lt 15 ]; then
        pass "D3 sdhci-pci without a card: sd_init returns 2 in bounded time ($(sed -n 's/^SDTEST init ms //p' "$T/D3.clean") ms in the guest)"
    else
        fail "D3 no card (see $T/D3.clean)"; head -12 "$T/D3.clean"
    fi
    # D4: no controller, silent
    sd_run "$T/sd/kernel8.$KEXT" nodev "$T/D4.txt" 20
    tr -d '\r' <"$T/D4.txt" >"$T/D4.clean"
    if grep -q '^SDTEST init rc 1$' "$T/D4.clean" && grep -q '^SELFTEST PASS' "$T/D4.clean" && ! grep -q 'SD: ' "$T/D4.clean"; then
        pass "D4 no controller: sd_init returns 1, nothing printed"
    else
        fail "D4 no controller (see $T/D4.clean)"; head -12 "$T/D4.clean"
    fi
    # D5: mutations
    for m in 1 2; do
        sd_run "$T/sdm$m/kernel8.$KEXT" "$T/pat256m.img" "$T/D5-$m.txt" 90
        if grep -aq '^FAIL sd' "$T/D5-$m.txt" && ! grep -aq '^SELFTEST PASS' "$T/D5-$m.txt"; then
            pass "D5 SD_MUTATE=$m detected ($(grep -ac '^FAIL sd' "$T/D5-$m.txt") FAIL lines)"
        else
            fail "D5 SD_MUTATE=$m not detected (see $T/D5-$m.txt)"
        fi
    done
    # D6: pi5 build
    if make PLATFORM=pi5 BUILD="$T/pi5" EXTRA_CFLAGS="" >"$T/build-pi5.log" 2>&1 \
        && make PLATFORM=pi5 BUILD="$T/pi5off" EXTRA_CFLAGS="-DHDR_OFF" >"$T/build-pi5off.log" 2>&1 \
        && llvm-nm "$T/pi5/kernel8.elf" | grep -q ' T sd_init$' && llvm-nm "$T/pi5off/kernel8.elf" | grep -q ' T sd_read$' \
        && [ "$(llvm-objdump -s "$T/pi5off/mmu.o" | grep -c '00001200 10000000')" -ge 1 ]; then
        pass "D6 PLATFORM=pi5 builds with sdhci.S (also HDR_OFF); the 0x1000000000 Device block is built in without the header UART"
    else
        fail "D6 pi5 build or SD block mapping (see $T/build-pi5.log, $T/build-pi5off.log)"
    fi
    rm -f "$T/pat4g.img" "$T/pat256m.img"
}
g_fat() {
    SDM=$(echo "$QEMU_MACHINE" | sed 's/virtualization=on/virtualization=on,highmem-ecam=off/')
    bld fat -DFAT_TEST &
    bld fatmut -DFAT_TEST -DFAT_MUTATE &
    wait
    for n in fat fatmut; do [ -f "$T/$n/kernel8.$KEXT" ] || return 1; done
    fat_run() { # kernel img out
        qm=$QEMU_MACHINE; QEMU_MACHINE=$SDM
        run_k "$1" "$3" 90 'SELFTEST (PASS|FAIL)|EXCEPTION' -device sdhci-pci -device sd-card,drive=sd0 -drive "if=none,id=sd0,format=raw,file=$2"
        QEMU_MACHINE=$qm
    }
    for sc in $("$PY" tools/mkfat32.py --list); do
        img=$T/fat-$sc.img
        "$PY" tools/mkfat32.py --scenario "$sc" "$img" || { fail "F1 mkfat32.py $sc"; continue; }
        fat_run "$T/fat/kernel8.$KEXT" "$img" "$T/fat-$sc.txt"
        tr -d '\r' <"$T/fat-$sc.txt" | grep -aE '^(FAT |fat: )' >"$T/fat-$sc.got"
        kp=$(grep -ac '^PASS fat ' "$T/fat-$sc.txt")
        case $sc in
            fat16|small32|sector1024|nofats|badsig|nopart) grp=F2; want_pass=0 ;;
            freechain|badcluster|earlyeoc|cyclic|bigsize) grp=F3; want_pass=3 ;;
            *) grp=F1; want_pass=3 ;;
        esac
        if cmp -s "$T/fat-$sc.got" "$img.expected" && [ "$kp" = "$want_pass" ] && ! grep -aqE '^FAIL|EXCEPTION' "$T/fat-$sc.txt" \
            && grep -aq '^SELFTEST PASS' "$T/fat-$sc.txt"; then
            pass "$grp fat $sc: $(wc -l <"$img.expected" | tr -d ' ') lines equal the manifest, $kp PASS lines"
        else
            fail "$grp fat $sc: output differs from the manifest or no SELFTEST PASS (diff $T/fat-$sc.got $img.expected)"
            diff "$T/fat-$sc.got" "$img.expected" | head -6
        fi
        if [ "$grp" = F1 ] && command -v mcopy >/dev/null 2>&1; then
            ok=1
            for f in /CONFIG.TXT /MODELS/ALPHA.BIN; do
                a=$(mcopy -n -i "$img@@1M" "::$f" - 2>/dev/null | "$PY" -c 'import sys,zlib;print("0x%016x"%(zlib.crc32(sys.stdin.buffer.read())&0xffffffff))')
                grep -aq "^FAT crc32 $f $a " "$img.expected" || ok=0
            done
            if [ "$ok" = 1 ]; then pass "F1 mtools mcopy of two files of $sc equals the manifest crc32"; else fail "F1 mtools cross-check $sc"; fi
        fi
        rm -f "$img"
    done
    # F4: mutation on the fragmented images (spc8 and frag are removed above; rebuild the small one)
    "$PY" tools/mkfat32.py --scenario frag "$T/fat-frag.img" || { fail "F4 mkfat32.py frag"; return 1; }
    fat_run "$T/fatmut/kernel8.$KEXT" "$T/fat-frag.img" "$T/fat-mut.txt"
    tr -d '\r' <"$T/fat-mut.txt" | grep -aE '^(FAT |fat: )' >"$T/fat-mut.got"
    if cmp -s "$T/fat-mut.got" "$T/fat-frag.img.expected"; then
        fail "F4 FAT_MUTATE kernel produced the expected output (mutation not detected)"
    else
        pass "F4 FAT_MUTATE (chain ignored) detected: output differs from the manifest on a fragmented image"
    fi
    rm -f "$T"/fat-*.img
}
g_loader() {
    FDT_ADDR=$(hexadd "$RAM_BASE" 0x10001000)
    CH="-DNO_SELFTEST -DCHAT_TRACE -DSD_PCI"
    bld ldr $CH &
    bld ldrev $CH -DFDT_TEST="$FDT_ADDR" -DARENA_SLACK_MB=4 -DARENA_MIN_MB=2 &
    bld ldrevmut1 $CH -DFDT_TEST="$FDT_ADDR" -DARENA_SLACK_MB=4 -DARENA_MIN_MB=2 -DLOADER_MUTATE=1 &
    bld ldrmut2 $CH -DLOADER_MUTATE=2 &
    wait
    for n in ldr ldrev ldrevmut1 ldrmut2; do [ -f "$T/$n/kernel8.$KEXT" ] || return 1; done
    mkdir -p "$T/ldmodel" "$T/ldwork"
    "$PY" tools/gen_tiny_model.py --all "$T/ldmodel" >/dev/null 2>&1 || { fail "L1 gen_tiny_model.py"; return 1; }
    "$PY" tools/card_test.py --kernels "$T" --work "$T/ldwork" --models "$T/ldmodel" --fdt-addr "$FDT_ADDR" >"$T/loader.txt" 2>&1
    grep -aE '^(PASS|FAIL) ' "$T/loader.txt"
    npass=$((npass + $(grep -ac '^PASS ' "$T/loader.txt")))
    nl=$(grep -ac '^FAIL ' "$T/loader.txt")
    nfail=$((nfail + nl))
    [ "$nl" = 0 ] || rc=1
    grep -aq '^card tests: ' "$T/loader.txt" || { fail "loader tests did not finish (see $T/loader.txt)"; tail -5 "$T/loader.txt"; }
    rm -rf "$T/ldwork"
}
# Slow tier (once per change, stream to a log): bitnet on the card, then the 7B coder (3 pieces) and the 4B chat model
# (2 pieces) both resident from one image; every chat turn must print the CHAT prompt/gen/ctx lines of an initramfs run
# of the same files; SKIP when a file is absent. About 1.5 MiB/s of emulated PIO: expect more than an hour.
g_real() {
    FD=${FASTDISK:-/Volumes/FastDisk/ai/bitnet-baremetal}
    bld ldr -DNO_SELFTEST -DCHAT_TRACE -DSD_PCI || return 1
    "$PY" tools/card_test.py --kernels "$T" --work "$T/realwork" --models "$T" --fdt-addr 0 --only real --real-dir "$FD" --real-tmp "$FD/tmp" >"$T/real.txt" 2>&1
    cat "$T/real.txt"
    npass=$((npass + $(grep -ac '^PASS ' "$T/real.txt")))
    nl=$(grep -ac '^FAIL ' "$T/real.txt")
    nfail=$((nfail + nl))
    [ "$nl" = 0 ] || rc=1
}
case $want in
    all) g_mem; g_sd; g_fat; g_loader ;;
    --real) g_real ;;
    --loader) g_loader ;;
    --fat) g_fat ;;
    --mem) g_mem ;;
    --sd) g_sd ;;
    *) echo "usage: tests/run-sdtests.sh [--mem|--sd|--fat|--loader|--real]" >&2; exit 2 ;;
esac
echo "sd tests: $npass PASS, $nfail FAIL"
exit $rc
