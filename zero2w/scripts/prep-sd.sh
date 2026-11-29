#!/bin/sh
# Prepare the FAT boot partition of a micro SD card for the Pi Zero 2 W.
#
#   scripts/prep-sd.sh TARGET [--model FILE | --no-model] [--split MB] [--gpu-mem 16|32]
#                             [--single-core] [--no-serial-boot] [--kernel-only] [--no-throttle]
#                             [--debug-fw] [--dry-run]
#
# TARGET is the mounted FAT boot partition (e.g. /Volumes/BOOT on macOS) or any empty folder
# (to stage the files and copy them yourself). The card must already have one FAT32 partition;
# this script never formats, partitions or deletes anything. It writes only these files:
#   bootcode.bin start.elf fixup.dat start_cd.elf fixup_cd.dat LICENCE.broadcom  (firmware)
#   kernel8.img config.txt                                                        (ours)
#   model.bin, or m0 m1 m2 ... with --split                                       (model)
# and overwrites them if they are already there.
#
# Firmware comes from github.com/raspberrypi/firmware (branch stable, boot/) and is cached in
# build/firmware. gpu_mem=16 makes the firmware use the cut-down start_cd.elf / fixup_cd.dat,
# so both pairs are copied.
#
# --model FILE   packed model (default: Falcon-E-1B-Instruct.bin on FastDisk). --no-model: banner
#                and self-test only (bring-up step 1).
# --split MB     write the model as m0, m1, ... of at most MB megabytes and list them in one
#                initramfs line (the firmware concatenates them in memory). Use it if the
#                firmware will not load one large file. The line must stay under 80 characters.
# --gpu-mem N    16 (default, RAM_END 496 MB) or 32 (fallback if the board does not boot with 16).
#                The kernel is rebuilt with the matching GPU_MEM_MB.
# --single-core  build with -DSINGLE_CORE (timing comparison only; 4 cores is the default).
# --no-serial-boot  leave out the serial boot stub (src/sboot.S). By default the card kernel
#                listens 1.5 s at boot for a kernel sent by scripts/pi-run.sh, then boots itself.
# --kernel-only  copy only kernel8.img (the card already has firmware, config.txt and the model),
#                e.g. to install the serial boot stub on each partition of an existing card.
# --no-throttle  add force_turbo=1 and arm_freq_min=1000 to config.txt: the firmware keeps the ARM
#                at 1000 MHz instead of dropping toward 600 MHz under load. The 85 C hard limit and
#                the under-voltage protection stay in place; no over_voltage is set, so the warranty
#                bit is not set. With --kernel-only it patches the card's config.txt (a copy of the
#                old one goes to build/card-config-backup/). Check the effect with /clock.
# --debug-fw     add uart_2ndstage=1: the firmware logs its boot (files loaded, initramfs) on the
#                same UART before our kernel starts. Use it when the board prints nothing.
# --dry-run      print what would be written.
set -e
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
FD=/Volumes/FastDisk/ai/bitnet-baremetal
MODEL=$FD/Falcon-E-1B-Instruct.bin
SPLIT=0; GPU=16; CFLAGS=""; DRY=0; TARGET=""; DBG=0; SB="-DSERIAL_BOOT"; KONLY=0; NT=0
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --no-model) MODEL=""; shift ;;
        --split) SPLIT=$2; shift 2 ;;
        --gpu-mem) GPU=$2; shift 2 ;;
        --single-core) CFLAGS="$CFLAGS -DSINGLE_CORE"; shift ;;
        --no-serial-boot) SB=""; shift ;;
        --kernel-only) KONLY=1; shift ;;
        --no-throttle) NT=1; shift ;;
        --debug-fw) DBG=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) TARGET=$1; shift ;;
    esac
done
[ -n "$TARGET" ] || { sed -n '2,32p' "$0"; exit 2; }
[ -d "$TARGET" ] || { echo "not a directory: $TARGET (mount the SD card's boot partition first)" >&2; exit 1; }
case $GPU in 16|32) ;; *) echo "--gpu-mem must be 16 or 32" >&2; exit 2 ;; esac
if [ -n "$MODEL" ] && [ ! -f "$MODEL" ]; then echo "model not found: $MODEL" >&2; exit 1; fi
# Refuse an obviously wrong target: on macOS a mounted volume must be FAT (msdos).
case $TARGET in
    /Volumes/*)
        fs=$(diskutil info "$TARGET" 2>/dev/null | sed -n 's/^ *Type (Bundle): *//p')
        if [ "$fs" != "msdos" ]; then
            echo "$TARGET is not a FAT volume (diskutil says '$fs'); refusing" >&2; exit 1
        fi ;;
esac
run() { if [ $DRY = 1 ]; then echo "  would: $*"; else "$@"; fi; }

# 1. Firmware (cached)
FW=build/firmware
URL=https://github.com/raspberrypi/firmware/raw/stable/boot
mkdir -p "$FW"
for f in bootcode.bin start.elf fixup.dat start_cd.elf fixup_cd.dat LICENCE.broadcom; do
    if [ ! -s "$FW/$f" ]; then
        echo "download $f"
        curl -fsSL "$URL/$f" -o "$FW/$f.tmp" && mv "$FW/$f.tmp" "$FW/$f"
    fi
done

# 2. Kernel (default 4 cores; GPU_MEM_MB must match gpu_mem in config.txt)
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
B=build/sd
rm -rf "$B"
make BUILD=$B EXTRA_CFLAGS="-DGPU_MEM_MB_SET=$GPU $SB $CFLAGS" >/dev/null
echo "kernel8.img: $(wc -c < $B/kernel8.img | tr -d ' ') bytes, gpu_mem=$GPU, ${CFLAGS:-4 cores}${SB:+, serial boot}"

if [ $KONLY = 1 ]; then
    [ -f "$TARGET/config.txt" ] || { echo "$TARGET has no config.txt: not a prepared boot partition" >&2; exit 1; }
    grep -q "^gpu_mem=$GPU" "$TARGET/config.txt" || { echo "$TARGET/config.txt does not say gpu_mem=$GPU; pass the matching --gpu-mem" >&2; exit 1; }
    run cp "$B/kernel8.img" "$TARGET/kernel8.img"
    if [ $NT = 1 ] && ! grep -q '^force_turbo=1' "$TARGET/config.txt"; then
        mkdir -p build/card-config-backup
        cp "$TARGET/config.txt" "build/card-config-backup/$(basename "$TARGET")-config.txt"
        if [ $DRY = 1 ]; then echo "  would: add force_turbo=1, arm_freq_min=1000 to $TARGET/config.txt"
        else printf '# Hold the ARM at 1000 MHz under load (prep-sd.sh --no-throttle); 85 C limit still applies.\nforce_turbo=1\narm_freq_min=1000\n' >> "$TARGET/config.txt"; fi
        echo "config.txt: force_turbo=1, arm_freq_min=1000 added (backup in build/card-config-backup/)"
    fi
    [ $DRY = 1 ] || sync
    echo "kernel8.img copied to $TARGET"
    exit 0
fi
# 3. config.txt (from boot/config.txt, with gpu_mem and the initramfs line set)
NAMES=""
if [ -n "$MODEL" ]; then
    if [ "$SPLIT" -gt 0 ]; then
        mkdir -p "$B/split"
        split -b "${SPLIT}m" -a 1 "$MODEL" "$B/split/part."
        i=0
        for p in "$B"/split/part.*; do mv "$p" "$B/split/m$i"; NAMES="$NAMES${NAMES:+,}m$i"; i=$((i + 1)); done
    else
        NAMES=model.bin
    fi
fi
{
    sed -e '/^gpu_mem=/d' -e '/^initramfs /d' -e '/^# Model file/d' -e '/^# Build with -DMODEL_LINKED/d' \
        -e '/^dtoverlay=/d' -e '/^# Free PL011/d' boot/config.txt
    echo "gpu_mem=$GPU"
    if [ $NT = 1 ]; then
        echo "# Hold the ARM at 1000 MHz under load (prep-sd.sh --no-throttle); 85 C limit still applies."
        echo "force_turbo=1"
        echo "arm_freq_min=1000"
    fi
    [ $DBG = 1 ] && echo "uart_2ndstage=1"
    if [ -n "$NAMES" ]; then
        echo "# Model, loaded by the firmware at MODEL_BASE (src/model.inc). No '=' in this line."
        echo "initramfs $NAMES 0x00800000"
    fi
} > "$B/config.txt"
if [ -n "$NAMES" ] && [ $(printf 'initramfs %s 0x00800000' "$NAMES" | wc -c) -gt 79 ]; then
    echo "initramfs line longer than 80 characters; use a larger --split" >&2; exit 1
fi

# 4. Space check, then copy
need=$(( $( (cat "$FW"/*.bin "$FW"/*.elf "$FW"/*.dat $B/kernel8.img; [ -n "$MODEL" ] && cat "$MODEL") | wc -c) / 1048576 + 1 ))
free=$(df -m "$TARGET" | awk 'NR==2 {print $4}')
echo "need about $need MB, $free MB free on $TARGET"
[ "$free" -gt "$need" ] || { echo "not enough space" >&2; exit 1; }
for f in bootcode.bin start.elf fixup.dat start_cd.elf fixup_cd.dat LICENCE.broadcom; do run cp "$FW/$f" "$TARGET/$f"; done
run cp "$B/kernel8.img" "$TARGET/kernel8.img"
run cp "$B/config.txt" "$TARGET/config.txt"
if [ -n "$MODEL" ]; then
    if [ "$SPLIT" -gt 0 ]; then
        for p in "$B"/split/m*; do run cp "$p" "$TARGET/$(basename "$p")"; done
    else
        run cp "$MODEL" "$TARGET/model.bin"
    fi
fi
[ $DRY = 1 ] || sync
echo "config.txt:"; sed 's/^/  /' "$B/config.txt"
echo "done. Eject the card, put it in the Pi, connect the serial bridge (docs/hardware-bringup.md)."
