#!/bin/sh
# Prepare the FAT boot partition of an SD card for the Raspberry Pi 5 (unverified on hardware).
#
#   scripts/prep-sd-pi5.sh TARGET [--model FILE | --no-model] [--split MB] [--ram-mb N]
#                                 [--single-core] [--dry-run]
#
# TARGET is the mounted FAT boot partition (e.g. /Volumes/BOOT on macOS) or any empty folder
# (to stage the files and copy them yourself). The card must already have one FAT32 partition;
# this script never formats, partitions or deletes anything. It writes only these files:
#   kernel8.img config.txt bcm2712-rpi-5-b.dtb    (kernel, config, device tree)
#   model.bin, or m0 m1 m2 ... with --split       (model)
# and overwrites them if they are already there. The Pi 5 firmware is in the SPI EEPROM, so no
# bootcode.bin / start*.elf / fixup*.dat are copied. The DTB comes from github.com/raspberrypi/firmware
# (branch stable, boot/) and is cached in build/firmware-pi5.
#
# --model FILE   packed model (default: TinyLlama-1.1B-Chat.bin on FastDisk). --no-model: banner
#                and self-test only (bring-up stage 1).
# --split MB     write the model as m0, m1, ... of at most MB megabytes and list them in one
#                initramfs line (the firmware concatenates them). The line must stay under 80 characters.
# --ram-mb N     RAM the kernel uses, rebuilt with -DRAM_MB_SET=N (default 8128: an 8 GB board minus 64 MB; use 3072 on a 4 GB board).
# --single-core  build with -DSINGLE_CORE (timing comparison only).
# --dry-run      print what would be written.
set -e
cd "$(dirname "$0")/.." || exit 1
FD=/Volumes/FastDisk/ai/bitnet-baremetal
MODEL=$FD/TinyLlama-1.1B-Chat.bin
SPLIT=0; RAM=8128; CFLAGS=""; DRY=0; TARGET=""
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --no-model) MODEL=""; shift ;;
        --split) SPLIT=$2; shift 2 ;;
        --ram-mb) RAM=$2; shift 2 ;;
        --single-core) CFLAGS="-DSINGLE_CORE"; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) TARGET=$1; shift ;;
    esac
done
[ -n "$TARGET" ] || { sed -n '2,24p' "$0"; exit 2; }
[ -d "$TARGET" ] || { echo "not a directory: $TARGET (mount the SD card's boot partition first)" >&2; exit 1; }
case $RAM in ''|*[!0-9]*) echo "--ram-mb must be a number" >&2; exit 2 ;; esac
case $SPLIT in ''|*[!0-9]*) echo "--split must be a number" >&2; exit 2 ;; esac
if [ -n "$MODEL" ] && [ ! -f "$MODEL" ]; then echo "model not found: $MODEL" >&2; exit 1; fi
case $TARGET in
    /Volumes/*)
        fs=$(diskutil info "$TARGET" 2>/dev/null | sed -n 's/^ *Type (Bundle): *//p')
        if [ "$fs" != "msdos" ]; then
            echo "$TARGET is not a FAT volume (diskutil says '$fs'); refusing" >&2; exit 1
        fi ;;
esac
run() { if [ $DRY = 1 ]; then echo "  would: $*"; else "$@"; fi; }
# 1. Device tree (cached)
FW=build/firmware-pi5
URL=https://github.com/raspberrypi/firmware/raw/stable/boot
DTB=bcm2712-rpi-5-b.dtb
mkdir -p "$FW"
if [ ! -s "$FW/$DTB" ]; then
    echo "download $DTB"
    curl -fsSL "$URL/$DTB" -o "$FW/$DTB.tmp" && mv "$FW/$DTB.tmp" "$FW/$DTB"
fi
# 2. Kernel
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
B=build/sd-pi5
rm -rf "$B"
make PLATFORM=pi5 BUILD=$B EXTRA_CFLAGS="-DRAM_MB_SET=$RAM $CFLAGS" >/dev/null
MB=$(make -s PLATFORM=pi5 BUILD=$B print-consts | sed -n 's/^MODEL_BASE=//p')
MAXB=$(make -s PLATFORM=pi5 BUILD=$B print-consts | sed -n 's/^MODEL_MAX=//p')
[ -n "$MB" ] || { echo "cannot read MODEL_BASE from make print-consts" >&2; exit 1; }
MB=$(printf '0x%08x' "$MB")
echo "kernel8.img: $(wc -c < $B/kernel8.img | tr -d ' ') bytes, ram_mb=$RAM, ${CFLAGS:-4 cores}, MODEL_BASE=$MB"
if [ -n "$MODEL" ]; then
    sz=$(wc -c < "$MODEL" | tr -d ' ')
    if [ -n "$MAXB" ] && [ "$sz" -gt "$(printf '%d' "$MAXB")" ]; then
        echo "model is $sz bytes, larger than MODEL_MAX $MAXB" >&2; exit 1
    fi
fi
# 3. config.txt (from boot/config-pi5.txt; the initramfs line is generated)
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
    sed -e '/^initramfs /d' -e '/^# Model file/d' boot/config-pi5.txt
    if [ -n "$NAMES" ]; then
        echo "# Model, loaded by the firmware at MODEL_BASE (src/platform.inc). No '=' in this line."
        echo "initramfs $NAMES $MB"
    fi
} > "$B/config.txt"
if [ -n "$NAMES" ] && [ $(printf 'initramfs %s %s' "$NAMES" "$MB" | wc -c) -gt 79 ]; then
    echo "initramfs line longer than 80 characters; use a larger --split" >&2; exit 1
fi
# 4. Space check, then copy
need=$(( $( (cat "$FW/$DTB" "$B/kernel8.img"; [ -n "$MODEL" ] && cat "$MODEL") | wc -c) / 1048576 + 1 ))
free=$(df -m "$TARGET" | awk 'NR==2 {print $4}')
echo "need about $need MB, $free MB free on $TARGET"
[ "$free" -gt "$need" ] || { echo "not enough space" >&2; exit 1; }
run cp "$FW/$DTB" "$TARGET/$DTB"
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
echo "done. Eject the card, put it in the Pi 5, connect the serial cable (docs/hardware-bringup-pi5.md)."
