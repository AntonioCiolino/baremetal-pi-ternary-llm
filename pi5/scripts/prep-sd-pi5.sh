#!/bin/sh
# Prepare the FAT boot partition of an SD card for the Raspberry Pi 5 (unverified on hardware).
#
#   scripts/prep-sd-pi5.sh TARGET [--model FILE [--model FILE ...] | --no-model] [--split MB]
#                                 [--ram-mb N] [--single-core] [--no-hdr-uart] [--dry-run]
#
# TARGET is the mounted FAT boot partition (e.g. /Volumes/BOOT on macOS) or any empty folder
# (to stage the files and copy them yourself). The card must already have one FAT32 partition;
# this script never formats, partitions or deletes anything. It writes only these files:
#   kernel8.img config.txt bcm2712-rpi-5-b.dtb    (kernel, config, device tree)
#   model.bin, or m0 m1 m2 ... with --split       (model)
#   model0.bin model1.bin ...                     (several --model options: one file per model)
# and overwrites them if they are already there. The Pi 5 firmware is in the SPI EEPROM, so no
# bootcode.bin / start*.elf / fixup*.dat are copied. The DTB comes from github.com/raspberrypi/firmware
# (branch stable, boot/) and is cached in build/firmware-pi5.
#
# --model FILE   packed model (default: TinyLlama-1.1B-Chat.bin on FastDisk). Repeat it to put
#                several models on the card (up to 8, e.g. a chat and a coder model): each file is
#                zero padded to a multiple of 2 MiB on the card, written as m0.bin, m1.bin, ...
#                and listed in one initramfs line; the kernel finds them back to back and /model
#                switches between them (docs/commands.md). Not combinable with --split.
#                --no-model: banner and self-test only (bring-up stage 1).
# --split MB     write the model as m0, m1, ... of at most MB megabytes and list them in one
#                initramfs line (the firmware concatenates them). The line must stay under 80 characters.
# --pin-test     GPIO14 toggle test: LED off 1 s, LED on 10 s while pin 8 toggles 10 ms / 10 ms (src/pintest.S).
# --hdr-diag     header UART diagnostic: software serial at 9600 on pin 8 (src/hdrdiag.S).
# --sets-inc F --set-current N   multi-set card (scripts/prep-sd-pi5-multi.sh): F is a sets.inc file
#                built into the kernel: slot_names (this partition's models, in --model order) and
#                set_tab {name, partition} for the other partitions. N = this partition's /reboot number.
# --led-diag     blink the green ACT LED at each boot stage (src/leddiag.S): bring-up without a console.
# --ram-mb N     RAM the kernel uses, rebuilt with -DRAM_MB_SET=N (default 8128: an 8 GB board minus 64 MB; use 3072 on a 4 GB board).
# --single-core  build with -DSINGLE_CORE (timing comparison only).
# --no-hdr-uart  no header UART console (pins 8/10): builds with -DHDR_OFF and leaves pciex4_reset=0 out of
#                config.txt. Default: the kernel also uses the 40-pin header UART (docs/hardware-bringup-pi5.md).
# --dry-run      print what would be written.
set -e
cd "$(dirname "$0")/.." || exit 1
FD=/Volumes/FastDisk/ai/bitnet-baremetal
MODELS=""; NOMODEL=0
SETCUR=""; SETSINC=""
SPLIT=0; RAM=8128; CFLAGS=""; DRY=0; TARGET=""; HDR=1
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODELS="$MODELS${MODELS:+
}$2"; shift 2 ;;
        --set-current) SETCUR=$2; shift 2 ;;
        --sets-inc) SETSINC=$2; shift 2 ;;
        --no-model) NOMODEL=1; shift ;;
        --split) SPLIT=$2; shift 2 ;;
        --ram-mb) RAM=$2; shift 2 ;;
        --single-core) CFLAGS="$CFLAGS -DSINGLE_CORE"; shift ;;
        --led-diag) CFLAGS="$CFLAGS -DLED_DIAG"; shift ;;
        --hdr-diag) CFLAGS="$CFLAGS -DHDR_DIAG"; shift ;;
        --pin-test) CFLAGS="$CFLAGS -DPIN_TEST"; shift ;;
        --no-hdr-uart) HDR=0; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) TARGET=$1; shift ;;
    esac
done
[ -n "$TARGET" ] || { sed -n '2,34p' "$0"; exit 2; }
[ -d "$TARGET" ] || { echo "not a directory: $TARGET (mount the SD card's boot partition first)" >&2; exit 1; }
case $RAM in ''|*[!0-9]*) echo "--ram-mb must be a number" >&2; exit 2 ;; esac
case $SPLIT in ''|*[!0-9]*) echo "--split must be a number" >&2; exit 2 ;; esac
[ $NOMODEL = 1 ] && MODELS=""
[ $NOMODEL = 0 ] && [ -z "$MODELS" ] && MODELS=$FD/TinyLlama-1.1B-Chat.bin
NMODELS=0
if [ -n "$MODELS" ]; then
    while IFS= read -r m; do
        [ -f "$m" ] || { echo "model not found: $m" >&2; exit 1; }
        NMODELS=$((NMODELS + 1))
    done <<EOF
$MODELS
EOF
fi
[ "$NMODELS" -le 32 ] || { echo "at most 32 models (MODEL_SLOTS)" >&2; exit 2; }
[ "$NMODELS" -le 1 ] || [ "$SPLIT" = 0 ] || { echo "--split cannot be combined with several --model" >&2; exit 2; }
MODEL=""; [ "$NMODELS" = 1 ] && MODEL=$MODELS
FATMAX=4294967295             # FAT32 file size limit (4 GiB - 1)
PART1=2147483648              # a larger model is written as m<i>.bin (exactly 2 GiB) + m<i>b.bin (the rest)
MULTI=0; [ "$NMODELS" -gt 1 ] && MULTI=1
if [ "$NMODELS" = 1 ] && [ "$SPLIT" = 0 ] && [ "$(wc -c < "$MODEL" | tr -d ' ')" -gt "$FATMAX" ]; then MULTI=1; fi
pad2m() { echo $(( ($1 + 2097151) / 2097152 * 2097152 )); }      # size rounded up to a multiple of 2 MiB
case $TARGET in
    /Volumes/*)
        fs=$(diskutil info "$TARGET" 2>/dev/null | sed -n 's/^ *Type (Bundle): *//p')
        if [ "$fs" != "msdos" ]; then
            echo "$TARGET is not a FAT volume (diskutil says '$fs'); refusing" >&2; exit 1
        fi ;;
esac
run() { if [ $DRY = 1 ]; then echo "  would: $*"; else "$@"; fi; }
# 1. Device tree (cached)
FW=${PI5_FW_DIR:-build/firmware-pi5}      # PI5_FW_DIR, PI5_BUILD: overrides for tests
URL=https://github.com/raspberrypi/firmware/raw/stable/boot
DTB=bcm2712-rpi-5-b.dtb
mkdir -p "$FW"
if [ ! -s "$FW/$DTB" ]; then
    echo "download $DTB"
    curl -fsSL "$URL/$DTB" -o "$FW/$DTB.tmp" && mv "$FW/$DTB.tmp" "$FW/$DTB"
fi
# 2. Kernel
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$(brew --prefix lld 2>/dev/null)/bin:$PATH"
B=${PI5_BUILD:-build/sd-pi5}
[ $HDR = 0 ] && CFLAGS="$CFLAGS -DHDR_OFF"
if [ -n "$SETSINC" ]; then
    [ -f "$SETSINC" ] && [ "$(basename "$SETSINC")" = sets.inc ] || { echo "--sets-inc must name an existing sets.inc" >&2; exit 2; }
    CFLAGS="$CFLAGS -DHAVE_SETS -DSET_CURRENT=${SETCUR:-0} -I$(cd "$(dirname "$SETSINC")" && pwd)"
fi
rm -rf "$B"
make PLATFORM=pi5 BUILD=$B EXTRA_CFLAGS="-DRAM_MB_SET=$RAM $CFLAGS" >/dev/null
MB=$(make -s PLATFORM=pi5 BUILD=$B print-consts | sed -n 's/^MODEL_BASE=//p')
MAXB=$(make -s PLATFORM=pi5 BUILD=$B print-consts | sed -n 's/^MODEL_MAX=//p')
[ -n "$MB" ] || { echo "cannot read MODEL_BASE from make print-consts" >&2; exit 1; }
MB=$(printf '0x%08x' "$MB")
echo "kernel8.img: $(wc -c < $B/kernel8.img | tr -d ' ') bytes, ram_mb=$RAM, ${CFLAGS:-4 cores}, MODEL_BASE=$MB"
MODELBYTES=0                  # bytes on the card: with several models, each padded to 2 MiB (all but the last)
if [ -n "$MODELS" ]; then
    i=0
    while IFS= read -r m; do
        sz=$(wc -c < "$m" | tr -d ' ')
        i=$((i + 1))
        [ "$i" -lt "$NMODELS" ] && sz=$(pad2m "$sz")
        MODELBYTES=$((MODELBYTES + sz))
    done <<EOF
$MODELS
EOF
    if [ -n "$MAXB" ] && [ "$MODELBYTES" -gt "$(printf '%d' "$MAXB")" ]; then
        echo "models are $MODELBYTES bytes, larger than MODEL_MAX $MAXB" >&2; exit 1
    fi
fi
# 3. config.txt (from boot/config-pi5.txt; the initramfs line is generated)
NAMES=""
if [ "$MULTI" = 1 ]; then
    i=0
    while IFS= read -r m; do
        NAMES="$NAMES${NAMES:+,}m$i.bin"
        [ "$(wc -c < "$m" | tr -d ' ')" -gt "$FATMAX" ] && NAMES="$NAMES,m${i}b.bin"
        i=$((i + 1))
    done <<EOF
$MODELS
EOF
elif [ -n "$MODEL" ]; then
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
    if [ $HDR = 1 ]; then
        sed -e '/^initramfs /d' -e '/^# Model file/d' boot/config-pi5.txt
    else
        sed -e '/^initramfs /d' -e '/^# Model file/d' -e '/^# \[hdr\]/d' -e '/^pciex4_reset/d' boot/config-pi5.txt
    fi
    if [ -n "$NAMES" ]; then
        echo "# Model, loaded by the firmware at MODEL_BASE (src/platform.inc). No '=' in this line."
        echo "initramfs $NAMES $MB"
    fi
} > "$B/config.txt"
if [ -n "$NAMES" ] && [ $(printf 'initramfs %s %s' "$NAMES" "$MB" | wc -c) -gt 79 ]; then
    echo "initramfs line longer than 80 characters; use a larger --split (or fewer models)" >&2; exit 1
fi
# 4. Space check, then copy
need=$(( ( $(cat "$FW/$DTB" "$B/kernel8.img" | wc -c) + MODELBYTES) / 1048576 + 1 ))
free=$(df -m "$TARGET" | awk 'NR==2 {print $4}')
echo "need about $need MB, $free MB free on $TARGET"
[ "$free" -gt "$need" ] || { echo "not enough space" >&2; exit 1; }
run cp "$FW/$DTB" "$TARGET/$DTB"
run cp "$B/kernel8.img" "$TARGET/kernel8.img"
run cp "$B/config.txt" "$TARGET/config.txt"
if [ "$MULTI" = 1 ]; then
    i=0
    while IFS= read -r m; do
        sz=$(wc -c < "$m" | tr -d ' ')
        last=m$i.bin
        if [ "$sz" -gt "$FATMAX" ]; then             # FAT32: first 2 GiB, then the rest, no gap between
            run dd if="$m" of="$TARGET/m$i.bin" bs=1048576 count=$((PART1 / 1048576)) 2>/dev/null
            run dd if="$m" of="$TARGET/m${i}b.bin" bs=1048576 skip=$((PART1 / 1048576)) 2>/dev/null
            last=m${i}b.bin
            rest=$((sz - PART1))
        else
            run cp "$m" "$TARGET/m$i.bin"
            rest=$sz
        fi
        if [ $((i + 1)) -lt "$NMODELS" ]; then       # zero pad so the next model starts on a 2 MiB boundary
            run dd if=/dev/null of="$TARGET/$last" bs=1 seek="$(pad2m "$rest")" count=0 2>/dev/null
        fi
        i=$((i + 1))
    done <<EOF
$MODELS
EOF
elif [ -n "$MODEL" ]; then
    if [ "$SPLIT" -gt 0 ]; then
        for p in "$B"/split/m*; do run cp "$p" "$TARGET/$(basename "$p")"; done
    else
        run cp "$MODEL" "$TARGET/model.bin"
    fi
fi
[ $DRY = 1 ] || sync
echo "config.txt:"; sed 's/^/  /' "$B/config.txt"
echo "done. Eject the card, put it in the Pi 5, connect the serial cable (docs/hardware-bringup-pi5.md)."
