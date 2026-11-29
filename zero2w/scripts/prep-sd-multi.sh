#!/bin/sh
# Build a multi-model SD card for /model (macOS): ERASES the whole card, then writes four FAT32
# partitions, each a complete boot partition (firmware, kernel8.img, config.txt, model.bin) made
# by scripts/prep-sd.sh:
#   partition 1  PI1FALCON  Falcon-E-1B-Instruct   (default: cold boot and /model falcon)
#   partition 2  PI2BITNET  bitnet_b1_58-large     (/model bitnet = /reboot 2)
#   partition 3  PI3TRI560  TriLM_560M             (/model trilm560)
#   partition 5  PI4TRI830  TriLM_830M             (/model trilm830 = /reboot 5, rest of the card)
#   diskutil puts the 4th volume in an extended partition (MBR slot 4) as logical partition 5
#   (macOS shows it as diskNs5); /reboot 4 boots the empty extended slot and the LED blinks.
# /reboot N writes N into PM_RSTS; the Zero 2 W firmware then boots partition N of the card (the
# [partition=N] config.txt filter is not honoured there; a missing partition N hangs with the LED
# blinking until power-off). The partition table must match model_tab in src/helper.S.
#
#   scripts/prep-sd-multi.sh /dev/diskN [--yes] [prep-sd.sh options, e.g. --gpu-mem 32]
#   scripts/prep-sd-multi.sh --kernel-only [prep-sd.sh options, e.g. --no-throttle]
#
# --kernel-only does not erase: it runs prep-sd.sh --kernel-only on each of the four mounted
# partitions (/Volumes/PI1FALCON..PI4TRI830; mounts the rest of the card if one is missing), so only kernel8.img changes (config.txt too with
# --no-throttle); models are left alone. Stops if a partition is not mounted.
# Refuses anything that diskutil does not report as removable Secure Digital media.
set -e
cd "$(dirname "$0")/.." || exit 1
FD=/Volumes/FastDisk/ai/bitnet-baremetal
if [ "$1" = "--kernel-only" ]; then
    shift
    for v in PI1FALCON PI2BITNET PI3TRI560 PI4TRI830; do      # macOS sometimes leaves one unmounted
        [ -d "/Volumes/$v" ] && continue
        for w in PI1FALCON PI2BITNET PI3TRI560 PI4TRI830; do
            [ -d "/Volumes/$w" ] || continue
            d=$(diskutil info "/Volumes/$w" | sed -n 's/.*Part of Whole: *//p')
            [ -n "$d" ] && diskutil mountDisk "/dev/$d" >/dev/null && break
        done
        break
    done
    for v in PI1FALCON PI2BITNET PI3TRI560 PI4TRI830; do
        [ -d "/Volumes/$v" ] || { echo "/Volumes/$v not mounted; insert the multi-model card" >&2; exit 1; }
    done
    for v in PI1FALCON PI2BITNET PI3TRI560 PI4TRI830; do
        echo "== /Volumes/$v kernel"
        ./scripts/prep-sd.sh "/Volumes/$v" --kernel-only "$@"
    done
    sync
    disk=$(diskutil info /Volumes/PI1FALCON | sed -n 's/.*Part of Whole: *//p')
    echo "done. Eject with: diskutil eject /dev/$disk"
    exit 0
fi
DISK=$1; shift || true
YES=0
if [ "$1" = "--yes" ]; then YES=1; shift; fi
case $DISK in /dev/disk[0-9]*) ;; *) sed -n '2,15p' "$0"; exit 2 ;; esac
info=$(diskutil info "$DISK")
echo "$info" | grep -q "Protocol: *Secure Digital" || { echo "$DISK is not an SD card; refusing" >&2; exit 1; }
echo "$info" | grep -q "Removable Media: *Removable" || { echo "$DISK is not removable; refusing" >&2; exit 1; }
for m in Falcon-E-1B-Instruct bitnet_b1_58-large TriLM_560M TriLM_830M; do
    [ -f "$FD/$m.bin" ] || { echo "missing $FD/$m.bin" >&2; exit 1; }
done
echo "$info" | grep -E "Device / Media Name|Disk Size"
if [ $YES = 0 ]; then
    printf 'ERASE %s and write 4 model partitions? type yes: ' "$DISK"; read -r a
    [ "$a" = yes ] || { echo "aborted"; exit 1; }
fi
diskutil partitionDisk "$DISK" 4 MBR \
    FAT32 PI1FALCON 2G FAT32 PI2BITNET 2G FAT32 PI3TRI560 2G FAT32 PI4TRI830 R
for pair in PI1FALCON:Falcon-E-1B-Instruct PI2BITNET:bitnet_b1_58-large PI3TRI560:TriLM_560M PI4TRI830:TriLM_830M; do
    vol=/Volumes/${pair%%:*}; m=$FD/${pair#*:}.bin
    echo "== $vol <- $(basename "$m")"
    ./scripts/prep-sd.sh "$vol" --model "$m" "$@" > /tmp/prep-sd-multi.log 2>&1 || { cat /tmp/prep-sd-multi.log; exit 1; }
    cmp "$m" "$vol/model.bin" && echo "   model.bin verified"
    dot_clean -m "$vol" 2>/dev/null || true
done
sync
echo "done. Eject with: diskutil eject $DISK"
