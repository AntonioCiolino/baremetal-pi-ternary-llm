#!/bin/sh
# Pi 5 card with the kernel-side SD model loader (macOS). Supersedes prep-sd-pi5-multi.sh.
#
#   scripts/prep-sd-pi5-card.sh /dev/diskN [--model STEM:FILE ...] [--boot-model FILE] [--ram-mb N]
#                                          [--dry-run] [--yes]
#
# Writes one FAT32 boot partition (the card must already have exactly that: an MBR with a FAT32
# partition, mounted; this script never formats or partitions):
#   kernel8.img config.txt bcm2712-rpi-5-b.dtb  + the boot model as initramfs   (scripts/prep-sd-pi5.sh)
#   /MODELS/STEM.BIN [STEM.B01 STEM.B02 ...]     one model per STEM (8.3 upper-case name); a file larger
#                                                than 1 GiB is written as 1 GiB pieces (STEM.BIN = piece 0)
#   /MODELS/MODELS.TXT                           one `STEM [NAME]` line per model (order = /model order)
# The kernel reads /MODELS at boot and loads a model into RAM when /model asks for it
# (docs/hardware-bringup-pi5.md, section "SD model loader"). The pieces are read back and their checksum
# compared with the source.
#
# --model STEM:FILE[:NAME]   a card model. FILE is a path, or a name under /Volumes/FastDisk/ai/bitnet-baremetal
#                     (".bin" added). STEM is at most 8 characters of A-Z 0-9 _ and is upper-cased on the
#                     card; the /model name is STEM in lower case unless NAME is given (up to 31 characters).
#                     Repeat it; the order is the /model order. Default list: coder7b chat4b coder15 chat17
#                     coder05 coder05i falcoder falcon3b falcon1b trilm560 trilm830 tinyllam (at most 16).
# --boot-model FILE   the small model the firmware loads as initramfs (default bitnet_b1_58-large, 221 MB;
#                     the firmware skips initramfs files of about 740 MB and more).
# --ram-mb N          passed to prep-sd-pi5.sh (default 8128; 3072 on a 4 GB board).
# --dry-run           print the steps and the final card tree, write nothing.
# --yes               do not ask before writing.
# Other options starting with - are passed on to prep-sd-pi5.sh (e.g. --led-diag, --no-hdr-uart).
#
# Refuses anything diskutil does not report as removable Secure Digital media. Unverified on hardware.
set -e
cd "$(dirname "$0")/.." || exit 1
FD=/Volumes/FastDisk/ai/bitnet-baremetal
PIECE=1073741824                 # 1 GiB, a multiple of 2 MiB
DISK=$1; [ $# -gt 0 ] && shift
case $DISK in /dev/disk[0-9]*) ;; *) sed -n '2,29p' "$0"; exit 2 ;; esac
MODELS=""; BOOT=$FD/bitnet_b1_58-large.bin; DRY=0; YES=0; PASS=""; RAM=""
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODELS="$MODELS${MODELS:+
}$2"; shift 2 ;;
        --boot-model) BOOT=$2; shift 2 ;;
        --ram-mb) RAM=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --yes) YES=1; shift ;;
        -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
        -*) PASS="$PASS $1"; shift ;;
        *) echo "unexpected argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$MODELS" ] || MODELS="coder7b:Qwen2.5-Coder-7B
chat4b:Qwen3-4B-Instruct-2507
coder15:Qwen2.5-Coder-1.5B
chat17:Qwen3-1.7B
coder05:Qwen2.5-Coder-0.5B
coder05i:Qwen2.5-Coder-0.5B-Instruct
falcoder:Falcon-Coder-3B:falconcoder
falcon3b:Falcon-E-3B-Instruct
falcon1b:Falcon-E-1B-Instruct
trilm560:TriLM_560M
trilm830:TriLM_830M
tinyllam:TinyLlama-1.1B-Chat:tinyllama"
[ -z "$RAM" ] || case $RAM in ''|*[!0-9]*) echo "--ram-mb must be a number" >&2; exit 2 ;; esac
resolve() { case $1 in */*|*.bin) echo "$1" ;; *) echo "$FD/$1.bin" ;; esac; }
sz() { wc -c < "$1" | tr -d ' '; }
# 1. media checks (same as prep-sd-pi5-multi.sh)
info=$(diskutil info "$DISK" 2>/dev/null) || { echo "$DISK: diskutil does not know this disk; refusing" >&2; exit 1; }
echo "$info" | grep -q "Protocol: *Secure Digital" || { echo "$DISK is not an SD card; refusing" >&2; exit 1; }
echo "$info" | grep -q "Removable Media: *Removable" || { echo "$DISK is not removable; refusing" >&2; exit 1; }
# 2. models: names, files, sizes
N=0; PLAN=""; STEMS=""
while IFS= read -r nf; do
    [ -n "$nf" ] || continue
    name=${nf%%:*}; rest=${nf#*:}; file=$(resolve "${rest%%:*}")
    disp=$name; case $rest in *:*) disp=${rest#*:} ;; esac
    [ "$name" != "$nf" ] || { echo "--model needs STEM:FILE, got $nf" >&2; exit 2; }
    stem=$(echo "$name" | tr 'a-z' 'A-Z')
    case $stem in ''|*[!A-Z0-9_]*) echo "bad STEM $name (A-Z 0-9 _ only)" >&2; exit 2 ;; esac
    [ ${#stem} -le 8 ] || { echo "STEM $name is longer than 8 characters (8.3 name)" >&2; exit 2; }
    case " $STEMS " in *" $stem "*) echo "duplicate STEM $stem" >&2; exit 2 ;; esac
    [ -f "$file" ] || { echo "missing $file" >&2; exit 1; }
    STEMS="$STEMS $stem"; N=$((N + 1))
    PLAN="$PLAN${PLAN:+
}$stem|$disp|$file|$(sz "$file")"
done <<EOF
$MODELS
EOF
[ "$N" -le 16 ] || { echo "at most 16 models (the kernel reads 16 /MODELS entries)" >&2; exit 2; }
[ -f "$BOOT" ] || { echo "missing boot model $BOOT" >&2; exit 1; }
echo "$info" | grep -E "Device / Media Name|Disk Size"
# 3. the plan
tree() {
    echo "card tree:"
    echo "  kernel8.img  config.txt  bcm2712-rpi-5-b.dtb  $(basename "$BOOT") (initramfs, $(sz "$BOOT") bytes)"
    echo "  MODELS/"
    echo "$PLAN" | while IFS='|' read -r stem name file size; do
        np=$(( (size + PIECE - 1) / PIECE )); [ "$np" -ge 1 ] || np=1
        parts="$stem.BIN"; k=1
        while [ $k -lt $np ]; do parts="$parts $stem.B$(printf '%02d' $k)"; k=$((k + 1)); done
        echo "    $parts   ($size bytes, /model name $name)"
    done
    echo "    MODELS.TXT"
}
echo "plan:"
echo "  1. scripts/prep-sd-pi5.sh <boot partition> --model $BOOT --ram-mb ${RAM:-8128}$PASS   (kernel, config, DTB, initramfs)"
echo "  2. mkdir <boot partition>/MODELS"
echo "  3. copy each model as 1 GiB pieces STEM.BIN, STEM.B01, ... (dd, 1 MiB blocks)"
echo "  4. write MODELS.TXT"
echo "  5. re-read the pieces and compare shasum with the source files"
tree
need=$(sz "$BOOT")
for s in $(echo "$PLAN" | cut -d'|' -f4); do need=$((need + s)); done
echo "bytes to write: $need"
if [ $DRY = 1 ]; then echo "dry run: nothing written"; exit 0; fi
# 4. the mounted FAT32 partition
part=${DISK}s1
pi=$(diskutil info "$part" 2>/dev/null) || { echo "$part not found: the card needs an MBR with one FAT32 partition" >&2; exit 1; }
echo "$pi" | grep -q "Type (Bundle): *msdos" || { echo "$part is not FAT; refusing" >&2; exit 1; }
MNT=$(echo "$pi" | sed -n 's/^ *Mount Point: *//p')
[ -n "$MNT" ] && [ -d "$MNT" ] || { echo "$part is not mounted (diskutil mount $part)" >&2; exit 1; }
free=$(df -k "$MNT" | awk 'NR==2 {print $4 * 1024}')
[ "$free" -ge "$need" ] || { echo "$MNT has $free bytes free, need $need" >&2; exit 1; }
if [ $YES = 0 ]; then
    printf 'write to %s (%s); existing files with these names are overwritten. type yes: ' "$part" "$MNT"; read -r a
    [ "$a" = yes ] || { echo "aborted"; exit 1; }
fi
# 5. boot files and the initramfs model
# shellcheck disable=SC2086
./scripts/prep-sd-pi5.sh "$MNT" --model "$BOOT" --ram-mb "${RAM:-8128}" $PASS
# 6. models
mkdir -p "$MNT/MODELS"
TXT=$(mktemp)
echo "# generated by scripts/prep-sd-pi5-card.sh: STEM [NAME], order = /model order" > "$TXT"
echo "$PLAN" | while IFS='|' read -r stem name file size; do
    np=$(( (size + PIECE - 1) / PIECE )); [ "$np" -ge 1 ] || np=1
    k=0
    while [ $k -lt $np ]; do
        if [ $k = 0 ]; then out="$MNT/MODELS/$stem.BIN"; else out="$MNT/MODELS/$stem.B$(printf '%02d' $k)"; fi
        echo "copy $stem piece $((k + 1))/$np"
        dd if="$file" of="$out" bs=1048576 skip=$((k * 1024)) count=1024 2>/dev/null
        k=$((k + 1))
    done
    if [ "$name" = "$(echo "$stem" | tr 'A-Z' 'a-z')" ]; then echo "$stem" >> "$TXT"; else echo "$stem $name" >> "$TXT"; fi
done
cp "$TXT" "$MNT/MODELS/MODELS.TXT"; rm -f "$TXT"
dot_clean -m "$MNT" 2>/dev/null || true
sync
# 7. verify
bad=0
while IFS='|' read -r stem name file size; do
    np=$(( (size + PIECE - 1) / PIECE )); [ "$np" -ge 1 ] || np=1
    parts="$MNT/MODELS/$stem.BIN"; k=1
    while [ $k -lt $np ]; do parts="$parts $MNT/MODELS/$stem.B$(printf '%02d' $k)"; k=$((k + 1)); done
    # shellcheck disable=SC2086
    a=$(cat $parts | shasum -a 256 | cut -d' ' -f1); b=$(shasum -a 256 "$file" | cut -d' ' -f1)
    if [ "$a" = "$b" ]; then echo "$stem verified"; else echo "$stem MISMATCH" >&2; bad=1; fi
done <<EOF
$PLAN
EOF
[ $bad = 0 ] || exit 1
tree
echo "done. Eject with: diskutil eject $DISK"
