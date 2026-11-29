#!/bin/sh
# Development loop for the real Pi Zero 2 W without swapping the SD card: build the kernel, send it
# over the serial console to the card kernel's boot stub (src/sboot.S), then stay connected as the
# terminal (quit with Ctrl-]).
#
#   scripts/pi-run.sh [--port /dev/cu.usbmodemXXXX] [--partition N] [--no-reboot] [-- EXTRA_CFLAGS]
#
# Needs a card made by scripts/prep-sd.sh (serial boot is on by default). The kernel is built with
# the same defaults as the card (4 cores, GPU_MEM_MB 16); extra build flags go after "--", e.g.
#   scripts/pi-run.sh -- -DSINGLE_CORE
# --partition N: the card partition to reboot into (multi-model cards, scripts/prep-sd-multi.sh:
# 1 Falcon, 2 bitnet, 3 TriLM 560M, 4 TriLM 830M). Default: plain /reboot, which boots the
# card's default (first) partition. --no-reboot: do not send /reboot (power-cycle the board instead).
# Nothing is written to the card: the sent kernel runs until the next reset.
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
ARGS=""; FLAGS=""
while [ $# -gt 0 ]; do
    case $1 in
        --) shift; FLAGS="$*"; break ;;
        --port|--partition|--wait) ARGS="$ARGS $1 $2"; shift 2 ;;
        --no-reboot) ARGS="$ARGS $1"; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
B=build/pi-run
rm -rf $B
make BUILD=$B EXTRA_CFLAGS="-DSERIAL_BOOT $FLAGS" >/dev/null || exit 1
echo "built $B/kernel8.img ($(wc -c < $B/kernel8.img | tr -d ' ') bytes${FLAGS:+, $FLAGS})"
# shellcheck disable=SC2086
exec python3 tools/sboot.py $B/kernel8.img $ARGS
