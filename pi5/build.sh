#!/bin/sh
# Build build-pi5/kernel8.img (the Pi 5 SD-card kernel) on Linux or macOS. Extra args go to make (e.g. ./build.sh clean, ./build.sh test).
# On macOS install the tools with: brew install qemu llvm lld
# llvm and lld are keg-only, so their bin dirs are added to PATH here.
cd "$(dirname "$0")" || exit 1

if command -v brew >/dev/null 2>&1; then
  for f in llvm lld; do
    p=$(brew --prefix "$f" 2>/dev/null) && [ -d "$p/bin" ] && PATH="$p/bin:$PATH"
  done
  export PATH
fi

if ! command -v aarch64-none-elf-gcc >/dev/null 2>&1; then
  missing=""
  for t in clang ld.lld llvm-objcopy; do
    command -v "$t" >/dev/null 2>&1 || missing="$missing $t"
  done
  if [ -n "$missing" ]; then
    echo "build.sh: missing tools:$missing" >&2
    echo "Install with: brew install llvm lld (macOS), or install aarch64-none-elf-gcc." >&2
    exit 1
  fi
fi

command -v make >/dev/null 2>&1 || { echo "build.sh: make not found (macOS: xcode-select --install)" >&2; exit 1; }

make "$@" || exit $?
[ $# -eq 0 ] && echo "Built build-pi5/kernel8.img"
exit 0
