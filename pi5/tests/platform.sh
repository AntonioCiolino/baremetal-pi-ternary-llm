# Sourced by the test scripts (run from the repository root). Chooses the target from the
# environment variable PLATFORM (default zero2w):
#   zero2w  QEMU raspi3b (BCM2837, closest to the Zero 2 W), kernel8.img
#   virt    QEMU virt, cortex-a76, 4 cores, EL2 start: runs the Pi 5 code (QEMU has no raspi5)
# Sets BD (build directory prefix), KEXT (kernel file extension), QEMU_MACHINE (machine and
# CPU arguments), QEMU_KERNEL_NOTE and the platform addresses RAM_BASE, RAM_END, MODEL_BASE,
# MODEL_MAX, JOB_ADDR, CHATCFG_ADDR (src/platform.inc, read through `make print-consts`).
# Child tools get TERN_QEMU_ARGS, TERN_MODEL_BASE and TERN_CFG_ADDR in the environment.
PLATFORM=${PLATFORM:-zero2w}
export PLATFORM
case $PLATFORM in
    zero2w) BD=build;      KEXT=img; QEMU_MACHINE="-M raspi3b" ;;
    virt)   BD=build-virt; KEXT=elf; QEMU_MACHINE="-M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G" ;;
    *) echo "tests/platform.sh: PLATFORM must be zero2w or virt (pi5 is built, not emulated)" >&2; exit 1 ;;
esac
eval "$(make -s print-consts | grep -E '^(RAM_BASE|RAM_END|MODEL_BASE|MODEL_MAX|JOB_ADDR|CHATCFG_ADDR)=')" \
    || { echo "tests/platform.sh: make print-consts failed" >&2; exit 1; }
for v in RAM_BASE RAM_END MODEL_BASE MODEL_MAX JOB_ADDR CHATCFG_ADDR; do
    eval "$v=\$(printf '0x%x' \$$v)"
done
hexadd() { printf '0x%x' $(($1 + $2)); }      # hexadd 0x1000 16
export TERN_QEMU_ARGS="$QEMU_MACHINE" TERN_MODEL_BASE="$MODEL_BASE" TERN_CFG_ADDR="$CHATCFG_ADDR"
