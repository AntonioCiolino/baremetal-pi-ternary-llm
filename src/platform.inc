// Platform constants. One source tree, three targets, chosen by the build flags:
//   (none)       Raspberry Pi Zero 2 W (BCM2710A1, 4x Cortex-A53), the default, values as ever
//   -DPLAT_PI5   Raspberry Pi 5 (BCM2712, 4x Cortex-A76). Hardware behaviour is unverified.
//   -DPLAT_VIRT  the same code as PLAT_PI5 on QEMU "virt" (cortex-a76, virtualization=on): RAM at
//                0x40000000 and the PL011 at 0x09000000, MPIDR Aff0 = core number. This is the
//                emulator target, because QEMU has no raspi5 machine.
// Included by boot.S, mmu.S, smp.S, main.S, helper.S, vectors.S, faulttest.S and model.inc.
#ifndef PLATFORM_INC
#define PLATFORM_INC
#if defined(PLAT_PI5) && defined(PLAT_VIRT)
#error PLAT_PI5 and PLAT_VIRT are exclusive
#endif
#if defined(PLAT_PI5) || defined(PLAT_VIRT)
#define PLAT_PSCI 1                 // Cortex-A76 class: PSCI wake, no spin table, no BCM2836 mailboxes
#endif
// First byte of RAM, UART, device window, size of RAM, where the model file sits.
#if defined(PLAT_VIRT)
.equ RAM_BASE,    0x40000000
.equ UART_BASE,   0x09000000
.equ DEV_BASE,    0x00000000        // 1 GB Device block holding the UART
.equ PSCI_AFF_SHIFT, 0              // MPIDR of core n: n
#elif defined(PLAT_PI5)
.equ RAM_BASE,    0
.equ UART_BASE,   0x107d001000      // BCM2712 debug UART (PL011), unverified
.equ DEV_BASE,    0x1040000000      // 1 GB Device block, covers UART_BASE
.equ PSCI_AFF_SHIFT, 8              // MPIDR of core n: n << 8 (Aff1)
#else
.equ RAM_BASE,    0
.equ UART_BASE,   0x3F201000
#endif
#ifdef PLAT_PSCI
// Default: the 8 GB Pi 5 (the user's board) minus the top 64 MB, left unmapped because the
// firmware may keep data near the top of RAM (unverified on hardware). RAM_MB_SET overrides it
// (scripts/prep-sd-pi5.sh --ram-mb, e.g. 3072 on a 4 GB board; MODEL_MAX then shrinks with it).
#ifdef RAM_MB_SET
.equ RAM_MB,      RAM_MB_SET
#else
.equ RAM_MB,      8128
#endif
// Model window: everything but the last 2 GiB (KV cache and scratch), at most 6 GiB, so a 7B
// model at 4 bits (about 4.3 GB) fits on 8 GB with room for a long context.
.if (RAM_MB - 2048) > 6144
.equ MODEL_MAX,   0x180000000       // 6 GiB
.else
.equ MODEL_MAX,   ((RAM_MB - 2048) << 20)
.endif
.equ L2_TABLES,   8                 // mmu.S: one L2 table per GB of RAM, up to 8 GB
#else
// GPU_MEM_MB must equal gpu_mem in boot/config.txt (tests/run-faulttests.sh checks it).
#ifdef GPU_MEM_MB_SET                // scripts/prep-sd.sh --gpu-mem 32
.equ GPU_MEM_MB,  GPU_MEM_MB_SET
#else
.equ GPU_MEM_MB,  16
#endif
.equ RAM_MB,      (512 - GPU_MEM_MB)
.equ MODEL_MAX,   0x1D000000        // 464 MiB: Falcon-E-1B (int4 embedding/head) is about 453 MiB
#endif
.equ RAM_END,     (RAM_BASE + (RAM_MB << 20))
.equ MODEL_BASE,  (RAM_BASE + 0x00800000)
// Core number of this core into \reg (x register): MPIDR Aff0, or Aff1 on the Pi 5.
.macro CORE_ID reg
    mrs     \reg, mpidr_el1
#ifdef PLAT_PI5
    ubfx    \reg, \reg, #8, #2
#else
    and     \reg, \reg, #3
#endif
.endm
// PSCI call (function in x0, arguments x1-x3). QEMU virt with virtualization=on uses smc;
// -DPSCI_HVC selects hvc if a platform wants it.
.macro PSCI_CALL
#ifdef PSCI_HVC
    hvc     #0
#else
    smc     #0
#endif
.endm
#endif
