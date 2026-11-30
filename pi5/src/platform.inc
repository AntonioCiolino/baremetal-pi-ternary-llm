// Platform constants. Two targets, chosen by the build flags (the Zero 2 W lives in ../zero2w):
//   -DPLAT_PI5   Raspberry Pi 5 (BCM2712, 4x Cortex-A76), the default build. Hardware behaviour
//                is unverified.
//   -DPLAT_VIRT  the same code as PLAT_PI5 on QEMU "virt" (cortex-a76, virtualization=on): RAM at
//                0x40000000 and the PL011 at 0x09000000, MPIDR Aff0 = core number. This is the
//                emulator target, because QEMU has no raspi5 machine.
// Included by boot.S, mmu.S, smp.S, main.S, helper.S, vectors.S, faulttest.S and model.inc.
#ifndef PLATFORM_INC
#define PLATFORM_INC
#if defined(PLAT_PI5) && defined(PLAT_VIRT)
#error PLAT_PI5 and PLAT_VIRT are exclusive
#endif
#if !defined(PLAT_PI5) && !defined(PLAT_VIRT)
#error build with -DPLAT_PI5 or -DPLAT_VIRT (Makefile PLATFORM=pi5|virt)
#endif
#define PLAT_PSCI 1                 // Cortex-A76 class: PSCI wake, no spin table, no BCM2836 mailboxes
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
#endif
// Header UART (GPIO14 TX = pin 8, GPIO15 RX = pin 10) as a second console, src/hdruart.S.
// Pi 5: the PL011 UART0 inside the RP1 I/O chip, reached through PCIe (addresses are CPU
// addresses: RP1 bus 0x40000000 + x = CPU 0x1f00000000 + x). On unless -DHDR_OFF. QEMU virt has
// no RP1: the header console is built only for tests, as QEMU's second PL011 (-DHDR_TEST, or
// -DHDR_TEST_BAD / -DHDR_TEST_DOWN for the failure paths).
#if defined(PLAT_PI5)
#if !defined(HDR_OFF)
#define HDR_ENABLED 1
#endif
.equ RP1_BASE,      0x1f00000000    // L1 slot 124, mapped Device by mmu.S
.equ PCIE_RC_BASE,  0x1000120000    // pcie2 root complex registers (L1 slot 64)
.equ HDR_UART0_BASE, 0x1f00030000   // RP1 UART0 (PL011)
.equ HDR_IO_BANK0,  0x1f000d0000
.equ HDR_PADS_BANK0, 0x1f000f0000
.equ HDR_CLK_MAIN,  0x1f00018000
.equ HDR_SYSINFO,   0x1f00000000    // CHIP_ID at +0
#elif defined(PLAT_VIRT)
#if defined(HDR_TEST) || defined(HDR_TEST_BAD) || defined(HDR_TEST_ZERO) || defined(HDR_TEST_DOWN)
#if !defined(HDR_OFF)
#define HDR_ENABLED 1
#endif
#endif
.equ HDR_UART0_BASE, 0x09040000     // QEMU's second -serial
#endif
// SD card slot (src/sdhci.S). Pi 5: the SDHCI controller sdio1 (brcm,bcm2712-sdhci) at CPU
// 0x1000fff000 (rpi-6.12.y bcm2712.dtsi: soc@107c000000 ranges map child 0 to 0x1000000000, mmc@fff000)
// with the Broadcom config block 0x400 above it. Unverified on hardware. QEMU virt has no SD
// controller: the tests use `-device sdhci-pci` (machine option highmem-ecam=off), found by a small
// PCI shim: ECAM 0x3f000000, BAR0 programmed to 0x10000000 (both inside the 1 GB Device block at 0).
#if defined(PLAT_PI5)
.equ SD_BASE,       0x1000fff000
.equ SD_CFG,        0x1000fff400
#elif defined(PLAT_VIRT)
.equ SD_ECAM,       0x3f000000
.equ SD_PCI_BAR,    0x10000000
#endif
.equ SD_T_RESET,    100             // ms: software reset, command and data inhibit
.equ SD_T_CMD,      200             // ms: command complete
.equ SD_T_BUSY,     500             // ms: busy after a command, one data block, clock stable
.equ SD_T_ACMD41,   1000            // ms: card power-up loop
.equ HDR_SPIN,      100000          // bound for every header poll loop
// Default: the 8 GB Pi 5 (the user's board) minus the top 64 MB, left unmapped because the
// firmware may keep data near the top of RAM (unverified on hardware). RAM_MB_SET overrides it
// (scripts/prep-sd-pi5.sh --ram-mb, e.g. 3072 on a 4 GB board; MODEL_MAX then shrinks with it).
#ifdef RAM_MB_SET
.equ RAM_MB,      RAM_MB_SET
#else
.equ RAM_MB,      8128
#endif
// Model window: everything but the last 1 GiB, which holds the KV caches, scratch and tokenizer work
// areas of all loaded models (src/chat.S slots). On the default 8128 MB that is 7104 MiB of models
// (a 7B coder at 4 bits is about 4.3 GB, a 4B chat model about 2.3 GB). Floor 256 MiB for tiny
// RAM_MB_SET values.
.if (RAM_MB - 1024) < 256
.equ MODEL_MAX,   0x10000000        // 256 MiB
.else
.equ MODEL_MAX,   ((RAM_MB - 1024) << 20)
.endif
.equ L2_TABLES,   8                 // mmu.S: one L2 table per GB of RAM, up to 8 GB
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
