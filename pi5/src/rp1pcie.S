// RP1 PCIe setup for the Pi 5 (PLAT_PI5). Called by hdr_init after the link-up check, before the
// first access to the RP1 window. Board result: with pciex4_reset=0 the firmware leaves the PCIe
// link up but RP1 does not answer at CPU 0x1f_0000_0000 (writes vanish, reads see all ones), the
// same as tnishinaga's pi5_hack report for an SD-card boot. This sets up what a bare-metal OS that
// uses RP1 sets up itself (sequence from Circle's bcmpciehostbridge.cpp and memorymap64.h, rsta2/circle,
// and the Linux pcie-brcmstb register layout; written from the register descriptions, no code copied):
//   1. outbound window 0: CPU 0x1f_0000_0000 .. +0xFFFFFFFC -> PCIe bus address 0
//   2. the root complex as a PCI bridge: secondary/subordinate bus 1, memory window, CRS visibility,
//      command = memory | bus master | parity | SERR
//   3. RP1 (bus 1, device 0, function 0): BAR0/1 = 0 (64-bit memory), BAR2/3 = 0x400000 (RP1 SRAM),
//      command = memory | bus master | parity | SERR
// Every step is idempotent, so it does no harm if the firmware already did it. The class codes read
// on the way are kept (rp1_rc_class, rp1_dev_class) for diagnostics. Unverified on hardware.
// Clobbers x0-x15; x19-x28 survive (hdr_init keeps its state there).
#include "platform.inc"
#if defined(PLAT_PI5) && defined(HDR_ENABLED)
.global rp1_pcie_setup
.global rp1_rc_class
.global rp1_dev_class
.equ RC,            PCIE_RC_BASE            // 0x10_0012_0000 (pcie2, the RP1 link)
.equ MISC,          0x4000                  // window registers relative to RC + MISC
.equ WIN0_LO,       0x0c
.equ WIN0_HI,       0x10
.equ WIN0_BASE_LIM, 0x70
.equ WIN0_BASE_HI,  0x80
.equ WIN0_LIM_HI,   0x84
.equ CFG_INDEX,     0x9000
.equ CFG_DATA,      0x8000
.equ PCI_CMD_VAL,   0x146                   // MEMORY 0x2 | MASTER 0x4 | PARITY 0x40 | SERR 0x100
.section .text
rp1_pcie_setup:
    stp     x29, x30, [sp, #-16]!
    ldr     x9, =RC
    ldr     x12, =(RC + MISC)
    // 1. outbound window 0. BASE_LIMIT: BASE [15:4] = cpu MB [11:0] (0x1F000 -> 0x000),
    //    LIMIT [31:20] = limit MB [11:0] (0x1FFFF -> 0xFFF); BASE_HI / LIMIT_HI [7:0] = MB >> 12 = 0x1F.
    mov     w1, #0
    str     w1, [x12, #WIN0_LO]
    str     w1, [x12, #WIN0_HI]
    ldr     w1, [x12, #WIN0_BASE_LIM]
    and     w1, w1, #0xF
    orr     w1, w1, #0xFFF00000
    str     w1, [x12, #WIN0_BASE_LIM]
    ldr     w1, [x12, #WIN0_BASE_HI]
    and     w1, w1, #~0xFF
    orr     w1, w1, #0x1F
    str     w1, [x12, #WIN0_BASE_HI]
    ldr     w1, [x12, #WIN0_LIM_HI]
    and     w1, w1, #~0xFF
    orr     w1, w1, #0x1F
    str     w1, [x12, #WIN0_LIM_HI]
    dsb     sy
    // 2. root complex config space (bus 0 = the RC registers themselves)
    ldr     w1, [x9, #0x08]         // class/revision
    ldr     x2, =rp1_rc_class
    str     w1, [x2]
    mov     w1, #16                 // cache line 64 bytes in dwords
    strb    w1, [x9, #0x0C]
    mov     w1, #1
    strb    w1, [x9, #0x19]         // secondary bus
    strb    w1, [x9, #0x1A]         // subordinate bus
    mov     w1, #0
    strh    w1, [x9, #0x20]         // memory base (bus address 0 >> 16)
    strh    w1, [x9, #0x22]         // memory limit
    mov     w1, #1
    strb    w1, [x9, #0x3E]         // bridge control: parity
    mov     w1, #0x10
    strb    w1, [x9, #(0xAC + 0x1C)]  // PCIe cap root control: CRS software visibility
    mov     w1, #PCI_CMD_VAL
    strh    w1, [x9, #0x04]
    dsb     sy
    // 3. RP1: config index = bus 1 << 20 (device 0, function 0), data window at CFG_DATA
    mov     w1, #(1 << 20)
    ldr     x10, =(RC + CFG_INDEX)
    str     w1, [x10]
    dsb     sy
    ldr     x11, =(RC + CFG_DATA)
    mov     x0, x11
    add     x0, x0, #0x08
    bl      hdr_rd32                // guarded: class/revision (0x020000xx expected)
    ldr     x2, =rp1_dev_class
    str     w0, [x2]
    cbnz    w1, 9f                  // config read aborted: leave it
    mov     w1, #16
    strb    w1, [x11, #0x0C]
    mov     w1, #4                  // BAR0: memory, 64-bit, bus address 0
    str     w1, [x11, #0x10]
    mov     w1, #0
    str     w1, [x11, #0x14]        // BAR1: upper half
    mov     w1, #0x400000
    str     w1, [x11, #0x18]        // BAR2: RP1 SRAM at 0x400000
    mov     w1, #0
    str     w1, [x11, #0x1C]        // BAR3
    mov     w1, #PCI_CMD_VAL
    strh    w1, [x11, #0x04]
    dsb     sy
9:  ldp     x29, x30, [sp], #16
    ret
.section .bss
.balign 8
rp1_rc_class:  .skip 8
rp1_dev_class: .skip 8
#endif
