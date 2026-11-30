// SD card driver: SDHCI host controller, PIO, 512-byte blocks (task pi5-sd-loader, FEAT-002).
// Pi 5: the brcm,bcm2712-sdhci controller of the SD slot (SD_BASE, platform.inc). QEMU virt: a
// `-device sdhci-pci` found by a small PCI shim (the tests). Everything here is unverified on a Pi 5.
//
//   sd_init()                          -> w0 0 ok, else a code below
//   sd_read(x0 lba, x1 count, x2 dest) -> w0 0 ok, else a code below
//   sd_diag()                          prints the key registers (for the later /sd command)
// Both clobber x0-x17 and keep x19-x28.
// Codes: 1 no controller, 2 no card, 3 reset timeout, 4 clock not stable, 5 command timeout / no
// response, 6 inhibit or busy timeout, 7 command or data error / data timeout, 8 card power-up
// timeout (ACMD41), 9 card unusable (CMD8 mismatch), 10 request outside the card, 11 not initialised,
// 12 bad CSD.
// State (bss `sd_info`, 64 bytes): +0 base, +8 capacity in blocks, +16 ccs (1 = block addressing),
// +20 rca, +24 adopted, +28 inited, +32 last INT_STATUS of a failure, +36 base clock MHz, +40 csd version.
//
// Rules: registers are accessed with 32-bit loads and stores only (the SDHCI 8/16-bit registers are
// read and written as the aligned word that holds them); every wait is a cntvct_el0 deadline
// (SD_T_* in platform.inc), so nothing here can hang; a failed command resets the command and data
// lines. A read is split into commands of at most 2048 blocks (CMD18, auto CMD12), each tried up to 3 times.
// sd_init first tries to adopt what the firmware left (clock running, card present, card answers
// CMD3/CMD9/CMD7 and LBA 0 ends in 0x55AA; block addressing assumed unless the CSD is version 1), else
// does a full initialisation: reset, 3.3 V, 400 kHz, CMD0, CMD8, ACMD41 (HCS), CMD2, CMD3, CMD9, CMD7,
// ACMD6 4-bit, 25 MHz. No high-speed switch, no 1.8 V, no DMA.
// Test flags: -DSD_MUTATE=1 (no capacity check in sd_read), =2 (bytes of every word reversed).
#include "platform.inc"
.global sd_init
.global sd_read
.global sd_diag
.global sd_info
.global sd_resp
.global sd_delay_ms
// Register offsets.
.equ R_BLOCK,   0x04
.equ R_ARG,     0x08
.equ R_CMD,     0x0C                // TRANSFER_MODE low half, COMMAND high half
.equ R_RESP,    0x10
.equ R_BUF,     0x20
.equ R_PRES,    0x24
.equ R_HOST,    0x28                // HOST_CTRL byte 0, POWER byte 1
.equ R_CLK,     0x2C                // CLOCK_CONTROL half 0, TIMEOUT byte 2, SW_RESET byte 3
.equ R_INT,     0x30
.equ R_INTEN,   0x34
.equ R_SIG,     0x38
.equ R_CAPS,    0x40
.equ R_VER,     0xFC                // slot status half 0, version half 1
// Command flags (response type, CRC check, index check, data present).
.equ F_NONE,    0x00
.equ F_R1,      0x1A
.equ F_R1B,     0x1B
.equ F_R2,      0x09
.equ F_R3,      0x02
.equ F_R1D,     0x3A                // R1 with data
.section .text
// ---------------------------------------------------------------------------------------------
// sd_wait(x0 offset, w1 mask, w2 want, x3 ms) -> w0 0 ok / 1 timeout, w1 last value read.
// Waits until (reg & mask) == want, or (reg & mask) != 0 when want is 0xFFFFFFFF.
// Clobbers x0-x7, x17.
sd_wait:
    mrs     x4, cntfrq_el0
    mov     x5, #1000
    udiv    x4, x4, x5
    mul     x4, x4, x3
    mrs     x5, cntvct_el0
    add     x4, x4, x5              // deadline
    ldr     x17, =sd_info
    ldr     x17, [x17]
1:  ldr     w6, [x17, x0]
    and     w7, w6, w1
    cmn     w2, #1
    b.ne    2f
    cbnz    w7, 3f
    b       4f
2:  cmp     w7, w2
    b.eq    3f
4:  mrs     x5, cntvct_el0
    cmp     x5, x4
    b.lo    1b
    mov     w0, #1
    mov     w1, w6
    ret
3:  mov     w0, #0
    mov     w1, w6
    ret
// sd_delay_ms(x0 ms): busy wait. Clobbers x0-x3.
sd_delay_ms:
    mrs     x1, cntfrq_el0
    mov     x2, #1000
    udiv    x1, x1, x2
    mul     x1, x1, x0
    mrs     x2, cntvct_el0
    add     x1, x1, x2
1:  mrs     x2, cntvct_el0
    cmp     x2, x1
    b.lo    1b
    ret
// sd_reset(w0 mask in the SW_RESET byte: 1 all, 2 cmd, 4 dat) -> w0 0 ok / 3 timeout.
// Clobbers x0-x7, x17.
sd_reset:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     w19, w0
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w1, [x17, #R_CLK]
    and     w1, w1, #0x00FFFFFF
    orr     w1, w1, w19, lsl #24
    str     w1, [x17, #R_CLK]
    mov     x0, #R_CLK
    lsl     w1, w19, #24
    mov     w2, #0
    mov     x3, #SD_T_RESET
    bl      sd_wait
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// sd_clock(w0 Hz): sets the SD clock from the capabilities base clock (divisor is a power of two).
// -> w0 0 ok / 4 clock not stable. Clobbers x0-x9, x17.
sd_clock:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     w19, w0
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w0, [x17, #R_CAPS]
    ubfx    w0, w0, #8, #8          // base clock MHz
    cbnz    w0, 1f
    mov     w0, #50                 // not reported: assume 50 MHz
1:  ldr     x1, =sd_info
    str     w0, [x1, #36]
    mov     w3, #1000
    mul     w3, w3, w0              // kHz
    mov     w4, #1000
    mul     w3, w3, w4              // Hz
    mov     w5, #0                  // divisor field d (SD clock = base / (2 d), d = 0: base)
    cmp     w3, w19
    b.ls    3f
    mov     w5, #1
2:  lsl     w6, w5, #1
    udiv    w6, w3, w6
    cmp     w6, w19
    b.ls    3f
    cmp     w5, #512
    b.hs    3f
    lsl     w5, w5, #1
    b       2b
3:  ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w1, [x17, #R_CLK]       // stop the SD clock first (bit 2), keep the timeout byte
    and     w1, w1, #0x00FF0000
    str     w1, [x17, #R_CLK]
    and     w6, w5, #0xFF
    lsl     w6, w6, #8
    ubfx    w7, w5, #8, #2
    lsl     w7, w7, #6
    orr     w6, w6, w7
    orr     w6, w6, #1              // internal clock enable
    mov     w7, #0x000E0000         // data timeout counter TMCLK * 2^27
    orr     w6, w6, w7
    str     w6, [x17, #R_CLK]
    mov     x0, #R_CLK
    mov     w1, #2
    mov     w2, #2
    mov     x3, #SD_T_BUSY
    bl      sd_wait
    cbnz    w0, 9f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w6, [x17, #R_CLK]
    orr     w6, w6, #4              // SD clock enable
    str     w6, [x17, #R_CLK]
    mov     w0, #0
    b       8f
9:  mov     w0, #4
8:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// sd_cmd(w0 index, w1 flags, w2 argument, w3 transfer mode) -> w0 0 ok / 5 / 6 / 7.
// The response words are left in sd_resp. A failed command resets the command and data lines.
// Clobbers x0-x9, x17.
sd_cmd:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    lsl     w19, w0, #8
    orr     w19, w19, w1            // command register
    mov     w20, w2                 // argument
    mov     w21, w3                 // transfer mode
    mov     w22, w1                 // flags
    mov     x0, #R_PRES
    mov     w1, #3                  // command and data inhibit
    mov     w2, #0
    mov     x3, #SD_T_RESET
    bl      sd_wait
    cbz     w0, 1f
    mov     w0, #6
    b       90f
1:  ldr     x17, =sd_info
    ldr     x17, [x17]
    mov     w0, #-1
    str     w0, [x17, #R_INT]       // clear every status bit
    str     w20, [x17, #R_ARG]
    lsl     w0, w19, #16
    orr     w0, w0, w21
    str     w0, [x17, #R_CMD]       // command + transfer mode: the write starts the command
    mov     x0, #R_INT
    mov     w1, #0x8001
    mov     w2, #-1
    mov     x3, #SD_T_CMD
    bl      sd_wait
    cbnz    w0, 91f                 // timeout
    tst     w1, #0x8000
    b.eq    2f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    str     w1, [x17, #32]
    tst     w1, #0x10000            // command timeout error
    mov     w0, #7
    mov     w2, #5
    csel    w0, w2, w0, ne
    b       90f
91: mov     w0, #5
    b       90f
2:  ldr     x17, =sd_info
    ldr     x17, [x17]
    mov     w0, #1
    str     w0, [x17, #R_INT]       // clear command complete
    ldr     x5, =sd_resp
    ldr     w0, [x17, #(R_RESP + 0)]
    ldr     w1, [x17, #(R_RESP + 4)]
    ldr     w2, [x17, #(R_RESP + 8)]
    ldr     w3, [x17, #(R_RESP + 12)]
    stp     w0, w1, [x5]
    stp     w2, w3, [x5, #8]
    and     w0, w22, #3
    cmp     w0, #3
    b.ne    3f
    mov     x0, #R_PRES             // response with busy: wait for the data line to free up
    mov     w1, #2
    mov     w2, #0
    mov     x3, #SD_T_BUSY
    bl      sd_wait
    cbz     w0, 4f
    mov     w0, #6
    b       90f
4:  ldr     x17, =sd_info
    ldr     x17, [x17]
    mov     w0, #2
    str     w0, [x17, #R_INT]
3:  mov     w0, #0
    b       99f
90: mov     w19, w0
    mov     w0, #6                  // command and data lines
    bl      sd_reset
    mov     w0, w19
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret
// sd_cmdr: sd_cmd with up to 3 tries.
sd_cmdr:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     w19, w0
    mov     w20, w1
    mov     w21, w2
    mov     w22, w3
    mov     w23, #3
1:  mov     w0, w19
    mov     w1, w20
    mov     w2, w21
    mov     w3, w22
    bl      sd_cmd
    cbz     w0, 2f
    subs    w23, w23, #1
    b.ne    1b
2:  ldr     x23, [sp, #48]
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret
// sd_acmd(w0 index, w1 flags, w2 argument): CMD55 with the card's RCA, then the command. -> w0 code.
sd_acmd:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     w19, w0
    mov     w20, w1
    mov     w21, w2
    mov     w0, #55
    mov     w1, #F_R1
    ldr     x2, =sd_info
    ldr     w2, [x2, #20]
    lsl     w2, w2, #16
    mov     w3, #0
    bl      sd_cmd
    cbnz    w0, 1f
    mov     w0, w19
    mov     w1, w20
    mov     w2, w21
    mov     w3, #0
    bl      sd_cmd
1:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// sd_csd() -> w0 0 ok / 12: capacity, csd version and (when not set by ACMD41) nothing else from sd_resp
// (the CSD as left by CMD9, response words 0-3 = CSD bits 127:8 shifted down by 8).
sd_csd:
    ldr     x5, =sd_resp
    ldp     w0, w1, [x5]
    ldp     w2, w3, [x5, #8]
    ubfx    w4, w3, #22, #2         // CSD_STRUCTURE
    ldr     x6, =sd_info
    str     w4, [x6, #40]
    cbnz    w4, 1f
    // version 1: (C_SIZE + 1) << (C_SIZE_MULT + 2) << READ_BL_LEN blocks of bytes
    ubfx    w7, w2, #8, #4          // READ_BL_LEN
    lsr     w8, w1, #22             // C_SIZE bits 11:2 ...
    and     w9, w2, #3
    orr     w8, w8, w9, lsl #10     // ... plus bits 1:0 from word 2: bits 9:0 of the field are in word 1[31:22]
    ubfx    w9, w1, #7, #3          // C_SIZE_MULT
    cmp     w7, #9
    b.lo    9f
    add     w8, w8, #1
    add     w9, w9, #2
    add     w9, w9, w7
    sub     w9, w9, #9              // shift to 512-byte blocks
    lsl     x8, x8, x9
    str     x8, [x6, #8]
    mov     w0, #0
    ret
1:  cmp     w4, #1
    b.ne    9f
    ubfx    w7, w1, #8, #22         // C_SIZE
    add     x7, x7, #1
    lsl     x7, x7, #10             // 512 KiB per unit = 1024 blocks
    str     x7, [x6, #8]
    mov     w0, #0
    ret
9:  mov     w0, #12
    ret
// ---------------------------------------------------------------------------------------------
// sd_probe() -> w0 0 found (sd_info base set) / 1 none. QEMU virt: the PCI shim, silent.
// Pi 5: the fixed base; a guarded read when the header-UART guard exists. Prints "SD: no controller".
// The shim reads the low ECAM at 0x3f000000, which exists only on a machine started with highmem-ecam=off; on a plain
// virt that read aborts. So the shim is built only into test kernels that ask for it (-DSD_PCI, SD_TEST, FAT_TEST); every
// other virt kernel (the other suites, scripts/run-chat.sh) reports "no controller" without touching the bus.
sd_probe:
#if defined(PLAT_VIRT) && !defined(SD_PCI) && !defined(SD_TEST) && !defined(FAT_TEST)
    mov     w0, #1
    ret
#elif defined(PLAT_VIRT)
    ldr     x0, =SD_ECAM
    mov     w1, #0
    ldr     w4, =0x00071b36         // device 0x0007 (sdhci-pci), vendor 0x1b36 (Red Hat / QEMU)
1:  lsl     x2, x1, #15
    add     x2, x0, x2
    ldr     w3, [x2]
    cmp     w3, w4
    b.eq    2f
    add     w1, w1, #1
    cmp     w1, #32
    b.lo    1b
    mov     w0, #1
    ret
2:  ldr     w3, =SD_PCI_BAR
    str     w3, [x2, #0x10]         // BAR0
    str     wzr, [x2, #0x14]
    mov     w3, #6                  // memory space + bus master
    str     w3, [x2, #4]
    dsb     sy
    ldr     x2, =SD_PCI_BAR
    ldr     w3, [x2, #R_VER]
    cbz     w3, 3f
    cmn     w3, #1
    b.eq    3f
    ldr     x4, =sd_info
    str     x2, [x4]
    mov     w0, #0
    ret
3:  mov     w0, #1
    ret
#else
    stp     x29, x30, [sp, #-16]!
    ldr     x0, =(SD_BASE + R_VER)
#ifdef HDR_ENABLED
    bl      hdr_rd32                // survives an abort: w1 = 1 if the access faulted
    cbnz    w1, 1f
#else
    ldr     w0, [x0]
#endif
    cbz     w0, 1f
    cmn     w0, #1
    b.eq    1f
    ubfx    w1, w0, #16, #8         // specification version 0..5
    cmp     w1, #5
    b.hi    1f
    ldr     x1, =sd_info
    ldr     x2, =SD_BASE
    str     x2, [x1]
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret
1:  adr     x0, s_nocontroller
    bl      uart_puts
    mov     w0, #1
    ldp     x29, x30, [sp], #16
    ret
#endif
// ---------------------------------------------------------------------------------------------
// sd_init() -> w0 code.
sd_init:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    bl      sd_probe
    cbz     w0, 1f
    mov     w0, #1
    b       9f
1:  ldr     x1, =sd_info
    str     wzr, [x1, #24]          // adopted
    str     wzr, [x1, #28]          // inited
#ifdef PLAT_PI5
    ldr     x2, =SD_CFG             // Broadcom: force the card-detect line to "present" (SDCD_N_TEST_EN set,
    ldr     w3, [x2]                // TEST_LEV clear), like sdhci_brcmstb_cfginit_2712
    orr     w3, w3, #0x80000000
    bic     w3, w3, #0x40000000
    str     w3, [x2]
#endif
    mov     x0, #R_PRES
    mov     w1, #0x10000            // card inserted
    mov     w2, #0x10000
    mov     x3, #SD_T_RESET
    bl      sd_wait
    cbz     w0, 2f
    mov     w0, #2
    b       9f
2:  bl      sd_try_adopt
    cbnz    w0, 3f
    ldr     x1, =sd_info
    mov     w2, #1
    str     w2, [x1, #24]
    str     w2, [x1, #28]
    mov     w0, #0
    b       9f
3:  bl      sd_full
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// sd_enable_ints: status flags on, interrupt signals off.
sd_enable_ints:
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w0, =0x01FF01FF
    str     w0, [x17, #R_INTEN]
    str     wzr, [x17, #R_SIG]
    mov     w0, #-1
    str     w0, [x17, #R_INT]
    ret
// sd_try_adopt() -> w0 0 adopted / 1 not (the caller does a full init).
sd_try_adopt:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w0, [x17, #R_CLK]
    and     w0, w0, #7
    cmp     w0, #7                  // internal clock enabled and stable, SD clock enabled
    b.ne    8f
    ldr     w0, [x17, #R_HOST]
    tst     w0, #0x100              // bus power on
    b.eq    8f
    bl      sd_enable_ints
    mov     w0, #7                  // CMD7 with RCA 0: back to stand-by, no response
    mov     w1, #F_NONE
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmd
    cbnz    w0, 8f
    mov     w0, #3
    mov     w1, #F_R1
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 8f
    ldr     x5, =sd_resp
    ldr     w19, [x5]
    lsr     w19, w19, #16           // RCA
    cbz     w19, 8f
    ldr     x1, =sd_info
    str     w19, [x1, #20]
    mov     w0, #9
    mov     w1, #F_R2
    lsl     w2, w19, #16
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 8f
    bl      sd_csd
    cbnz    w0, 8f
    ldr     x1, =sd_info
    ldr     w2, [x1, #40]
    cmp     w2, #0
    cset    w2, ne
    str     w2, [x1, #16]           // ccs: block addressing unless CSD version 1
    mov     w0, #7
    mov     w1, #F_R1B
    lsl     w2, w19, #16
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 8f
    ldr     x1, =sd_info
    mov     w2, #1
    str     w2, [x1, #28]           // inited: sd_read may run
    mov     x0, #0
    mov     x1, #1
    ldr     x2, =sd_sector
    bl      sd_read
    cbnz    w0, 8f
    ldr     x2, =sd_sector
    ldrh    w0, [x2, #510]
    mov     w1, #0xAA55
    cmp     w0, w1
    b.ne    8f
    mov     w0, #0
    b       9f
8:  ldr     x1, =sd_info
    str     wzr, [x1, #28]
    mov     w0, #1
9:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// sd_full() -> w0 code. Full initialisation.
sd_full:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     w0, #1
    bl      sd_reset
    cbnz    w0, 99f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w0, [x17, #R_HOST]
    ldr     w1, =0xFFFF0000
    and     w0, w0, w1              // bus width 1, normal speed, power byte rewritten below
    orr     w0, w0, #0x0F00         // 3.3 V, bus power on
    str     w0, [x17, #R_HOST]
    bl      sd_enable_ints
    ldr     w0, =400000
    bl      sd_clock
    cbnz    w0, 99f
    mov     x0, #2
    bl      sd_delay_ms
    ldr     x1, =sd_info
    str     wzr, [x1, #20]          // RCA 0 until CMD3
    str     wzr, [x1, #16]
    mov     w0, #0                  // CMD0
    mov     w1, #F_NONE
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 99f
    mov     w19, #0                 // HCS
    mov     w0, #8                  // CMD8: 2.7-3.6 V, check pattern 0xAA
    mov     w1, #F_R1
    mov     w2, #0x1AA
    mov     w3, #0
    bl      sd_cmd
    cbz     w0, 1f
    cmp     w0, #5
    b.ne    99f
    b       2f                      // no response: an old card, no HCS
1:  ldr     x5, =sd_resp
    ldr     w0, [x5]
    and     w0, w0, #0xFFF
    cmp     w0, #0x1AA
    b.ne    98f
    mov     w19, #0x40000000
2:  mrs     x20, cntfrq_el0         // ACMD41 loop, bounded
    mov     x1, #1000
    udiv    x20, x20, x1
    mov     x1, #SD_T_ACMD41
    mul     x20, x20, x1
    mrs     x1, cntvct_el0
    add     x20, x20, x1
3:  mov     w0, #41
    mov     w1, #F_R3
    ldr     w2, =0x00FF8000
    orr     w2, w2, w19
    bl      sd_acmd
    cbnz    w0, 99f
    ldr     x5, =sd_resp
    ldr     w0, [x5]
    tbnz    w0, #31, 4f
    mov     x0, #5
    bl      sd_delay_ms
    mrs     x1, cntvct_el0
    cmp     x1, x20
    b.lo    3b
    mov     w0, #8
    b       99f
4:  ubfx    w0, w0, #30, #1
    ldr     x1, =sd_info
    str     w0, [x1, #16]           // ccs
    mov     w0, #2                  // CMD2: CID
    mov     w1, #F_R2
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 99f
    mov     w0, #3                  // CMD3: RCA
    mov     w1, #F_R1
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 99f
    ldr     x5, =sd_resp
    ldr     w19, [x5]
    lsr     w19, w19, #16
    ldr     x1, =sd_info
    str     w19, [x1, #20]
    mov     w0, #9                  // CMD9: CSD, capacity
    mov     w1, #F_R2
    lsl     w2, w19, #16
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 99f
    bl      sd_csd
    cbnz    w0, 99f
    mov     w0, #7                  // CMD7: select
    mov     w1, #F_R1B
    lsl     w2, w19, #16
    mov     w3, #0
    bl      sd_cmdr
    cbnz    w0, 99f
    mov     w0, #6                  // ACMD6: 4-bit bus
    mov     w1, #F_R1
    mov     w2, #2
    bl      sd_acmd
    cbnz    w0, 99f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    ldr     w0, [x17, #R_HOST]
    orr     w0, w0, #2              // HOST_CTRL: 4-bit data width
    str     w0, [x17, #R_HOST]
    ldr     w0, =25000000
    bl      sd_clock
    cbnz    w0, 99f
    ldr     x1, =sd_info
    mov     w2, #1
    str     w2, [x1, #28]           // inited
    mov     w0, #0
    b       99f
98: mov     w0, #9
99: ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// ---------------------------------------------------------------------------------------------
// sd_read(x0 lba, x1 count, x2 dest) -> w0 code. Reads count blocks of 512 bytes to dest.
sd_read:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     x4, =sd_info
    ldr     w5, [x4, #28]
    cbnz    w5, 1f
    mov     w0, #11
    b       99f
1:  cbz     x20, 98f
#if defined(SD_MUTATE) && SD_MUTATE == 1
    b       2f                      // mutation: no capacity check
#endif
    ldr     x5, [x4, #8]            // capacity in blocks
    cmp     x20, x5
    b.hi    97f
    sub     x6, x5, x20
    cmp     x19, x6
    b.hi    97f
2:  mov     x22, #2048
    cmp     x20, x22
    csel    x22, x20, x22, lo       // blocks in this command
    mov     x25, x21                // destination of this command (for a retry)
    mov     w23, #3                 // tries
3:  mov     x21, x25
    ldr     x17, =sd_info
    ldr     x17, [x17]
    lsl     w0, w22, #16
    orr     w0, w0, #512
    str     w0, [x17, #R_BLOCK]     // block size 512, block count
    ldr     x4, =sd_info
    ldr     w5, [x4, #16]           // ccs
    mov     x2, x19
    cbnz    w5, 4f
    lsl     x2, x2, #9              // byte addressing
4:  mov     w0, #18
    mov     w1, #F_R1D
    mov     w3, #0x36               // block count enable, auto CMD12, read, multiple blocks
    bl      sd_cmd
    cbnz    w0, 8f
    mov     x24, x22
5:  mov     x0, #R_INT              // one block: wait for buffer read ready or an error
    mov     w1, #0x8020
    mov     w2, #-1
    mov     x3, #SD_T_BUSY
    bl      sd_wait
    cbnz    w0, 7f
    tst     w1, #0x8000
    b.ne    6f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    mov     w0, #0x20
    str     w0, [x17, #R_INT]       // acknowledge before the read: the next block may raise it again at once
    mov     w6, #128
56: ldr     w7, [x17, #R_BUF]
#if defined(SD_MUTATE) && SD_MUTATE == 2
    rev     w7, w7                  // mutation: bytes reversed
#endif
    str     w7, [x21], #4
    subs    w6, w6, #1
    b.ne    56b
    subs    x24, x24, #1
    b.ne    5b
    mov     x0, #R_INT              // transfer complete (after the auto CMD12)
    mov     w1, #0x8002
    mov     w2, #-1
    mov     x3, #SD_T_BUSY
    bl      sd_wait
    cbnz    w0, 7f
    tst     w1, #0x8000
    b.ne    6f
    ldr     x17, =sd_info
    ldr     x17, [x17]
    mov     w0, #2
    str     w0, [x17, #R_INT]
    sub     x20, x20, x22           // command done
    add     x19, x19, x22
    cbnz    x20, 2b
    b       98f
6:  ldr     x17, =sd_info           // data error
    ldr     x17, [x17]
    str     w1, [x17, #32]
7:  mov     w0, #7
8:  mov     w26, w0                 // failed: reset the lines, stop the transfer, try again
    mov     w0, #6
    bl      sd_reset
    mov     w0, #12
    mov     w1, #F_R1B
    mov     w2, #0
    mov     w3, #0
    bl      sd_cmd
    subs    w23, w23, #1
    b.ne    3b
    mov     w0, w26
    b       99f
97: mov     w0, #10
    b       99f
98: mov     w0, #0
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #96
    ret
// ---------------------------------------------------------------------------------------------
// sd_diag(): key registers and the driver state on the console. Clobbers x0-x12.
.macro DREG label, off
    adr     x0, \label
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     x1, [x1]
    ldr     w0, [x1, #\off]
    bl      uart_put_hex32
    adr     x0, s_crlf
    bl      uart_puts
.endm
sd_diag:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    adr     x0, s_dhead
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     x1, [x1]
    cbz     x1, 9f
    DREG    s_dpres, R_PRES
    DREG    s_dhost, R_HOST
    DREG    s_dclk, R_CLK
    DREG    s_dint, R_INT
    DREG    s_dinten, R_INTEN
    DREG    s_dcaps, R_CAPS
    DREG    s_dver, R_VER
    adr     x0, s_dcap
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     x0, [x1, #8]
    bl      uart_put_hex64
    adr     x0, s_dccs
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     w0, [x1, #16]
    bl      uart_put_dec
    adr     x0, s_drca
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     w0, [x1, #20]
    bl      uart_put_hex32
    adr     x0, s_dad
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     w0, [x1, #24]
    bl      uart_put_dec
    adr     x0, s_dlast
    bl      uart_puts
    ldr     x1, =sd_info
    ldr     w0, [x1, #32]
    bl      uart_put_hex32
    adr     x0, s_crlf
    bl      uart_puts
9:  ldp     x29, x30, [sp], #16
    ret
.section .rodata
.balign 8
s_nocontroller: .asciz "SD: no controller\r\n"
s_dhead:        .asciz "sd:\r\n"
s_dcap:         .asciz "  capacity(blocks) 0x"
s_dccs:         .asciz " ccs "
s_drca:         .asciz " rca 0x"
s_dad:          .asciz " adopted "
s_dlast:        .asciz " last_status 0x"
s_crlf:         .asciz "\r\n"
s_dpres:        .asciz "  present 0x"
s_dhost:        .asciz "  host/power 0x"
s_dclk:         .asciz "  clock/reset 0x"
s_dint:         .asciz "  int status 0x"
s_dinten:       .asciz "  int enable 0x"
s_dcaps:        .asciz "  caps 0x"
s_dver:         .asciz "  slot/version 0x"
.section .bss
.balign 16
sd_info:        .skip 64
sd_resp:        .skip 16
.balign 16
sd_sector:      .skip 512
