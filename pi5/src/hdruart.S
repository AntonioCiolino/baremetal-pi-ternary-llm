// Header UART: a second console on the 40-pin header (GPIO14 TX = pin 8, GPIO15 RX = pin 10).
// On the Pi 5 that UART is UART0 inside the RP1 I/O chip, which sits behind PCIe, so nothing here
// may assume it works: every access goes through the guarded accessors below and every wait is
// bounded. boot.S fans uart_putc/uart_puts/uart_getc out to the console whose base is stored in
// hdr_base (0 = off). Facts, sources and the unverified list: docs/hardware-bringup-pi5.md,
// section "Header UART with the ESP32-S3 bridge".
//
// hdr_init stages (core 0, after uart_init, before main; clobbers x0-x28, only sp is live):
//   A  PCIe link status (root complex register): PHYLINKUP|DL_ACTIVE (0x30) must both be set.
//      Else "link down": the RP1 window is NOT touched (a read into a dead link ends in a
//      completion timeout that may become an SError routed to firmware), the warning goes to the
//      debug UART only.
//   B  guarded read of RP1 CHIP_ID. A caught abort, 0 or 0xFFFFFFFF is "not usable".
//   C  GPIO14/15 -> UART0 function and pads (hdr_init_seq), UART clock read back from the RP1
//      clock block, UART0 programmed for 115200 8N1, PL011 PeriphID0 checked; then hdr_base is set.
//   If B failed without an abort (id 0 or all ones) stage C is still tried; if the UART then
//   answers as a PL011 the header console is switched on and the warning is printed on both.
//   If B aborted, the window is known to be dead and nothing more is written to it.
// hdr_baud_calc and hdr_clk_decode are pure and assembled in every build (self-test in main.S).
#include "platform.inc"
.global hdr_baud_calc
.global hdr_clk_decode
#ifdef HDR_ENABLED
.global hdr_init
.global hdr_base
.global hdr_fail_code
.global hdr_pid0
.global hdr_rd32
.global hdr_wr32
.global hdr_rd_ld
.global hdr_wr_st
.global hdr_sync_stub
.global hdr_serr_stub
.global hdr_init_seq
.equ HDR_BAUD, 115200
// PL011 register offsets.
.equ PL_FR,   0x018
.equ PL_IBRD, 0x024
.equ PL_FBRD, 0x028
.equ PL_LCRH, 0x02C
.equ PL_CR,   0x030
.equ PL_IMSC, 0x038
.equ PL_ICR,  0x044
.equ PL_PID0, 0xFE0
#endif
.section .text
// w0 = clock Hz, w1 = baud -> w0 = IBRD, w1 = FBRD. IBRD = clk / (16 baud),
// FBRD = round(rem * 64 / (16 baud)); FBRD 64 carries into IBRD. Clobbers x2-x4.
hdr_baud_calc:
    lsl     w2, w1, #4              // 16 * baud
    udiv    w3, w0, w2              // IBRD
    msub    w4, w3, w2, w0          // remainder
    lsl     x4, x4, #6
#if defined(HDR_MUTATE) && HDR_MUTATE == 1
    // mutation: truncate instead of rounding
#else
    add     x4, x4, x2, lsr #1
#endif
    udiv    x4, x4, x2              // FBRD
    cmp     w4, #64
    b.lo    1f
    add     w3, w3, #1
    mov     w4, #0
1:  mov     w0, w3
    mov     w1, w4
    ret
// w0 = clk_uart CTRL, w1 = DIV_INT -> w0 = rate in Hz, w1 = 1 if the rate is only assumed.
// ENABLE = bit 11, AUXSRC = bits 9:5 (0 = pll_sys_pri_ph 100 MHz, 2 = xosc 50 MHz, per rp1.dtsi);
// rate = source / max(DIV_INT, 1). Disabled clock, other source or a rate below 16 x 115200 or
// above 100 MHz: 50 MHz assumed (Circle's RP1 UART clock). Clobbers x2-x3.
hdr_clk_decode:
    tbz     w0, #11, 5f
    ubfx    w0, w0, #5, #5
    cbz     w0, 1f
    cmp     w0, #2
    b.ne    5f
    ldr     w2, =50000000
    b       2f
1:  ldr     w2, =100000000
2:  cmp     w1, #1
    csinc   w1, w1, wzr, hi         // max(DIV_INT, 1): w1 > 1 ? w1 : 1 (w1 <= 1 gives 0 + 1)
    udiv    w2, w2, w1
    ldr     w3, =1843200            // 16 * 115200
    cmp     w2, w3
    b.lo    5f
    mov     w0, w2
    mov     w1, #0
    ret
5:  ldr     w0, =50000000
    mov     w1, #1
    ret
#ifdef HDR_ENABLED
// Guarded accessors. The only code that touches RP1 and the PCIe registers. They unmask SError
// (DAIF.A) just around the access and wait for it (dsb, isb), so an abort lands inside the
// window. vectors.S sends a synchronous abort whose ELR is hdr_rd_ld / hdr_wr_st, and any
// SError while hdr_probe_active != 0, to hdr_sync_stub / hdr_serr_stub, which set hdr_fault
// and resume (sync: after the faulting instruction). The stubs use only x16/x17.
// hdr_rd32: x0 = address -> w0 = value (0 on fault), w1 = 1 if the access faulted.
// Clobbers x2-x5. hdr_wr32: x0 = address, w1 = value -> w0 = 1 if it faulted. Clobbers x2-x4.
hdr_rd32:
    ldr     x2, =hdr_fault
    str     wzr, [x2]
    ldr     x3, =hdr_probe_active
    mov     w4, #1
    str     w4, [x3]
    mov     w5, #0
    dsb     sy
    msr     daifclr, #4
    isb
hdr_rd_ld:
    ldr     w5, [x0]
    dsb     sy
    isb
    msr     daifset, #4
    str     wzr, [x3]
    ldr     w1, [x2]
    mov     w0, w5
    ret
hdr_wr32:
    ldr     x2, =hdr_fault
    str     wzr, [x2]
    ldr     x3, =hdr_probe_active
    mov     w4, #1
    str     w4, [x3]
    dsb     sy
    msr     daifclr, #4
    isb
hdr_wr_st:
    str     w1, [x0]
    dsb     sy
    isb
    msr     daifset, #4
    str     wzr, [x3]
    ldr     w0, [x2]
    ret
// x0 = address, w1 = bits to clear, w2 = bits to set: read, modify, write -> w0 = 1 on a fault.
hdr_rmw:
    stp     x30, x19, [sp, #-32]!
    stp     x20, x21, [sp, #16]
    mov     x21, x0
    mov     w19, w1
    mov     w20, w2
    bl      hdr_rd32
    cbnz    w1, 1f
    bic     w1, w0, w19
    orr     w1, w1, w20
    mov     x0, x21
    bl      hdr_wr32
    b       2f
1:  mov     w0, #1
2:  ldp     x20, x21, [sp, #16]
    ldp     x30, x19, [sp], #32
    ret
// Vector stubs (vectors.S entries 0x200 and 0x380). x16/x17 only.
hdr_sync_stub:
    mrs     x16, elr_el1
    ldr     x17, =hdr_rd_ld
#if defined(HDR_MUTATE) && HDR_MUTATE == 5
    add     x17, x17, #8            // mutation: the stub never matches
#endif
    cmp     x16, x17
    b.eq    1f
    ldr     x17, =hdr_wr_st
    cmp     x16, x17
    b.ne    2f
1:  ldr     x17, =hdr_fault
    mov     w16, #1
    str     w16, [x17]
    mrs     x16, elr_el1
    add     x16, x16, #4
    msr     elr_el1, x16
    eret
2:  b       fault_handler
hdr_serr_stub:
    ldr     x16, =hdr_probe_active
    ldr     w17, [x16]
    cbz     w17, 1f
    ldr     x16, =hdr_fault
    mov     w17, #1
    str     w17, [x16]
    eret
1:  b       fault_handler
// ---- stage C: program the header UART. Returns w0 = 0 ok, 1 failed; x1 = UART clock, w2 = assumed,
// w3 = 1 if clk_uart was gated and enabled here.
hdr_stage_c:
    mov     w24, #0                 // 1 = the kernel had to enable clk_uart
    stp     x30, x19, [sp, #-48]!
    stp     x20, x21, [sp, #16]
    stp     x22, x23, [sp, #32]
#if defined(PLAT_PI5)
    mov     x15, #1                 // failure step code (hdr_fail_code): pin table
    ldr     x19, =hdr_init_seq
1:  ldr     x0, [x19]
    cbz     x0, 2f
    ldp     w1, w2, [x19, #8]
    bl      hdr_rmw
    cbnz    w0, 9f
    add     x19, x19, #16
    b       1b
2:
    mov     x15, #2                 // clock read/enable
#ifdef HDR_UART_CLK
    ldr     w20, =HDR_UART_CLK
    mov     w21, #0
#else
    ldr     x0, =(HDR_CLK_MAIN + 0x54)
    bl      hdr_rd32
    cbnz    w1, 9f
    tbnz    w0, #11, 6f             // clk_uart already enabled by the firmware
    ldr     x0, =(HDR_CLK_MAIN + 0x58)      // gated: DIV_INT 1, AUXSRC 2 (xosc), ENABLE
    mov     w1, #1
    bl      hdr_wr32
    cbnz    w0, 9f
    ldr     x0, =(HDR_CLK_MAIN + 0x54)
    mov     w1, #0x840
    bl      hdr_wr32
    cbnz    w0, 9f
    mov     w24, #1                 // reported in the boot line
6:  ldr     x0, =(HDR_CLK_MAIN + 0x54)
    bl      hdr_rd32
    cbnz    w1, 9f
    mov     w22, w0
    ldr     x0, =(HDR_CLK_MAIN + 0x58)
    bl      hdr_rd32
    cbnz    w1, 9f
    mov     w1, w0
    mov     w0, w22
    bl      hdr_clk_decode
    mov     w20, w0
    mov     w21, w1
#endif
#else
    ldr     w20, =50000000          // QEMU PL011 ignores the divisor
    mov     w21, #0
#endif
    ldr     x19, =HDR_UART0_BASE
    // Let anything the firmware left in the TX FIFO drain BEFORE disabling the UART: BUSY (FR bit 3)
    // stays set while the FIFO holds data, and a disabled PL011 never sends it, so waiting after
    // CR = 0 can never finish (Pi 5 board result: step 4). Linux pl011 waits the same way. A timeout
    // here is not fatal: the FIFO is flushed below by clearing LCRH.FEN.
    mov     x15, #4                 // FR read while waiting for idle
    ldr     w23, =HDR_SPIN
3:  add     x0, x19, #PL_FR
    bl      hdr_rd32
    cbnz    w1, 9f
    tbz     w0, #3, 30f
    subs    w23, w23, #1
    b.ne    3b
30: mov     x15, #3                 // CR = 0, LCRH = 0 (FIFOs off: flushed)
    add     x0, x19, #PL_CR
    mov     w1, #0
    bl      hdr_wr32
    cbnz    w0, 9f
    add     x0, x19, #PL_LCRH
    mov     w1, #0
    bl      hdr_wr32
    cbnz    w0, 9f
4:  mov     x15, #5                 // ICR, IMSC, IBRD, FBRD, LCRH, CR writes
    add     x0, x19, #PL_ICR
    mov     w1, #0x7FF
    bl      hdr_wr32
    cbnz    w0, 9f
    add     x0, x19, #PL_IMSC
    mov     w1, #0
    bl      hdr_wr32
    cbnz    w0, 9f
    mov     w0, w20
    ldr     w1, =HDR_BAUD
    bl      hdr_baud_calc
    mov     w22, w1                 // FBRD
    mov     w23, w0                 // IBRD
    add     x0, x19, #PL_IBRD
    mov     w1, w23
    bl      hdr_wr32
    cbnz    w0, 9f
    add     x0, x19, #PL_FBRD
    mov     w1, w22
    bl      hdr_wr32
    cbnz    w0, 9f
    add     x0, x19, #PL_LCRH
    mov     w1, #0x70               // 8N1, FIFO on (also latches IBRD/FBRD)
    bl      hdr_wr32
    cbnz    w0, 9f
    add     x0, x19, #PL_CR
    ldr     w1, =0x301              // UARTEN, TXE, RXE
    bl      hdr_wr32
    cbnz    w0, 9f
    mov     x15, #6                 // PeriphID0 read
    add     x0, x19, #PL_PID0       // must answer as a PL011 (PeriphID0 = 0x11)
    bl      hdr_rd32
    cbnz    w1, 9f
    mov     x15, #7                 // PeriphID0 != 0x11
    ldr     x2, =hdr_pid0
    str     w0, [x2]
    and     w0, w0, #0xFF
    cmp     w0, #0x11
    b.ne    9f
    mov     x15, #8                 // test character write
    mov     w1, #0x0D               // prove the transmitter runs: send CR, BUSY (FR bit 3) must clear
    mov     x0, x19
    bl      hdr_wr32
    cbnz    w0, 9f
    mov     x15, #9                 // test character never drained
    ldr     w23, =HDR_SPIN
7:  add     x0, x19, #PL_FR
    bl      hdr_rd32
    cbnz    w1, 9f
    tbz     w0, #3, 10f
    subs    w23, w23, #1
    b.ne    7b
    b       9f                      // never drained: no clock or UART in reset
10: mov     w0, #0
    mov     w2, w21
    mov     w1, w20
    mov     w3, w24
    b       8f
9:  ldr     x1, =hdr_fail_code
    str     x15, [x1]
9:  mov     w0, #1
    mov     w1, #0
    mov     w2, #0
    mov     w3, #0
8:  ldp     x22, x23, [sp, #32]
    ldp     x20, x21, [sp, #16]
    ldp     x30, x19, [sp], #48
    ret
// Entry point, called from _start with nothing live.
hdr_init:
    mov     x28, x30
#ifdef LED_DIAG
    mov     x0, #3
    bl      led_stage
#endif
    mov     x26, #0                 // x26 = 1: the chip id check failed without an abort
#if defined(PLAT_PI5) || defined(HDR_TEST_DOWN)
    // Stage A: PCIe link up (PHYLINKUP | DL_ACTIVE) before anything is read from the RP1 window.
#if defined(PLAT_PI5)
    ldr     x0, =(PCIE_RC_BASE + 0x4068)
#else
    ldr     x0, =(HDR_UART0_BASE + PL_PID0)   // test: reads 0x11, bit 5 clear = link down
#endif
    bl      hdr_rd32
    mov     w19, w0
    cbnz    w1, 1f
    and     w2, w19, #0x30
    cmp     w2, #0x30
    b.eq    2f
1:  adr     x0, hm_down
    bl      uart_puts               // hdr_base is still 0: debug UART only
    mov     w0, w19
    bl      uart_put_hex32
    adr     x0, hm_down2
    bl      uart_puts
    b       hdr_done
2:
#if defined(PLAT_PI5)
    bl      rp1_pcie_setup          // outbound window, bridge, RP1 BARs and command (rp1pcie.S)
#endif
#endif
#ifdef LED_DIAG
    mov     x0, #4
    bl      led_stage
#endif
    // Stage B: chip id.
#if defined(PLAT_PI5)
    ldr     x0, =HDR_SYSINFO
#elif defined(HDR_TEST_BAD)
    ldr     x0, =0x4000000000       // 256 GB: unmapped, translation fault (caught abort)
#elif defined(HDR_TEST_ZERO)
    ldr     x0, =hdr_zero_word      // reads 0
#else
    ldr     x0, =(HDR_UART0_BASE + PL_PID0)
#endif
    bl      hdr_rd32
    mov     w20, w0                 // chip id
    mov     w25, w1                 // aborted
#ifdef LED_DIAG
    mov     x0, #5
    bl      led_stage
#endif
    cbnz    w25, 3f
    cbz     w20, 4f
    cmn     w20, #1
    b.ne    5f
4:  mov     x26, #1
    b       5f
3:  mov     x26, #2                 // aborted: the window is dead, do not write to it
5:  cmp     x26, #2
    b.eq    6f
    bl      hdr_stage_c
    mov     w21, w0
    mov     w22, w1                 // clock
    mov     w23, w2                 // assumed
    mov     w24, w3                 // clk_uart enabled by the kernel
    cbnz    w21, 6f
#ifdef LED_DIAG
    mov     x0, #6
    bl      led_stage
#endif
    ldr     x0, =hdr_base
    ldr     x1, =HDR_UART0_BASE
    dsb     sy
    str     x1, [x0]
    dsb     sy
#ifdef HDR_TEST_STUCK
    ldr     x1, =hdr_stuck          // test: a console whose TX FIFO never drains (FR = TXFF)
    mov     w2, #0x20
    str     w2, [x1, #0x18]
    str     x1, [x0]
    dsb     sy
#endif
    cbnz    x26, 7f
    adr     x0, hm_ok
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_hex32
    adr     x0, hm_ok2
    bl      uart_puts
    mov     w0, w22
    bl      uart_put_dec
    adr     x0, hm_ok3
    bl      uart_puts
    cbz     w23, 8f
    adr     x0, hm_assumed
    bl      uart_puts
8:
#if defined(PLAT_PI5) && !defined(HDR_UART_CLK)
    cbz     w24, 11f
    adr     x0, hm_clkon
    bl      uart_puts
11: adr     x0, hm_unmeas
    bl      uart_puts
#endif
    adr     x0, hm_ok4
    bl      uart_puts
    b       hdr_done
7:  adr     x0, hm_odd              // id looked wrong but the UART answers: on, warn on both
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_hex32
    adr     x0, hm_odd2
    bl      uart_puts
    b       hdr_done
6:  adr     x0, hm_bad              // not usable (hdr_base is still 0): debug UART only
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_hex32
    adr     x0, hm_step             // which stage C step failed (hdr_fail_code) and PeriphID0
    bl      uart_puts
    ldr     x0, =hdr_fail_code
    ldr     w0, [x0]
    bl      uart_put_dec
    adr     x0, hm_pid
    bl      uart_puts
    ldr     x0, =hdr_pid0
    ldr     w0, [x0]
    bl      uart_put_hex32
    adr     x0, hm_bad2
    bl      uart_puts
hdr_done:
    ret     x28
.section .rodata
hm_ok:      .asciz "HDR: RP1 chip_id=0x"
hm_ok2:     .asciz " uart clk="
hm_ok3:     .asciz "Hz"
hm_assumed: .asciz " assumed"
hm_clkon:   .asciz " clk_uart was off, enabled by kernel"
hm_unmeas:  .asciz " (source rate from devicetree, not measured)"
hm_ok4:     .asciz " 115200 8N1 ok\r\n"
hm_odd:     .asciz "HDR: RP1 chip_id=0x"
hm_odd2:    .asciz " looks wrong but the UART answers; header UART on\r\n"
hm_bad:     .asciz "HDR: RP1 not usable (chip_id=0x"
hm_bad2:    .asciz "); header UART off\r\n"
hm_step:    .asciz " or access aborted; step="
hm_pid:     .asciz " pid0=0x"
hm_down:    .asciz "HDR: RP1 link down (pcie status=0x"
hm_down2:   .asciz "); header UART off. config.txt needs pciex4_reset=0\r\n"
// Stage C register sequence: {u64 address, u32 clear mask, u32 set mask}, new = (old & ~clear) | set,
// terminated by address 0. CPU addresses = RP1 bus address 0x40000000 + x at 0x1f00000000 + x.
// tests/hdr_regcheck.py compares this table with the documented values.
.balign 8
hdr_init_seq:
#ifdef PLAT_PI5
// GPIO14 / GPIO15 CTRL (IO_BANK0 + 8n + 4): FUNCSEL [4:0], OUTOVER [13:12], OEOVER [15:14],
// INOVER [17:16] cleared, FUNCSEL = 4 (alt a4 = UART0 TX / RX).
#if defined(HDR_MUTATE) && HDR_MUTATE == 4
    .quad 0x1f000d0074
    .word 0x0003f01f, 5
#else
    .quad 0x1f000d0074
    .word 0x0003f01f, 4
#endif
    .quad 0x1f000d007c
    .word 0x0003f01f, 4
// Pads (PADS_BANK0 + 4 + 4n): bit 1 SCHMITT, bits 3:2 PULL (bit 3 up), bit 6 IE, bit 7 OD.
// TX: no OD, no pulls, IE + SCHMITT. RX: no OD, no pull-down, IE + SCHMITT + pull-up.
    .quad 0x1f000f003c
    .word 0x8c, 0x42
    .quad 0x1f000f0040
    .word 0x84, 0x4a
#endif
    .quad 0
    .word 0, 0
.section .bss
.balign 8
hdr_base:          .skip 8
hdr_fault:         .skip 8
hdr_probe_active:  .skip 8
hdr_zero_word:     .skip 8
hdr_fail_code:     .skip 8          // stage C step that failed (1-9), 0 = none
hdr_pid0:          .skip 8          // last PeriphID0 read from the header UART
hdr_stuck:         .skip 64
#endif
