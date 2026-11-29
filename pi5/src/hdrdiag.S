// Header UART diagnostic (build flag -DHDR_DIAG; scripts/prep-sd-pi5.sh --hdr-diag). Pi 5 only.
// Runs after hdr_init and reports on header pin 8 (GPIO14) with a SOFTWARE serial port: the pin is
// driven high/low through its IO_BANK0 CTRL output override (OEOVER = 3, OUTOVER = 3 high / 2 low)
// and timed from cntvct_el0, at 9600 8N1. That needs no PL011 and no UART clock, so it works
// whatever is wrong with the hardware UART. Set the bridge to 9600 (tools/esp32s3-bridge/bridge.py).
// Output:
//   1. a register snapshot: hdr_fail_code, PeriphID0 seen by hdr_init, clk_uart CTRL / DIV_INT / SEL,
//      UART0 FR CR LCRH IBRD FBRD RIS PeriphID0-2, GPIO14/15 STATUS and CTRL, pads 14/15;
//   2. for each candidate clock setup: the UART in internal loopback (CR.LBE), one byte sent, OK if
//      it comes back (proves the UART is clocked, independent of pins and baud);
//   3. the first candidate that worked is applied, the UART set up for 115200 without loopback,
//      and the header console switched on (hdr_base), so the boot continues on it at 115200.
// The pin is handed back to the UART function (FUNCSEL 4, no overrides) at the end.
// Register layout: Linux rpi-6.12.y clk-rp1.c (clk_uart: CTRL 0x54, DIV_INT 0x58, SEL 0x60;
// ENABLE bit 11, AUXSRC bits 9:5 with 0 pll_sys_pri_ph, 1 pll_video, 2 xosc), pinctrl-rp1.c
// (CTRL OUTOVER 13:12, OEOVER 15:14). Unverified on hardware: this is the test.
#include "platform.inc"
#if defined(HDR_DIAG) && defined(PLAT_PI5) && defined(HDR_ENABLED)
.global hdr_diag
.equ CAND_N,    5
.equ GP14_STAT, 0x1f000d0070
.equ GP14_CTRL, 0x1f000d0074
.equ GP15_STAT, 0x1f000d0078
.equ GP15_CTRL, 0x1f000d007c
.equ PAD14,     0x1f000f003c
.equ PAD15,     0x1f000f0040
.equ U0,        HDR_UART0_BASE
.equ CLKU,      (HDR_CLK_MAIN + 0x54)
.equ CLKU_DIV,  (HDR_CLK_MAIN + 0x58)
.equ CLKU_SEL,  (HDR_CLK_MAIN + 0x60)
.equ BB_BAUD,   9600
.section .text
// bb_putc(w0 = byte): one 8N1 frame on GPIO14. Clobbers x6-x14.
bb_putc:
    ldr     x8, =bb_ticks
    ldr     x8, [x8]
    lsl     w9, w0, #1
    orr     w9, w9, #0x200          // frame: start 0, 8 data bits LSB first, stop 1
    mrs     x10, cntvct_el0
    mov     x11, #0
1:  madd    x12, x11, x8, x10       // edge k at t0 + k * T
2:  mrs     x13, cntvct_el0
    cmp     x13, x12
    b.lo    2b
    lsr     w14, w9, w11
    tst     w14, #1
    ldr     x6, =bb_hi
    ldr     x7, =bb_lo
    csel    x7, x6, x7, ne
    ldr     w7, [x7]
    ldr     x6, =GP14_CTRL
    str     w7, [x6]
    dsb     sy
    add     x11, x11, #1
    cmp     x11, #10
    b.lo    1b
    madd    x12, x11, x8, x10       // hold the stop bit one bit time
3:  mrs     x13, cntvct_el0
    cmp     x13, x12
    b.lo    3b
    ret
// bb_puts(x0 = NUL-terminated string). Clobbers x0, x6-x15.
bb_puts:
    stp     x29, x30, [sp, #-16]!
    mov     x15, x0
1:  ldrb    w0, [x15], #1
    cbz     w0, 2f
    bl      bb_putc
    b       1b
2:  ldp     x29, x30, [sp], #16
    ret
// bb_hex(w0 = value): 8 hex digits. Clobbers x0-x15.
bb_hex:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     w19, w0
    mov     w15, #28
1:  lsr     w0, w19, w15
    and     w0, w0, #0xF
    cmp     w0, #10
    b.lo    2f
    add     w0, w0, #('a' - '0' - 10)
2:  add     w0, w0, #'0'
    bl      bb_putc                 // keeps x15
    subs    w15, w15, #4
    b.ge    1b
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// field(x0 = label string, x1 = address): prints "label" + the 32-bit register (guarded read;
// "????????" if the read faulted). Clobbers x0-x15.
field:
    stp     x29, x30, [sp, #-32]!
    str     x1, [sp, #16]
    bl      bb_puts
    ldr     x0, [sp, #16]
    bl      hdr_rd32
    cbnz    w1, 1f
    bl      bb_hex
    b       2f
1:  adr     x0, m_q
    bl      bb_puts
2:  ldp     x29, x30, [sp], #32
    ret
// wr(x0 = address, w1 = value): guarded write. Clobbers x0-x5.
.macro WR addr, val
    ldr     x0, =\addr
    ldr     w1, =\val
    bl      hdr_wr32
.endm
// wait_ms(x0 = ms). Clobbers x0-x3.
wait_ms:
    mrs     x1, cntfrq_el0
    cbnz    x1, 1f
    ldr     x1, =54000000
1:  mul     x0, x0, x1
    mov     x2, #1000
    udiv    x0, x0, x2
    mrs     x2, cntvct_el0
2:  mrs     x3, cntvct_el0
    sub     x3, x3, x2
    cmp     x3, x0
    b.lo    2b
    ret
// try_cand(x0 = candidate index): set the clock per cand_tab (ctrl 0xFFFFFFFF = leave as is),
// loopback test. Returns w0 = 1 if the byte came back. Prints one line. Clobbers x0-x15, x20-x24.
try_cand:
    stp     x29, x30, [sp, #-16]!
    mov     x20, x0
    adr     x1, cand_tab
    add     x1, x1, x20, lsl #3
    ldp     w21, w22, [x1]          // ctrl, div
    cmn     w21, #1
    b.eq    1f
    ldr     x0, =CLKU               // disable, set divider, then source + enable
    ldr     w1, =0
    bl      hdr_wr32
    ldr     x0, =CLKU_DIV
    mov     w1, w22
    bl      hdr_wr32
    ldr     x0, =CLKU
    mov     w1, w21
    bl      hdr_wr32
1:  mov     x0, #2
    bl      wait_ms
    WR      (U0 + 0x30), 0          // CR off
    WR      (U0 + 0x2C), 0          // LCRH: FIFOs off (flush)
    WR      (U0 + 0x44), 0x7FF      // ICR
    WR      (U0 + 0x24), 27         // IBRD (115200 at 50 MHz; irrelevant in loopback)
    WR      (U0 + 0x28), 8          // FBRD
    WR      (U0 + 0x2C), 0x70       // 8N1, FIFOs on
    WR      (U0 + 0x30), 0x381      // UARTEN | LBE | TXE | RXE
    WR      (U0 + 0x00), 0x5A       // 'Z'
    mrs     x23, cntvct_el0         // wait up to 50 ms for RXFE (FR bit 4) to clear
    mrs     x24, cntfrq_el0
    cbnz    x24, 2f
    ldr     x24, =54000000
2:  mov     x0, #20
    udiv    x24, x24, x0            // 50 ms
3:  ldr     x0, =(U0 + 0x18)
    bl      hdr_rd32
    mov     w21, w0                 // last FR
    cbnz    w1, 4f
    tbz     w21, #4, 5f
    mrs     x2, cntvct_el0
    sub     x2, x2, x23
    cmp     x2, x24
    b.lo    3b
4:  mov     w22, #0xFFFF            // nothing received
    b       6f
5:  ldr     x0, =U0
    bl      hdr_rd32
    and     w22, w0, #0xFFF         // data + error bits
6:  adr     x0, m_try
    bl      bb_puts
    add     w0, w20, #'0'
    bl      bb_putc
    adr     x0, m_ctrl
    ldr     x1, =CLKU
    bl      field
    adr     x0, m_div
    ldr     x1, =CLKU_DIV
    bl      field
    adr     x0, m_sel
    ldr     x1, =CLKU_SEL
    bl      field
    adr     x0, m_fr
    bl      bb_puts
    mov     w0, w21
    bl      bb_hex
    adr     x0, m_rx
    bl      bb_puts
    mov     w0, w22
    bl      bb_hex
    cmp     w22, #0x5A
    cset    w20, eq
    adr     x0, m_ok
    adr     x1, m_fail
    cmp     w20, #0
    csel    x0, x0, x1, ne
    bl      bb_puts
    mov     w0, w20
    ldp     x29, x30, [sp], #16
    ret
// hdr_diag(): see the file header. Clobbers x0-x28 (boot.S context: only sp is live).
hdr_diag:
    mov     x28, x30
    // PCIe link still up? Otherwise nothing on RP1 can be touched.
    ldr     x0, =(PCIE_RC_BASE + 0x4068)
    bl      hdr_rd32
    cbnz    w1, 99f
    and     w0, w0, #0x30
    cmp     w0, #0x30
    b.ne    99f
    // bit time and the two override values for GPIO14
    mrs     x0, cntfrq_el0
    cbnz    x0, 1f
    ldr     x0, =54000000
1:  mov     x1, #BB_BAUD
    udiv    x0, x0, x1
    ldr     x1, =bb_ticks
    str     x0, [x1]
    ldr     x0, =GP14_CTRL
    bl      hdr_rd32
    cbnz    w1, 99f
    mov     w19, w0                 // original CTRL
    and     w2, w0, #~0x3F000       // clear OUTOVER, OEOVER, INOVER
    orr     w3, w2, #0xF000         // OEOVER 3 (output on), OUTOVER 3 (high)
    orr     w4, w2, #0xE000         // OEOVER 3, OUTOVER 2 (low)
    ldr     x1, =bb_hi
    str     w3, [x1]
    ldr     x1, =bb_lo
    str     w4, [x1]
    ldr     x0, =PAD14              // pad: output enabled (OD bit 7 clear)
    bl      hdr_rd32
    and     w1, w0, #~0x80
    ldr     x0, =PAD14
    bl      hdr_wr32
    ldr     x0, =bb_hi              // idle high for 20 ms so the receiver syncs
    ldr     w1, [x0]
    ldr     x0, =GP14_CTRL
    bl      hdr_wr32
    mov     x0, #20
    bl      wait_ms
    adr     x0, m_head
    bl      bb_puts
    // 1. snapshot
    adr     x0, m_step
    bl      bb_puts
    ldr     x0, =hdr_fail_code
    ldr     w0, [x0]
    bl      bb_hex
    adr     x0, m_pidseen
    bl      bb_puts
    ldr     x0, =hdr_pid0
    ldr     w0, [x0]
    bl      bb_hex
    adr     x0, m_hbase
    bl      bb_puts
    ldr     x0, =hdr_base
    ldr     x0, [x0]
    bl      bb_hex
    adr     x0, m_nl
    bl      bb_puts
    adr     x0, m_ctrl
    ldr     x1, =CLKU
    bl      field
    adr     x0, m_div
    ldr     x1, =CLKU_DIV
    bl      field
    adr     x0, m_sel
    ldr     x1, =CLKU_SEL
    bl      field
    adr     x0, m_nl
    bl      bb_puts
    adr     x0, m_ufr
    ldr     x1, =(U0 + 0x18)
    bl      field
    adr     x0, m_ucr
    ldr     x1, =(U0 + 0x30)
    bl      field
    adr     x0, m_ulcrh
    ldr     x1, =(U0 + 0x2C)
    bl      field
    adr     x0, m_uibrd
    ldr     x1, =(U0 + 0x24)
    bl      field
    adr     x0, m_ufbrd
    ldr     x1, =(U0 + 0x28)
    bl      field
    adr     x0, m_uris
    ldr     x1, =(U0 + 0x3C)
    bl      field
    adr     x0, m_nl
    bl      bb_puts
    adr     x0, m_pid0
    ldr     x1, =(U0 + 0xFE0)
    bl      field
    adr     x0, m_pid1
    ldr     x1, =(U0 + 0xFE4)
    bl      field
    adr     x0, m_pid2
    ldr     x1, =(U0 + 0xFE8)
    bl      field
    adr     x0, m_nl
    bl      bb_puts
    adr     x0, m_g14s
    ldr     x1, =GP14_STAT
    bl      field
    adr     x0, m_g14c
    bl      bb_puts
    mov     w0, w19
    bl      bb_hex
    adr     x0, m_g15s
    ldr     x1, =GP15_STAT
    bl      field
    adr     x0, m_g15c
    ldr     x1, =GP15_CTRL
    bl      field
    adr     x0, m_p14
    ldr     x1, =PAD14
    bl      field
    adr     x0, m_p15
    ldr     x1, =PAD15
    bl      field
    adr     x0, m_nl
    bl      bb_puts
    // 2. candidates (skip when hdr_init already has a working header console)
    ldr     x0, =hdr_base
    ldr     x0, [x0]
    cbnz    x0, 50f
    mov     x25, #0                 // candidate index
    mov     x26, #-1                // first that worked
10: cmp     x25, #CAND_N
    b.hs    20f
    mov     x0, x25
    bl      try_cand
    cbz     w0, 11f
    cmn     x26, #1
    csel    x26, x25, x26, eq
11: add     x25, x25, #1
    b       10b
20: cmn     x26, #1
    b.ne    30f
    adr     x0, m_none
    bl      bb_puts
    b       50f
30: adr     x0, m_use
    bl      bb_puts
    add     w0, w26, #'0'
    bl      bb_putc
    adr     x0, m_nl
    bl      bb_puts
    mov     x0, x26                 // re-apply it, then the real setup without loopback
    bl      try_cand
    WR      (U0 + 0x30), 0
    WR      (U0 + 0x2C), 0
    WR      (U0 + 0x44), 0x7FF
    WR      (U0 + 0x24), 27
    WR      (U0 + 0x28), 8
    WR      (U0 + 0x2C), 0x70
    WR      (U0 + 0x30), 0x301
    mov     x27, #1                 // switch the header console on after the pin is released
    b       51f
50: mov     x27, #0
51: adr     x0, m_end
    bl      bb_puts
    mov     x0, #20
    bl      wait_ms
    // hand GPIO14 back to the UART: FUNCSEL 4, no overrides
    and     w1, w19, #~0x3F000      // no overrides
    and     w1, w1, #~0x1F          // FUNCSEL
    orr     w1, w1, #4
    ldr     x0, =GP14_CTRL
    bl      hdr_wr32
    cbz     x27, 99f
    ldr     x0, =hdr_base
    ldr     x1, =U0
    dsb     sy
    str     x1, [x0]
    dsb     sy
99: ret     x28
.section .rodata
.balign 8
// {ctrl, div}: 0 as left by the firmware; 1 xosc /1 (the kernel's choice); 2 pll_sys_pri_ph /2;
// 3 pll_sys_pri_ph /1; 4 xosc /1 again after the others (enable toggled)
cand_tab:
    .word 0xFFFFFFFF, 0
    .word 0x840, 1
    .word 0x800, 2
    .word 0x800, 1
    .word 0x840, 1
m_head:    .asciz "\r\n\r\nBB hdr_diag (software serial 9600 on GPIO14)\r\n"
m_step:    .asciz "fail_step="
m_pidseen: .asciz " pid0_seen="
m_hbase:   .asciz " hdr_base="
m_ctrl:    .asciz " clk_ctrl="
m_div:     .asciz " clk_div="
m_sel:     .asciz " clk_sel="
m_ufr:     .asciz " FR="
m_ucr:     .asciz " CR="
m_ulcrh:   .asciz " LCRH="
m_uibrd:   .asciz " IBRD="
m_ufbrd:   .asciz " FBRD="
m_uris:    .asciz " RIS="
m_pid0:    .asciz " PID0="
m_pid1:    .asciz " PID1="
m_pid2:    .asciz " PID2="
m_g14s:    .asciz " g14_stat="
m_g14c:    .asciz " g14_ctrl="
m_g15s:    .asciz " g15_stat="
m_g15c:    .asciz " g15_ctrl="
m_p14:     .asciz " pad14="
m_p15:     .asciz " pad15="
m_try:     .asciz "try"
m_fr:      .asciz " FR="
m_rx:      .asciz " rx="
m_ok:      .asciz " OK\r\n"
m_fail:    .asciz " FAIL\r\n"
m_none:    .asciz "no candidate clocked the UART\r\n"
m_use:     .asciz "using try"
m_end:     .asciz "BB end; header UART at 115200 follows if a try worked\r\n"
m_q:       .asciz "????????"
m_nl:      .asciz "\r\n"
.section .bss
.balign 8
bb_ticks:  .skip 8
bb_hi:     .skip 4
bb_lo:     .skip 4
#endif
