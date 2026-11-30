// Serial boot (built only with -DSERIAL_BOOT, which scripts/prep-sd.sh sets for card kernels).
// At power-on or /reboot, core 0 runs sboot_enter before anything else: it copies the stub below
// to SBOOT_BASE (0x60000, below the kernel), sets up the PL011 with the kernel's uart_init and
// runs the stub there. The stub prints "SBOOT?" and listens for about 1.5 s:
//   nothing (or no "TLK1")  -> "SBOOT none", and the card kernel continues where it left off
//   "TLK1" u32 size u32 crc32 data[size]  (little endian, tools/sboot.py)
//                           -> the image is written to 0x80000 (over the card kernel), its CRC-32
//                              (zlib) checked, "SBOOT OK" printed, and it starts at 0x80000 with
//                              x5 = SBOOT_MAGIC so that it does not wait again.
// Any error (size 0 or above 1.5 MB, a 2 s gap inside the transfer, CRC mismatch) prints
// "SBOOT bad size|timeout|crc" and resets the board through the PM watchdog, which reloads the
// card kernel. Cores 1-3 are still parked in the firmware's spin table, so the received kernel
// starts them as usual. The model file (initramfs at 0x00800000) is not touched.
// The stub runs at EL2 with the MMU off, so every data access is Device memory: only aligned
// accesses, no stack, and only PC-relative addressing or movz/movk constants (it is copied).
#include "model.inc"
#ifdef SERIAL_BOOT
.equ SBOOT_BASE,  0x60000
.equ SB_UART,     0x3F201000          // PL011 UART0 (DR +0, FR +0x18: RXFE bit 4, TXFF bit 5, BUSY bit 3)
.equ SB_MAXSIZE,  0x180000            // 0x80000 + size must stay inside the first 2 MB
.global sboot_enter
.section .text
// sboot_enter (bl from _start, x30 = where the card kernel continues). Clobbers x0-x30.
sboot_enter:
    mov     x20, x30
    adr     x0, sboot_stub
    adr     x1, sboot_stub_end
    movz    x2, #(SBOOT_BASE >> 16), lsl #16
1:  ldr     x3, [x0], #8
    str     x3, [x2], #8
    cmp     x0, x1
    b.lo    1b
    dsb     sy
    ic      iallu
    dsb     sy
    isb
    bl      uart_init
    movz    x2, #(SBOOT_BASE >> 16), lsl #16
    br      x2
.balign 8
sboot_stub:
    movz    x21, #0x3F20, lsl #16
    movk    x21, #0x1000
    adr     x0, s_hello
    bl      sb_puts
    mrs     x23, cntfrq_el0
    mrs     x22, cntpct_el0
    add     x9, x23, x23, lsr #1    // 1.5 s
    add     x22, x22, x9
    mov     x24, #0                 // characters of "TLK1" matched so far
2:  ldr     w1, [x21, #0x18]
    tbnz    w1, #4, 3f              // RX FIFO empty
    ldr     w0, [x21]
    and     w0, w0, #0xFF
    adr     x1, s_magic
    ldrb    w2, [x1, x24]
    cmp     w0, w2
    b.eq    4f
    mov     x24, #0
    cmp     w0, #'T'
    b.ne    2b
    mov     x24, #1
    b       2b
4:  add     x24, x24, #1
    cmp     x24, #4
    b.lo    2b
    b       5f
3:  mrs     x2, cntpct_el0
    cmp     x2, x22
    b.lo    2b
    adr     x0, s_none
    bl      sb_puts
    bl      sb_drain
    br      x20                     // no kernel sent: continue the card kernel
5:  bl      sb_get32
    tbnz    x0, #63, 95f
    mov     x25, x0                 // size
    bl      sb_get32
    tbnz    x0, #63, 95f
    mov     x26, x0                 // expected CRC-32
    cbz     x25, 94f
    movz    x9, #(SB_MAXSIZE >> 16), lsl #16
    cmp     x25, x9
    b.hi    94f
    movz    x27, #0x8, lsl #16      // destination 0x80000
    mov     x28, x25
    movz    x13, #0x3F20, lsl #16   // GPIO: ACT LED = GPIO 29, active low (bcm2710-rpi-zero-2-w.dts)
    ldr     w14, [x13, #0x08]       // GPFSEL2: pin 29 = bits 27-29, 001 output
    bic     w14, w14, #(7 << 27)
    orr     w14, w14, #(1 << 27)
    str     w14, [x13, #0x08]
    movz    w15, #0x2000, lsl #16   // bit 29
    mov     w19, #-1                // CRC-32 (reflected, poly 0xEDB88320, as zlib.crc32)
    movz    w10, #0x8320
    movk    w10, #0xEDB8, lsl #16
6:  bl      sb_getc_to
    tbnz    x0, #63, 95f
    strb    w0, [x27], #1
    eor     w19, w19, w0
    mov     x9, #8
7:  and     w11, w19, #1
    lsr     w19, w19, #1
    cbz     w11, 8f
    eor     w19, w19, w10
8:  subs    x9, x9, #1
    b.ne    7b
    tst     x28, #0xFFF             // every 4 KiB: LED toggles (blinks while the kernel arrives)
    b.ne    9f
    tst     x28, #0x1000
    mov     x14, #0x28              // GPCLR0: on
    mov     x9, #0x1C               // GPSET0: off
    csel    x14, x14, x9, ne
    str     w15, [x13, x14]
9:  subs    x28, x28, #1
    b.ne    6b
    str     w15, [x13, #0x1C]       // LED off
    mvn     w19, w19
    cmp     w19, w26
    b.ne    96f
    adr     x0, s_ok
    bl      sb_puts
    bl      sb_drain
    dsb     sy
    ic      iallu
    dsb     sy
    isb
    movz    x5, #0x4B31             // SBOOT_MAGIC "SBOOTEK1"
    movk    x5, #0x5445, lsl #16
    movk    x5, #0x4F4F, lsl #32
    movk    x5, #0x5342, lsl #48
    mov     x0, #0
    movz    x9, #0x8, lsl #16
    br      x9                      // the received kernel
94: adr     x0, s_badsize
    b       97f
95: adr     x0, s_timeout
    b       97f
96: adr     x0, s_badcrc
97: bl      sb_puts
    bl      sb_drain
    movz    x1, #0x3F10, lsl #16    // PM_BASE
    movz    w2, #0x5A00, lsl #16    // password | 10 ticks
    movk    w2, #10
    str     w2, [x1, #0x24]         // PM_WDOG
    movz    w2, #0x5A00, lsl #16
    movk    w2, #0x20               // full reset
    str     w2, [x1, #0x1C]         // PM_RSTC
    dsb     sy
98: wfi
    b       98b
// sb_getc_to() -> x0 = next byte, or -1 after 2 s without one. Uses x1-x3, x21, x23.
sb_getc_to:
    mrs     x2, cntpct_el0
    add     x2, x2, x23, lsl #1
1:  ldr     w1, [x21, #0x18]
    tbz     w1, #4, 2f
    mrs     x3, cntpct_el0
    cmp     x3, x2
    b.lo    1b
    mov     x0, #-1
    ret
2:  ldr     w0, [x21]
    and     x0, x0, #0xFF
    ret
// sb_get32() -> x0 = little-endian u32, or -1 on timeout. Uses x1-x4, x12, x29.
sb_get32:
    mov     x29, x30
    mov     x12, #0
    mov     x4, #0
1:  bl      sb_getc_to
    tbnz    x0, #63, 2f
    lsl     x0, x0, x4
    orr     x12, x12, x0
    add     x4, x4, #8
    cmp     x4, #32
    b.lo    1b
    mov     x0, x12
2:  ret     x29
// sb_puts(x0 = NUL-terminated string). Uses x1, x2.
sb_puts:
1:  ldrb    w1, [x0], #1
    cbz     w1, 3f
2:  ldr     w2, [x21, #0x18]
    tbnz    w2, #5, 2b              // TX FIFO full
    str     w1, [x21]
    b       1b
3:  ret
// sb_drain(): wait until the UART has sent everything (BUSY clear). Uses x2.
sb_drain:
1:  ldr     w2, [x21, #0x18]
    tbnz    w2, #3, 1b
    ret
s_magic:   .ascii "TLK1"
s_hello:   .asciz "SBOOT?\r\n"
s_none:    .asciz "SBOOT none\r\n"
s_ok:      .asciz "SBOOT OK\r\n"
s_badsize: .asciz "SBOOT bad size\r\n"
s_timeout: .asciz "SBOOT timeout\r\n"
s_badcrc:  .asciz "SBOOT bad crc\r\n"
.balign 8
sboot_stub_end:
#endif
