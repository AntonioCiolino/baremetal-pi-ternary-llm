// LED stage diagnostic (build flag -DLED_DIAG; scripts/prep-sd-pi5.sh --led-diag). For bring-up with
// no working console: the green ACT LED blinks a count at each boot stage, so the last count seen
// says where the kernel stopped.
//   1 kernel entered (stack set, MMU off)      2 MMU on
//   3 hdr_init: about to read the PCIe link    4 PCIe link up
//   5 RP1 chip id read returned                6 header UART programmed
//   7 main returned (self-test done), then a fast continuous blink forever
// A link-down or unusable RP1 skips to 7 (sequence 1 2 3 7 or 1 2 3 4 5 7); a hang shows the last
// count and then nothing. The ACT LED is GPIO 9 of the BCM2712 always-on GPIO block gio_aon
// (bcm2712-rpi-5-b.dts led-act: <&gio_aon 9 GPIO_ACTIVE_LOW>; bcm2712.dtsi gio_aon reg 0x7d517c00,
// CPU 0x10_7d51_7c00), not behind PCIe. Registers per Linux gpio-brcmstb.c: bank 0 DATA +0x04,
// IODIR +0x08 (bit = 1 input, 0 output), little endian on ARM. Active low: DATA bit 9 = 0 lights it.
// The address is inside the 1 GB Device block at DEV_BASE, so it works with the MMU off and on.
// Unverified on hardware. Timing from cntvct_el0 / cntfrq_el0 (54 MHz assumed if cntfrq is 0).
#include "platform.inc"
#ifdef LED_DIAG
.global led_stage
.global led_forever
.equ GIO_AON,     0x107d517c00
.equ GIO_DATA,    0x04
.equ GIO_IODIR,   0x08
.equ ACT_BIT,     (1 << 9)
.section .text
// led_set(w0 = 1 on, 0 off). Clobbers x0-x3.
led_set:
    ldr     x1, =GIO_AON
    ldr     w2, [x1, #GIO_IODIR]
    and     w2, w2, #~ACT_BIT       // output
    str     w2, [x1, #GIO_IODIR]
    ldr     w2, [x1, #GIO_DATA]
    orr     w2, w2, #ACT_BIT        // off (active low)
    cbz     w0, 1f
    and     w2, w2, #~ACT_BIT       // on
1:  str     w2, [x1, #GIO_DATA]
    dsb     sy
    ret
// led_wait(x0 = milliseconds). Clobbers x0-x3.
led_wait:
    mrs     x1, cntfrq_el0
    cbnz    x1, 1f
    ldr     x1, =54000000
1:  mul     x0, x0, x1
    mov     x2, #1000
    udiv    x0, x0, x2              // ticks
    mrs     x2, cntvct_el0
2:  mrs     x3, cntvct_el0
    sub     x3, x3, x2
    cmp     x3, x0
    b.lo    2b
    ret
// led_stage(x0 = count): LED off 1 s, then count blinks of 250 ms on / 250 ms off, then 1 s off.
// Clobbers x0-x7 only (x19-x28 and x30 survive), so it can be called inside hdr_init.
led_stage:
    stp     x29, x30, [sp, #-16]!
    mov     x7, x0
    mov     w0, #0
    bl      led_set
    mov     x0, #1000
    bl      led_wait
1:  cbz     x7, 2f
    mov     w0, #1
    bl      led_set
    mov     x0, #250
    bl      led_wait
    mov     w0, #0
    bl      led_set
    mov     x0, #250
    bl      led_wait
    sub     x7, x7, #1
    b       1b
2:  mov     x0, #1000
    bl      led_wait
    ldp     x29, x30, [sp], #16
    ret
// led_forever(): fast blink (100 ms on / 100 ms off) forever. Never returns.
led_forever:
1:  mov     w0, #1
    bl      led_set
    mov     x0, #100
    bl      led_wait
    mov     w0, #0
    bl      led_set
    mov     x0, #100
    bl      led_wait
    b       1b
#endif
