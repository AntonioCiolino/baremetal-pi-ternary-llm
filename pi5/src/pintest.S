// GPIO14 override toggle test (build flag -DPIN_TEST; scripts/prep-sd-pi5.sh --pin-test). Pi 5 only.
// Called after hdr_init. Question: can the kernel drive header pin 8 (GPIO14) through the IO_BANK0
// CTRL output overrides (OEOVER bits 15:14 = 3 output on, OUTOVER bits 13:12 = 3 high / 2 low)?
//   ACT LED off 1 s  -> marker: the test starts
//   ACT LED on 10 s  -> GPIO14 toggles 10 ms high / 10 ms low (50 Hz) the whole time
//   ACT LED off      -> done; GPIO14 handed back to FUNCSEL 4 (UART0 TX), boot continues
// Measure pin 8 with tools/esp32s3-bridge measure.py (pulse widths): about 10000 us each = it works.
// If the PCIe link is down the LED blinks fast for 3 s instead and nothing touches RP1.
// ACT LED: gio_aon GPIO 9, active low (see leddiag.S). Unverified on hardware: this is the test.
#include "platform.inc"
#if defined(PIN_TEST) && defined(PLAT_PI5) && defined(HDR_ENABLED)
.global pin_test
.equ GIO_AON,   0x107d517c00
.equ GP14_CTRL, 0x1f000d0074
.equ PAD14,     0x1f000f003c
.section .text
// pt_led(w0 = 1 on / 0 off). Clobbers x0-x3.
pt_led:
    ldr     x1, =GIO_AON
    ldr     w2, [x1, #0x08]
    and     w2, w2, #~(1 << 9)
    str     w2, [x1, #0x08]
    ldr     w2, [x1, #0x04]
    orr     w2, w2, #(1 << 9)
    cbz     w0, 1f
    and     w2, w2, #~(1 << 9)
1:  str     w2, [x1, #0x04]
    dsb     sy
    ret
// pt_ticks(x0 = ms) -> x0 = ticks. Clobbers x1, x2.
pt_ticks:
    mrs     x1, cntfrq_el0
    cbnz    x1, 1f
    ldr     x1, =54000000
1:  mul     x0, x0, x1
    mov     x2, #1000
    udiv    x0, x0, x2
    ret
// pt_wait(x0 = ms). Clobbers x0-x3.
pt_wait:
    stp     x29, x30, [sp, #-16]!
    bl      pt_ticks
    mrs     x2, cntvct_el0
1:  mrs     x3, cntvct_el0
    sub     x3, x3, x2
    cmp     x3, x0
    b.lo    1b
    ldp     x29, x30, [sp], #16
    ret
// pin_test(): see above. Clobbers x0-x28 (boot.S context: only sp is live).
pin_test:
    mov     x28, x30
    ldr     x0, =(PCIE_RC_BASE + 0x4068)    // link must be up
    bl      hdr_rd32
    cbnz    w1, 90f
    and     w0, w0, #0x30
    cmp     w0, #0x30
    b.ne    90f
    ldr     x0, =GP14_CTRL
    bl      hdr_rd32
    cbnz    w1, 90f
    mov     w19, w0                 // original CTRL
    and     w2, w0, #~0x3F000       // no overrides
    orr     w20, w2, #0xF000        // OEOVER 3, OUTOVER 3: high
    orr     w21, w2, #0xE000        // OEOVER 3, OUTOVER 2: low
    ldr     x0, =PAD14              // pad output enabled (OD bit 7 clear)
    bl      hdr_rd32
    and     w1, w0, #~0x80
    ldr     x0, =PAD14
    bl      hdr_wr32
    mov     w0, #0                  // marker: LED off 1 s
    bl      pt_led
    mov     x0, #1000
    bl      pt_wait
    mov     w0, #1
    bl      pt_led
    mov     x0, #10                 // half period 10 ms
    bl      pt_ticks
    mov     x22, x0
    mov     x0, #10000              // test length 10 s
    bl      pt_ticks
    mov     x23, x0
    mrs     x24, cntvct_el0         // start
    mov     x25, #0                 // edge count
1:  madd    x26, x25, x22, x24      // edge k at start + k * half
2:  mrs     x3, cntvct_el0
    cmp     x3, x26
    b.lo    2b
    sub     x3, x3, x24
    cmp     x3, x23
    b.hs    3f
    tst     x25, #1
    csel    w1, w20, w21, eq        // even edges high, odd low
    ldr     x0, =GP14_CTRL
    str     w1, [x0]
    dsb     sy
    add     x25, x25, #1
    b       1b
3:  and     w1, w19, #~0x3F000      // hand the pin back: FUNCSEL 4, no overrides
    and     w1, w1, #~0x1F
    orr     w1, w1, #4
    ldr     x0, =GP14_CTRL
    bl      hdr_wr32
    mov     w0, #0
    bl      pt_led
    b       99f
90: mov     x19, #15                // link down or RP1 not readable: fast blink 3 s
91: mov     w0, #1
    bl      pt_led
    mov     x0, #100
    bl      pt_wait
    mov     w0, #0
    bl      pt_led
    mov     x0, #100
    bl      pt_wait
    subs    x19, x19, #1
    b.ne    91b
99: ret     x28
#endif
