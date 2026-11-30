// Minimal AArch64 boot stub for Raspberry Pi Zero 2 W (BCM2710A1).
// Parks cores 1-3, drops to EL1, writes a known SCTLR_EL1, enables NEON, sets the stack,
// zeroes .bss, installs the exception vectors, enables MMU and caches (mmu.S), then
// inits the PL011 (UART0) and calls main.
// Peripheral base on BCM2710 is 0x3F000000.

.equ PERI_BASE, 0x3F000000
.equ GPFSEL1,   PERI_BASE + 0x200004
.equ GPFSEL3,   PERI_BASE + 0x20000C
.equ GPPUD,     PERI_BASE + 0x200094
.equ GPPUDCLK0, PERI_BASE + 0x200098
.equ UART0_DR,   PERI_BASE + 0x201000
.equ UART0_FR,   PERI_BASE + 0x201018
.equ UART0_IBRD, PERI_BASE + 0x201024
.equ UART0_FBRD, PERI_BASE + 0x201028
.equ UART0_LCRH, PERI_BASE + 0x20102C
.equ UART0_CR,   PERI_BASE + 0x201030
.equ UART0_IMSC, PERI_BASE + 0x201038
.equ UART0_ICR,  PERI_BASE + 0x201044

.section .text.boot
.global _start
.global secondary_entry
.global uart_init
.global uart_puts
.global uart_putc
.global uart_putc_text
.global uart_getc
.global uart_poll
.global uart_put_hex32
.global uart_put_hex64
.global uart_put_dec
// EL2 -> EL1 drop shared by core 0 and the secondaries. ACTLR_EL2 = all ones lets EL1
// write CPUECTLR_EL1 (SMPEN). Clobbers x0. Falls through at EL1 with DAIF masked.
.macro drop_el1
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #2
    b.ne    1f
    mov     x0, #(1 << 31)      // HCR_EL2.RW: EL1 is AArch64
    msr     hcr_el2, x0
    mov     x0, #0x33FF         // CPTR_EL2: RES1 bits set, TFP=0 (no FP/NEON trap)
    msr     cptr_el2, x0
    mov     x0, #-1
    msr     actlr_el2, x0
    mov     x0, #0x3C5          // SPSR_EL2: EL1h, DAIF masked
    msr     spsr_el2, x0
    adr     x0, 1f
    msr     elr_el2, x0
    eret
1:
.endm
// SCTLR_EL1 = RES1 bits only (0x30D00800): M=0 MMU off, C=0 D-cache off, I=0 I-cache
// off, A=0 no alignment checks, SA/SA0=0, WXN=0, EE=0 little endian, E0E=0. This
// removes any dependence on the state firmware or the EL2 drop left behind. Then enable
// FP/NEON at EL1 (CPACR_EL1.FPEN = 0b11).
.macro el1_setup
    ldr     x0, =0x30D00800
    msr     sctlr_el1, x0
    isb
    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb
.endm
// CPUECTLR_EL1.SMPEN (bit 6): the core takes part in cache coherency. Must be set before
// the D-cache is enabled. The firmware stub (armstub8.S) already sets it, this repeats it.
.macro smpen
    mrs     x0, S3_1_C15_C2_1
    orr     x0, x0, #(1 << 6)
    msr     S3_1_C15_C2_1, x0
    isb
.endm
_start:
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    cbnz    x0, park
#ifdef SERIAL_BOOT
    // Serial boot (src/sboot.S): listen for a kernel from the Mac unless this kernel was just
    // started by the stub, which passes x5 = SBOOT_MAGIC ("SBOOTEK1").
    movz    x6, #0x4B31
    movk    x6, #0x5445, lsl #16
    movk    x6, #0x4F4F, lsl #32
    movk    x6, #0x5342, lsl #48
    cmp     x5, x6
    b.eq    1f
    bl      sboot_enter             // returns here (br x20) when nothing was sent
1:
#endif
    drop_el1
    el1_setup
    ldr     x0, =__stack_top
    mov     sp, x0
    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
1:  cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:
#if !defined(SINGLE_CORE) && !defined(SMP_NOWAKE)
    // Wake cores 1-3: the firmware stub (and QEMU's raspi3b boot stub) spins on one
    // 8-byte slot per core at 0xe0, 0xe8, 0xf0 and branches to the address stored there.
    // The MMU is still off, so the stores reach RAM directly.
    ldr     x0, =secondary_entry
    mov     x1, #0xe0
    str     x0, [x1]
    str     x0, [x1, #8]
    str     x0, [x1, #16]
    dsb     sy
    sev
#endif
    ldr     x0, =vector_table
    msr     vbar_el1, x0
    isb
    smpen
    bl      mmu_init            // MMU, I/D caches on; the UART is mapped as Device
#ifndef SINGLE_CORE
    // Release the secondaries, which wait with caches off: push the flag to memory.
    ldr     x0, =smp_go
    mov     w1, #1
    str     w1, [x0]
    dc      civac, x0
    dsb     sy
    sev
#endif
    bl      uart_init
#ifndef USB_OFF
    bl      usb_init                // DWC2 device mode console (usbcdc.S); silent when absent
#endif
    bl      main
// Cores 1-3 (entered from the spin table at EL2 or EL1, MMU and caches off). Same EL drop,
// NEON and vectors as core 0, own stack, then wait for core 0 to finish building the page
// tables (smp_go) and turn the MMU on with the same tables.
secondary_entry:
    drop_el1
    el1_setup
    msr     fpcr, xzr
    ldr     x0, =vector_table
    msr     vbar_el1, x0
    isb
    mrs     x19, mpidr_el1
    and     x19, x19, #3
    ldr     x0, =__stack_top
    ldr     x1, =__stack_stride
    madd    x0, x19, x1, x0
    mov     sp, x0
    smpen
    ldr     x4, =smp_go
3:  ldr     w0, [x4]
    cbnz    w0, 4f
    wfe
    b       3b
4:  mov     x0, #0              // no set/way cache maintenance: this core's caches are fresh
    bl      mmu_enable
#if defined(FAULT_TEST) && (FAULT_TEST == 9 || FAULT_TEST == 10)
    mov     x0, x19
    bl      fault_test_secondary
#endif
    b       smp_worker
park:
    wfe
    b       park

// Init PL011 at 115200 8N1, assuming a 48 MHz UART clock.
uart_init:
    ldr     x1, =UART0_CR
    str     wzr, [x1]
    // GPIO14/15 -> ALT0
    ldr     x1, =GPFSEL1
    ldr     w2, [x1]
    ldr     w3, =((7 << 12) | (7 << 15))
    bic     w2, w2, w3
    ldr     w3, =((4 << 12) | (4 << 15))
    orr     w2, w2, w3
    str     w2, [x1]
    // GPIO32/33 -> input: the firmware may route UART0 to the Bluetooth pins (ALT3); release them
    // so the PL011 RX is only driven from GPIO15 (header pin 10). No effect under QEMU.
    ldr     x1, =GPFSEL3
    ldr     w2, [x1]
    ldr     w3, =((7 << 6) | (7 << 9))
    bic     w2, w2, w3
    str     w2, [x1]
    // pull-up on 14 (TX) and 15 (RX): an unconnected RX line (bridge unplugged) idles high
    // instead of floating, which fed noise bytes into the prompt (seen on the board)
    ldr     x1, =GPPUD
    mov     w2, #2
    str     w2, [x1]
    mov     x3, #150
3:  subs    x3, x3, #1
    b.ne    3b
    ldr     x1, =GPPUDCLK0
    mov     w2, #((1 << 14) | (1 << 15))
    str     w2, [x1]
    mov     x3, #150
4:  subs    x3, x3, #1
    b.ne    4b
    str     wzr, [x1]
    ldr     x1, =UART0_ICR
    mov     w2, #0x7FF
    str     w2, [x1]
    ldr     x1, =UART0_IBRD
    mov     w2, #26
    str     w2, [x1]
    ldr     x1, =UART0_FBRD
    mov     w2, #3
    str     w2, [x1]
    ldr     x1, =UART0_LCRH
    mov     w2, #0x70           // 8 bits, FIFO enabled
    str     w2, [x1]
    ldr     x1, =UART0_CR
    ldr     w2, =0x301          // UARTEN, TXE, RXE
    str     w2, [x1]
    // Idle wait support for uart_getc: RX interrupts unmasked at the UART and at the
    // BCM2835 interrupt controller (ENABLE_IRQS_2 bit 25 = GPU IRQ 57). PSTATE.I stays
    // masked, so no handler runs; a pending masked interrupt still wakes wfi.
    // RXIM alone is not enough on hardware: with the FIFO on, the real PL011 raises it only
    // at the FIFO trigger level (half full, about 8 bytes), so a single keypress waited until
    // something else woke the core (tens of seconds). RTIM (receive timeout, raised after 32
    // idle bit periods with data in the FIFO) wakes wfi for every keystroke. QEMU raises RXIM
    // per byte, which hid the bug.
    ldr     x1, =UART0_IMSC
#ifdef UART_MUTATE_RTIM
    mov     w2, #(1 << 4)               // mutation check: RXIM only (the hardware bug)
#else
    mov     w2, #((1 << 4) | (1 << 6))  // RXIM | RTIM
#endif
    str     w2, [x1]
    ldr     x1, =(PERI_BASE + 0xB214)
    mov     w2, #(1 << 25)
    str     w2, [x1]
    ret

// x0 = NUL-terminated string. Clobbers x0-x4 (x4 holds x30 across the USB call; the PL011
// loop already used w4 as its FR scratch, so the contract is unchanged).
uart_puts:
#ifndef USB_OFF
    ldr     x1, =usb_on
    ldrb    w1, [x1]
    cbz     w1, 4f
    mov     x4, x30
    bl      usb_h_puts              // preserves every register
    mov     x30, x4
4:
#endif
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
5:  ldrb    w3, [x0], #1
    cbz     w3, 7f
6:  ldr     w4, [x1]
    tbnz    w4, #5, 6b          // wait while TXFF
    str     w3, [x2]
    b       5b
7:  ret

// w0 = character of model text; a '\n' is sent as "\r\n" so serial terminals return to
// column 0 (decoded tokens carry bare LF). Clobbers x1-x3 like uart_putc.
uart_putc_text:
#ifndef USB_OFF
    ldr     x1, =usb_on
    ldrb    w1, [x1]
    cbz     w1, 4f
    mov     x3, x30
    bl      usb_h_text              // preserves every register
    mov     x30, x3
4:
#endif
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
    cmp     w0, #'\n'
    b.ne    9f
8:  ldr     w3, [x1]
    tbnz    w3, #5, 8b
    mov     w3, #'\r'
    str     w3, [x2]
9:  ldr     w3, [x1]
    tbnz    w3, #5, 9b
    str     w0, [x2]
    ret

// w0 = character
uart_putc:
#ifndef USB_OFF
    ldr     x1, =usb_on
    ldrb    w1, [x1]
    cbz     w1, 4f
    mov     x3, x30
    bl      usb_h_putc              // preserves every register
    mov     x30, x3
4:
#endif
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
9:  ldr     w3, [x1]
    tbnz    w3, #5, 9b          // wait while TXFF
    str     w0, [x2]
    ret

// uart_poll -> w0 = the next received byte, or -1 when none is waiting (does not block).
// Clobbers x1-x2.
uart_poll:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
    ldr     w0, [x1]
    tbnz    w0, #4, 1f              // RXFE: nothing received
    ldr     w0, [x2]
    tst     w0, #0xF00              // framing/parity/break/overrun: noise, drop it
    b.ne    uart_poll
    and     w0, w0, #0xFF
    ret
1:
#ifndef USB_OFF
    ldr     x1, =usb_on
    ldrb    w1, [x1]
    cbz     w1, 2f
    mov     x2, x30
    bl      usb_h_poll              // RX ring byte (services USB first), w0 = byte or -1
    mov     x30, x2
    ret
2:
#endif
    mov     w0, #-1
    ret
// Blocks until a byte arrives (PL011 or the USB RX ring; checks UARTFR.RXFE, services USB,
// sleeps in wfi until the PL011 RX or the USB interrupt is pending), returns it in w0.
// Clobbers x1-x2.
uart_getc:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
8:  ldr     w0, [x1]
    tbz     w0, #4, 9f
#ifndef USB_OFF
    ldr     x0, =usb_on
    ldrb    w0, [x0]
    cbz     w0, 7f
    mov     x2, x30
    bl      usb_h_poll
    mov     x30, x2
    cmn     w0, #1
    b.ne    6f
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
7:
#endif
    wfi                         // RXFE: sleep until the RX interrupt line rises
    b       8b
#ifndef USB_OFF
6:  ret
#endif
9:  ldr     w0, [x2]
    tst     w0, #0xF00              // framing/parity/break/overrun: noise, drop it
    b.ne    8b
    and     w0, w0, #0xFF
    ret
// w0 = value, prints 8 hex digits
uart_put_hex32:
    mov     x5, x30
    mov     w4, w0
    mov     w6, #28
10: lsr     w0, w4, w6
    and     w0, w0, #0xF
    cmp     w0, #10
    b.lo    11f
    add     w0, w0, #('a' - '0' - 10)
11: add     w0, w0, #'0'
    bl      uart_putc
    subs    w6, w6, #4
    b.ge    10b
    ret     x5

// x0 = value, prints 16 hex digits. Clobbers x1-x6 and x11-x12, like the other helpers
// (x11 and x12 hold the return address and the value across the two hex32 calls).
uart_put_hex64:
    mov     x11, x30
    mov     x12, x0
    lsr     x0, x12, #32
    bl      uart_put_hex32
    mov     w0, w12
    bl      uart_put_hex32
    ret     x11

// w0 = signed 32-bit value, prints decimal
uart_put_dec:
    mov     x5, x30
    sxtw    x4, w0
    cmp     x4, #0
    b.ge    12f
    mov     w0, #'-'
    bl      uart_putc
    neg     x4, x4
12: sub     sp, sp, #16
    mov     x6, #0              // digit count
    mov     x7, #10
13: udiv    x8, x4, x7
    msub    x9, x8, x7, x4      // x4 % 10
    add     x10, sp, x6
    strb    w9, [x10]
    add     x6, x6, #1
    mov     x4, x8
    cbnz    x4, 13b
14: sub     x6, x6, #1
    add     x10, sp, x6
    ldrb    w0, [x10]
    add     w0, w0, #'0'
    bl      uart_putc
    cbnz    x6, 14b
    add     sp, sp, #16
    ret     x5
.section .bss
.balign 8
.global smp_go
smp_go: .skip 8
