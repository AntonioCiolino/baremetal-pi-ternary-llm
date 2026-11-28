// Minimal AArch64 boot stub for Raspberry Pi Zero 2 W (BCM2710A1).
// Parks cores 1-3, drops to EL1, writes a known SCTLR_EL1, enables NEON, sets the stack,
// zeroes .bss, installs the exception vectors, enables MMU and caches (mmu.S), then
// inits the PL011 (UART0) and calls main.
// Peripheral base on BCM2710 is 0x3F000000.

.equ PERI_BASE, 0x3F000000
.equ GPFSEL1,   PERI_BASE + 0x200004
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
.global uart_init
.global uart_puts
.global uart_putc
.global uart_getc
.global uart_put_hex32
.global uart_put_hex64
.global uart_put_dec
_start:
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    cbnz    x0, park

    // Drop to EL1 if entered at EL2 (QEMU raspi3b and Pi firmware do this).
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #2
    b.ne    8f
    mov     x0, #(1 << 31)      // HCR_EL2.RW: EL1 is AArch64
    msr     hcr_el2, x0
    mov     x0, #0x33FF         // CPTR_EL2: RES1 bits set, TFP=0 (no FP/NEON trap)
    msr     cptr_el2, x0
    mov     x0, #0x3C5          // SPSR_EL2: EL1h, DAIF masked
    msr     spsr_el2, x0
    adr     x0, 8f
    msr     elr_el2, x0
    eret
8:
    // SCTLR_EL1 = RES1 bits only (0x30D00800): M=0 MMU off, C=0 D-cache off, I=0 I-cache
    // off, A=0 no alignment checks, SA/SA0=0, WXN=0, EE=0 little endian, E0E=0. This
    // removes any dependence on the state firmware or the EL2 drop left behind.
    ldr     x0, =0x30D00800
    msr     sctlr_el1, x0
    isb

    // Enable FP/NEON at EL1 (CPACR_EL1.FPEN = 0b11).
    mov     x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    ldr     x0, =__stack_top
    mov     sp, x0

    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
1:  cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:
    ldr     x0, =vector_table
    msr     vbar_el1, x0
    isb
    bl      mmu_init            // MMU, I/D caches on; the UART is mapped as Device
    bl      uart_init
    bl      main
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
    // disable pull-up/down on 14 and 15
    ldr     x1, =GPPUD
    str     wzr, [x1]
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
    // Idle wait support for uart_getc: RX interrupt unmasked at the UART and at the
    // BCM2835 interrupt controller (ENABLE_IRQS_2 bit 25 = GPU IRQ 57). PSTATE.I stays
    // masked, so no handler runs; a pending masked interrupt still wakes wfi.
    ldr     x1, =UART0_IMSC
    mov     w2, #(1 << 4)       // RXIM
    str     w2, [x1]
    ldr     x1, =(PERI_BASE + 0xB214)
    mov     w2, #(1 << 25)
    str     w2, [x1]
    ret

// x0 = NUL-terminated string
uart_puts:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
5:  ldrb    w3, [x0], #1
    cbz     w3, 7f
6:  ldr     w4, [x1]
    tbnz    w4, #5, 6b          // wait while TXFF
    str     w3, [x2]
    b       5b
7:  ret

// w0 = character
uart_putc:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
9:  ldr     w3, [x1]
    tbnz    w3, #5, 9b          // wait while TXFF
    str     w0, [x2]
    ret

// Blocks until a byte arrives (checks UARTFR.RXFE, sleeps in wfi until the RX interrupt
// is pending), returns it in w0. Clobbers x1-x2.
uart_getc:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
8:  ldr     w0, [x1]
    tbz     w0, #4, 9f
    wfi                         // RXFE: sleep until the RX interrupt line rises
    b       8b
9:  ldr     w0, [x2]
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
