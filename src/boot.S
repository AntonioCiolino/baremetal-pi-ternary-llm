// Minimal AArch64 boot stub for Raspberry Pi Zero 2 W (BCM2710A1).
// Parks cores 1-3, sets the stack, zeroes .bss, prints over PL011 (UART0).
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
_start:
    mrs     x0, mpidr_el1
    and     x0, x0, #3
    cbnz    x0, park

    ldr     x0, =__stack_top
    mov     sp, x0

    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
1:  cmp     x0, x1
    b.hs    2f
    str     xzr, [x0], #8
    b       1b
2:
    bl      uart_init
    adr     x0, msg
    bl      uart_puts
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

.section .rodata
msg: .asciz "Hello from bare-metal Pi Zero 2 W\r\n"
