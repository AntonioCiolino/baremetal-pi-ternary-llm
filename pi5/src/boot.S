// Minimal AArch64 boot stub for Raspberry Pi Zero 2 W (BCM2710A1).
// Parks cores 1-3, drops to EL1, writes a known SCTLR_EL1, enables NEON, sets the stack,
// zeroes .bss, installs the exception vectors, enables MMU and caches (mmu.S), then
// inits the PL011 (UART0) and calls main.
// Peripheral base on BCM2710 is 0x3F000000.

// Pi 5 / QEMU virt (platform.inc, PLAT_PSCI): other cores are woken with PSCI CPU_ON, the UART
// is the firmware-configured PL011 (no GPIO, no divisor, no interrupt controller), uart_getc polls.
#include "platform.inc"
.equ UART0_DR,   UART_BASE + 0x000
.equ UART0_FR,   UART_BASE + 0x018
.equ UART0_IBRD, UART_BASE + 0x024
.equ UART0_FBRD, UART_BASE + 0x028
.equ UART0_LCRH, UART_BASE + 0x02C
.equ UART0_CR,   UART_BASE + 0x030
.equ UART0_IMSC, UART_BASE + 0x038
.equ UART0_ICR,  UART_BASE + 0x044

.section .text.boot
.global _start
.global secondary_entry
.global uart_init
.global uart_puts
.global uart_puts_dbg
.global uart_putc
.global uart_getc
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
// Cortex-A76 has no such register (access would be UNDEFINED): coherency is the DSU's job.
.macro smpen
.endm
_start:
    mov     x27, x0             // firmware: x0 = device tree address (fdt.S)
    CORE_ID x0
    cbnz    x0, park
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
    ldr     x0, =boot_dtb
    str     x27, [x0]
#ifdef LED_DIAG
    mov     x0, #1
    bl      led_stage
#endif
#if !defined(SINGLE_CORE) && !defined(SMP_NOWAKE) && defined(PLAT_PSCI)
    // Wake cores 1-3 with PSCI CPU_ON (0xC4000003): x1 = target MPIDR, x2 = entry address
    // (physical, the MMU is off), x3 = context. Return codes are ignored: a core that does not
    // start is caught by smp_settle. x19-x20 survive the call (SMC calling convention).
    ldr     x19, =secondary_entry
    mov     x20, #1
7:  ldr     x0, =0xC4000003
    lsl     x1, x20, #PSCI_AFF_SHIFT
    mov     x2, x19
    mov     x3, #0
    PSCI_CALL
    add     x20, x20, #1
    cmp     x20, #4
    b.lo    7b
#elif !defined(SINGLE_CORE) && !defined(SMP_NOWAKE)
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
#ifdef LED_DIAG
    mov     x0, #2
    bl      led_stage
#endif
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
#ifdef HDR_ENABLED
    bl      hdr_init            // header UART (hdruart.S): second console, off if RP1 is unusable
#ifdef PIN_TEST
    bl      pin_test            // GPIO14 override toggle test (pintest.S)
#endif
#ifdef HDR_DIAG
    bl      hdr_diag            // software-serial report on GPIO14 (hdrdiag.S)
#endif
#ifdef LED_DIAG
    bl      led_hdr_probe
#endif
#endif
    bl      main
#ifdef LED_DIAG
    mov     x0, #7
    bl      led_stage
    b       led_forever
#endif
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
    CORE_ID x19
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

// Init PL011: FIFOs on, 8 data bits, UART/TX/RX enabled. No baud divisor and no pin setup: the
// firmware (Pi 5: config.txt uart_2ndstage=1) or QEMU has configured the port, and the clock is
// not known here. No interrupts: uart_getc polls.
uart_init:
    ldr     x1, =UART0_CR
    str     wzr, [x1]
    ldr     x1, =UART0_ICR
    mov     w2, #0x7FF
    str     w2, [x1]
    ldr     x1, =UART0_LCRH
    mov     w2, #0x70           // 8 bits, FIFO enabled
    str     w2, [x1]
    ldr     x1, =UART0_CR
    ldr     w2, =0x301          // UARTEN, TXE, RXE
    str     w2, [x1]
    ret
// Console fan-out: every output routine writes the debug UART (UART_BASE) as before and, when
// hdr_base != 0, the header UART too (hdruart.S; hdr_base is the PL011 base, 0 = off). The
// header wait is bounded (HDR_SPIN polls); on a timeout hdr_base is cleared, the byte dropped and a
// warning printed on the debug UART, so the debug UART never depends on the header. Input comes from either (uart_getc).
// HDR_TX \c, \t1, \t2, \t3, \w2 (w name of \t2: the FR read must be 32-bit, like every RP1 access): send character \c (w) to the header UART; clobbers x\t1-\t3.
.macro HDR_TX c, t1, t2, t3, w2
#ifdef HDR_ENABLED
#if !defined(HDR_MUTATE) || HDR_MUTATE != 2
    ldr     \t1, =hdr_base
    ldr     \t1, [\t1]
    cbz     \t1, 93f
    ldr     \t3, =HDR_SPIN
91: ldr     \w2, [\t1, #0x18]
    tbz     \w2, #5, 92f           // TXFF clear: room in the FIFO
    subs    \t3, \t3, #1
    b.ne    91b
    ldr     \t2, =hdr_base         // timed out: header console off, say so on the debug UART
    str     xzr, [\t2]
    stp     x30, x0, [sp, #-16]!
    bl      hdr_tx_fail
    ldp     x30, x0, [sp], #16
    b       93f
92: str     \c, [\t1]
93:
#endif
#endif
.endm
// x0 = NUL-terminated string, to both consoles. Clobbers x0-x4.
uart_puts:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
5:  ldrb    w3, [x0], #1
    cbz     w3, 7f
6:  ldr     w4, [x1]
    tbnz    w4, #5, 6b          // wait while TXFF
    str     w3, [x2]
#ifdef HDR_ENABLED
    HDR_TX  w3, x1, x2, x4, w2
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
#endif
    b       5b
7:  ret
#ifdef HDR_ENABLED
// Header TX timeout warning (debug UART only), called from HDR_TX, which saves x30 and x0.
// Clobbers x0-x3; x4, x5 and x30 are preserved.
hdr_tx_fail:
    stp     x30, x5, [sp, #-32]!
    str     x4, [sp, #16]
#if !defined(HDR_MUTATE) || HDR_MUTATE != 6
    adr     x0, hm_txfail
    bl      uart_puts_dbg
#endif
    ldr     x4, [sp, #16]
    ldp     x30, x5, [sp], #32
    ret
.pushsection .rodata
hm_txfail: .asciz "\r\nHDR: header UART transmit timed out; header UART off\r\n"
.popsection
#endif
// x0 = NUL-terminated string, debug UART only.
uart_puts_dbg:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
5:  ldrb    w3, [x0], #1
    cbz     w3, 7f
6:  ldr     w4, [x1]
    tbnz    w4, #5, 6b
    str     w3, [x2]
    b       5b
7:  ret
// w0 = character, to both consoles. Clobbers x1-x3.
uart_putc:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
9:  ldr     w3, [x1]
    tbnz    w3, #5, 9b          // wait while TXFF
    str     w0, [x2]
    HDR_TX  w0, x1, x2, x3, w2
    ret
// Blocks until a byte arrives on either console (debug UART first, then the header UART when
// hdr_base != 0; polls UARTFR.RXFE), returns it in w0. Clobbers x1-x3.
// uart_poll -> w0 = the next received byte from either console, or -1 when none is waiting (does not block).
.global uart_poll
uart_poll:
    ldr     x1, =UART0_FR
    ldr     w0, [x1]
    tbz     w0, #4, 9f
#if defined(HDR_ENABLED) && (!defined(HDR_MUTATE) || HDR_MUTATE != 3)
    ldr     x3, =hdr_base
    ldr     x3, [x3]
    cbz     x3, 8f
    ldr     w0, [x3, #0x18]
    tbnz    w0, #4, 8f
    ldr     w0, [x3]
    and     w0, w0, #0xFF
    ret
#endif
8:  mov     w0, #-1
    ret
9:  ldr     x2, =UART0_DR
    ldr     w0, [x2]
    and     w0, w0, #0xFF
    ret
// uart_putc_text(w0): a character of model text; '\n' goes out as "\r\n" so serial terminals return
// to column 0 (decoded tokens carry bare LF). Clobbers what uart_putc clobbers.
.global uart_putc_text
uart_putc_text:
    cmp     w0, #'\n'
    b.ne    uart_putc
    stp     x0, x30, [sp, #-16]!
    mov     w0, #'\r'
    bl      uart_putc
    ldp     x0, x30, [sp], #16
    b       uart_putc
uart_getc:
    ldr     x1, =UART0_FR
    ldr     x2, =UART0_DR
8:  ldr     w0, [x1]
    tbz     w0, #4, 9f
#if defined(HDR_ENABLED) && (!defined(HDR_MUTATE) || HDR_MUTATE != 3)
    ldr     x3, =hdr_base
    ldr     x3, [x3]
    cbz     x3, 10f
    ldr     w0, [x3, #0x18]
    tbnz    w0, #4, 10f         // header RXFE
    ldr     w0, [x3]
    and     w0, w0, #0xFF
    ret
10:
#endif
    yield                       // RXFE: poll (no interrupt controller set up)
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
.section .bss
.balign 8
.global smp_go
smp_go: .skip 8
