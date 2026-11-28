// Kernel entry called from _start after boot setup (EL1, NEON enabled).

.global main
.section .text
main:
    stp     x29, x30, [sp, #-16]!
    adr     x0, banner
    bl      uart_puts
    movi    v0.16b, #0          // would trap if NEON were disabled
    adr     x0, neon_ok
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret

.section .rodata
banner:  .asciz "Hello from bare-metal Pi Zero 2 W\r\n"
neon_ok: .asciz "NEON OK\r\n"
