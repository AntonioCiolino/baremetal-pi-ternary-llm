// EL1 exception vector table. Every entry branches to fault_handler, which reports
// ESR/FAR/ELR over the UART and parks. Nothing in this kernel expects an exception, so
// any one means a bug (bad mapping, alignment fault, stack overrun, undefined opcode).

.global vector_table
.global fault_handler

.section .text.vectors, "ax"
.balign 2048
vector_table:
.rept 16
    .balign 0x80
    b       fault_handler
.endr

.section .text
fault_handler:
    mrs     x19, esr_el1
    mrs     x20, far_el1
    mrs     x21, elr_el1
    // The fault may be caused by the MMU mapping itself (for example the UART being
    // unmapped), so switch the MMU and D-cache off before printing. RES1 bits only,
    // identical to the boot value. Memory is identity mapped so the PC stays valid.
    ldr     x0, =0x30D00800
    msr     sctlr_el1, x0
    isb
    adr     x0, msg_exc
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_hex32
    adr     x0, msg_far
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_hex32
    adr     x0, msg_elr
    bl      uart_puts
    mov     w0, w21
    bl      uart_put_hex32
    adr     x0, msg_fail
    bl      uart_puts
1:  wfe
    b       1b

.section .rodata
msg_exc:  .asciz "EXCEPTION esr="
msg_far:  .asciz " far="
msg_elr:  .asciz " elr="
msg_fail: .asciz "\r\nSELFTEST FAIL\r\n"
