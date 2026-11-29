#include "platform.inc"
// EL1 exception vector table. Every entry branches to fault_handler, which reports
// ESR/FAR/ELR over the UART and parks. Nothing in this kernel expects an exception, so
// any one means a bug (bad mapping, alignment fault, stack overrun, undefined opcode).

.global vector_table
.global fault_handler

.section .text.vectors, "ax"
.balign 2048
vector_table:
#ifdef HDR_ENABLED
// Current EL with SP_EL1: the synchronous (0x200) and SError (0x380) entries first give the header
// UART's guarded accessors (hdruart.S) a chance to recover from an abort; all other faults go
// to fault_handler unchanged.
.rept 4
    .balign 0x80
    b       fault_handler
.endr
    .balign 0x80
    b       hdr_sync_stub
.rept 2
    .balign 0x80
    b       fault_handler
.endr
    .balign 0x80
    b       hdr_serr_stub
.rept 8
    .balign 0x80
    b       fault_handler
.endr
#else
.rept 16
    .balign 0x80
    b       fault_handler
.endr
#endif

.section .text
fault_handler:
    mrs     x19, esr_el1
    mrs     x20, far_el1
    mrs     x21, elr_el1
#if defined(HDR_ENABLED) && defined(PLAT_PI5)
    // A fault caused by the header UART itself (FAR in the RP1 window or the PCIe root complex
    // block, or an SError) must not recurse through the fan-out while reporting: switch the header
    // console off first. Any other fault is reported on both consoles.
    lsr     x0, x19, #26
    cmp     x0, #0x2f
    b.eq    .Lhdr_off
    lsr     x0, x20, #30
    cmp     x0, #(RP1_BASE >> 30)
    b.eq    .Lhdr_off
    cmp     x0, #(PCIE_RC_BASE >> 30)
    b.ne    .Lhdr_keep
.Lhdr_off:
    ldr     x0, =hdr_base
    str     xzr, [x0]
.Lhdr_keep:
#endif
    // Several cores can fault at once: the first one prints, the others park. The lock is
    // an exclusive pair, which needs Normal memory, so it is skipped if the MMU is off.
    mrs     x0, sctlr_el1
    tbz     x0, #0, 3f
    ldr     x1, =fault_lock
    mov     w2, #1
2:  ldaxr   w3, [x1]
    cbnz    w3, 4f
    stlxr   w4, w2, [x1]
    cbnz    w4, 2b
    b       3f
4:  wfe
    b       4b
3:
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
    mov     x0, x20
    bl      uart_put_hex64
    adr     x0, msg_elr
    bl      uart_puts
    mov     x0, x21
    bl      uart_put_hex64
    adr     x0, msg_core
    bl      uart_puts
    CORE_ID x0
    add     w0, w0, #'0'
    bl      uart_putc
    adr     x0, msg_fail
    bl      uart_puts
1:  wfe
    b       1b

.section .rodata
msg_exc:  .asciz "EXCEPTION esr="
msg_far:  .asciz " far="
msg_elr:  .asciz " elr="
msg_core: .asciz " core="
msg_fail: .asciz "\r\nSELFTEST FAIL\r\n"
.section .bss
.balign 8
fault_lock: .skip 8
