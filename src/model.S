// Finds and validates the model file. See model.inc for the delivery modes and header.
#include "model.inc"
.global model_locate
.global model_report
.section .text
// model_locate() -> w0 status (0 ok, 1 none: first word is zero, 2 invalid header),
//                   x1 base address, x2 total size (0 unless ok). Clobbers x3-x5.
model_locate:
#ifdef MODEL_LINKED
    ldr     x1, =__model_start
    ldr     x3, =__model_end
    sub     x3, x3, x1              // largest size the linked section can hold
#else
    ldr     x1, =MODEL_BASE
    ldr     x3, =MODEL_MAX
#endif
    ldr     x4, [x1]
    cbz     x4, 1f
    ldr     x5, =MODEL_MAGIC
    cmp     x4, x5
    b.ne    2f
    ldr     w4, [x1, #8]
    cmp     w4, #MODEL_VERSION
    b.ne    2f
    ldr     w4, [x1, #12]
    cmp     w4, #MODEL_HDR_SIZE
    b.ne    2f
    ldr     x2, [x1, #16]
    cmp     x2, #MODEL_HDR_SIZE
    b.lo    2f
    cmp     x2, x3
    b.hi    2f
    mov     w0, #0
    ret
1:  mov     w0, #1
    mov     x2, #0
    ret
2:  mov     w0, #2
    mov     x2, #0
    ret
// model_report() prints "MODEL none", "MODEL invalid" or "MODEL ok size=<hex64>".
model_report:
    stp     x29, x30, [sp, #-16]!
    bl      model_locate
    cmp     w0, #1
    b.eq    1f
    cmp     w0, #2
    b.eq    2f
    stp     x2, xzr, [sp, #-16]!
    adr     x0, m_ok
    bl      uart_puts
    ldp     x0, xzr, [sp], #16
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    b       9f
1:  adr     x0, m_none
    bl      uart_puts
    b       9f
2:  adr     x0, m_bad
    bl      uart_puts
9:  ldp     x29, x30, [sp], #16
    ret
.section .rodata
m_ok:   .asciz "MODEL ok size="
m_none: .asciz "MODEL none\r\n"
m_bad:  .asciz "MODEL invalid\r\n"
m_nl:   .asciz "\r\n"
