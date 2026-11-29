// Device tree probe (Pi 5). The firmware enters the kernel with x0 = address of the flattened device
// tree it built (bcm2712-rpi-5-b.dtb plus its own edits); boot.S saves it in boot_dtb. The /chosen
// node says where the firmware put the initramfs: linux,initrd-start and linux,initrd-end (big
// endian, 4 or 8 bytes). fdt_report prints
//   DTB at 0x........ initrd 0x........-0x........      (or "no initrd in /chosen", "no DTB")
// and stores the range in fdt_initrd (start, end; 0 if absent) for model_locate. Minimal walker:
// the header (magic 0xd00dfeed, off_dt_struct +8, off_dt_strings +12) and the structure tokens
// BEGIN_NODE 1, END_NODE 2, PROP 3, NOP 4, END 9 (devicetree spec 0.4, section 5). Only the
// top-level node "chosen" is searched. Bounded by totalsize. Pi 5 only (QEMU virt passes a DTB too,
// without an initrd unless -initrd is given).
#include "platform.inc"
.global fdt_report
.global boot_dtb
.global fdt_initrd
.equ FDT_MAGIC, 0xd00dfeed
.section .text
// be32(x0 = address) -> w0. Clobbers nothing else.
.macro BE32 dst, addr
    ldr     \dst, [\addr]
    rev     \dst, \dst
.endm
// fdt_report(): see above. Clobbers x0-x17; x19-x28 survive.
fdt_report:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ldr     x0, =fdt_initrd
    stp     xzr, xzr, [x0]
    ldr     x0, =boot_dtb
    ldr     x19, [x0]               // DTB base
    cbz     x19, 90f
    tst     x19, #3
    b.ne    90f
    ldr     x1, =RAM_END
    cmp     x19, x1
    b.hs    90f
    BE32    w2, x19
    ldr     w3, =FDT_MAGIC
    cmp     w2, w3
    b.ne    90f
    add     x0, x19, #4
    BE32    w20, x0                 // totalsize
    add     x20, x19, x20           // end of the blob
    add     x0, x19, #8
    BE32    w2, x0
    add     x21, x19, x2            // structure block
    add     x0, x19, #12
    BE32    w2, x0
    add     x22, x19, x2            // strings block
    mov     x9, #0                  // depth
    mov     x10, #0                 // 1 while inside /chosen (depth 1)
    mov     x11, #0                 // initrd start
    mov     x12, #0                 // initrd end
1:  cmp     x21, x20
    b.hs    50f
    BE32    w2, x21
    add     x21, x21, #4
    cmp     w2, #1
    b.eq    10f
    cmp     w2, #2
    b.eq    20f
    cmp     w2, #3
    b.eq    30f
    cmp     w2, #4
    b.eq    1b
    b       50f                     // END (9) or anything unknown
10: // BEGIN_NODE: name, NUL-terminated, padded to 4
    add     x9, x9, #1
    mov     x10, #0
    cmp     x9, #2                  // a child of the root
    b.ne    12f
    adr     x3, s_chosen
    mov     x4, #0
11: ldrb    w5, [x21, x4]
    ldrb    w6, [x3, x4]
    cmp     w5, w6
    b.ne    12f
    add     x4, x4, #1
    cbnz    w6, 11b
    mov     x10, #1
12: ldrb    w5, [x21], #1           // skip the name
    cbnz    w5, 12b
    add     x21, x21, #3
    and     x21, x21, #-4
    b       1b
20: // END_NODE
    sub     x9, x9, #1
    mov     x10, #0
    b       1b
30: // PROP: len, nameoff, value (padded to 4)
    BE32    w13, x21                // len
    add     x0, x21, #4
    BE32    w14, x0                 // nameoff
    add     x21, x21, #8            // value
    cbz     x10, 39f
    add     x14, x22, x14           // name
    adr     x3, s_istart
    bl      fdt_streq
    cbz     w0, 32f
    bl      fdt_val
    mov     x11, x0
    b       39f
32: adr     x3, s_iend
    bl      fdt_streq
    cbz     w0, 39f
    bl      fdt_val
    mov     x12, x0
39: add     x21, x21, x13
    add     x21, x21, #3
    and     x21, x21, #-4
    b       1b
50: ldr     x0, =fdt_initrd
    stp     x11, x12, [x0]
    mov     x21, x11                // uart_put_hex64 clobbers x1-x6, x11, x12
    mov     x22, x12
    adr     x0, m_dtb
    bl      uart_puts
    mov     x0, x19
    bl      uart_put_hex64
    cbz     x21, 60f
    adr     x0, m_initrd
    bl      uart_puts
    mov     x0, x21
    bl      uart_put_hex64
    mov     w0, #'-'
    bl      uart_putc
    mov     x0, x22
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    b       99f
60: adr     x0, m_noinitrd
    bl      uart_puts
    b       99f
90: adr     x0, m_nodtb
    bl      uart_puts
    ldr     x0, =boot_dtb
    ldr     x0, [x0]
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// fdt_streq(x14 = name, x3 = expected) -> w0 = 1 if equal. Clobbers x4-x6.
fdt_streq:
    mov     x4, #0
1:  ldrb    w5, [x14, x4]
    ldrb    w6, [x3, x4]
    cmp     w5, w6
    b.ne    2f
    add     x4, x4, #1
    cbnz    w6, 1b
    mov     w0, #1
    ret
2:  mov     w0, #0
    ret
// fdt_val(x21 = value, x13 = len) -> x0 = 4- or 8-byte big-endian value (0 for other lengths).
// Clobbers x4, x5.
fdt_val:
    mov     x0, #0
    cmp     x13, #4
    b.ne    1f
    ldr     w0, [x21]
    rev     w0, w0
    ret
1:  cmp     x13, #8
    b.ne    2f
    ldr     w4, [x21]
    rev     w4, w4
    ldr     w5, [x21, #4]
    rev     w5, w5
    orr     x0, x5, x4, lsl #32
2:  ret
.section .rodata
s_chosen:   .asciz "chosen"
s_istart:   .asciz "linux,initrd-start"
s_iend:     .asciz "linux,initrd-end"
m_dtb:      .asciz "DTB at 0x"
m_initrd:   .asciz " initrd 0x"
m_noinitrd: .asciz " no initrd in /chosen\r\n"
m_nodtb:    .asciz "no DTB (x0 at entry = 0x"
m_nl:       .asciz "\r\n"
.section .bss
.balign 8
boot_dtb:   .skip 8
fdt_initrd: .skip 16
