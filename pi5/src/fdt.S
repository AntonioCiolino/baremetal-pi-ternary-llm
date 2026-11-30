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
.global fdt_memmap
.global fdt_mm
.global mem_ranges
.global rsv_ranges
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

// ---- Memory map from the DTB (FEAT-001 of pi5-sd-loader) ----
// fdt_memmap() -> w0 1 when boot_dtb is a usable DTB, else 0 (and nothing stored). Collects
//   /memory*            reg ranges (root #address-cells/#size-cells, 1 or 2 cells each, default 2/2)
//   /reserved-memory/*  children's reg ranges (cells of the reserved-memory node, default 2/2)
//   the memreserve block (header off_mem_rsvmap, big-endian u64 address/size pairs ending 0,0)
// Each list is a bss struct { u64 count; { u64 start; u64 end (exclusive) } x 32 }: mem_ranges holds
// the /memory ranges, rsv_ranges the reserved ones (reserved-memory children and memreserve
// entries). More than 32 entries in a list are dropped with a printed note. fdt_mm holds
// { u64 valid; u64 blob start; u64 blob end; u64 overflow flag; u32 root ac, root sc, rsv ac, rsv sc }.
// Every read is bounded by the header's totalsize, and totalsize must end inside RAM; reg values
// whose length is not a whole number of entries, zero sizes and wrapping ranges are skipped quietly.
// Clobbers x0-x17; x19-x28 survive.
.equ MM_VALID, 0
.equ MM_START, 8
.equ MM_END,   16
.equ MM_OVF,   24
.equ MM_RAC,   32
.equ MM_RSC,   36
.equ MM_QAC,   40
.equ MM_QSC,   44
fdt_memmap:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    ldr     x0, =fdt_mm
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    mov     w1, #2
    stp     w1, w1, [x0, #32]
    stp     w1, w1, [x0, #40]
    ldr     x0, =mem_ranges
    str     xzr, [x0]
    ldr     x0, =rsv_ranges
    str     xzr, [x0]
    ldr     x0, =boot_dtb
    ldr     x19, [x0]
    cbz     x19, 90f
    tst     x19, #3
    b.ne    90f
    ldr     x1, =RAM_BASE
    cmp     x19, x1
    b.lo    90f
    ldr     x1, =RAM_END
    add     x2, x19, #40
    cmp     x2, x1                  // the 40-byte header must lie inside RAM
    b.hi    90f
    BE32    w2, x19
    ldr     w3, =FDT_MAGIC
    cmp     w2, w3
    b.ne    90f
    add     x0, x19, #4
    BE32    w20, x0                 // totalsize
    cmp     x20, #40
    b.lo    90f
    add     x20, x19, x20           // end of the blob
    cmp     x20, x1
    b.hi    90f
    add     x0, x19, #8
    BE32    w2, x0
    add     x21, x19, x2            // structure block
    add     x0, x19, #12
    BE32    w2, x0
    add     x22, x19, x2            // strings block
    tst     x21, #3
    b.ne    90f
    cmp     x21, x20
    b.hs    90f
    cmp     x22, x20
    b.hs    90f
    ldr     x0, =fdt_mm
    mov     x1, #1
    str     x1, [x0, #MM_VALID]
    stp     x19, x20, [x0, #MM_START]
    // memreserve block
    add     x0, x19, #16
    BE32    w2, x0
    add     x23, x19, x2
1:  add     x5, x23, #16
    cmp     x5, x20
    b.hi    5f
    ldr     x6, [x23]
    rev     x6, x6
    ldr     x7, [x23, #8]
    rev     x7, x7
    cbnz    x7, 2f
    cbz     x6, 5f                  // (0, 0) ends the block
    b       3f
2:  add     x2, x6, x7
    cmp     x2, x6
    b.lo    3f                      // wraps: skip
    ldr     x0, =rsv_ranges
    mov     x1, x6
    bl      mm_add
3:  add     x23, x23, #16
    b       1b
5:  // structure block
    mov     x23, #0                 // depth (root = 1)
    mov     x24, #0                 // kind of the current depth-2 node: 1 memory, 2 reserved-memory
10: add     x0, x21, #4
    cmp     x0, x20
    b.hi    60f
    BE32    w2, x21
    add     x21, x21, #4
    cmp     w2, #1
    b.eq    20f
    cmp     w2, #2
    b.eq    30f
    cmp     w2, #3
    b.eq    40f
    cmp     w2, #4
    b.eq    10b
    b       60f                     // END (9) or anything unknown
20: // BEGIN_NODE: find the NUL inside the blob first, then match the name
    add     x23, x23, #1
    mov     x14, x21
21: ldrb    w5, [x21], #1
    cmp     x21, x20
    b.hi    60f
    cbnz    w5, 21b
    add     x21, x21, #3
    and     x21, x21, #-4
    cmp     x23, #2
    b.ne    10b
    mov     x24, #0
    mov     x7, #1
    adr     x3, s_memory
    bl      fdt_meq
    cbz     w0, 22f
    ldrb    w0, [x14, #6]
    cbz     w0, 23f
    cmp     w0, #'@'
    b.ne    22f
23: mov     x24, #1
    b       10b
22: mov     x7, #0
    adr     x3, s_resmem
    bl      fdt_meq
    cbz     w0, 10b
    mov     x24, #2
    ldr     x0, =fdt_mm
    mov     w1, #2
    stp     w1, w1, [x0, #MM_QAC]
    b       10b
30: // END_NODE
    cbz     x23, 60f
    sub     x23, x23, #1
    b       10b
40: // PROP: len, nameoff, value (padded to 4); the value must lie inside the blob
    add     x0, x21, #8
    cmp     x0, x20
    b.hi    60f
    BE32    w13, x21
    add     x0, x21, #4
    BE32    w14, x0
    add     x21, x21, #8
    add     x0, x21, x13
    cmp     x0, x20
    b.hi    60f
    add     x14, x22, x14           // name
    mov     x7, #0
    cmp     x23, #1
    b.eq    41f
    cmp     x23, #2
    b.eq    45f
    cmp     x23, #3
    b.eq    47f
    b       49f
41: adr     x3, s_acells            // root: #address-cells, #size-cells
    bl      fdt_meq
    cbz     w0, 42f
    mov     x15, #MM_RAC
    b       43f
42: adr     x3, s_scells
    bl      fdt_meq
    cbz     w0, 49f
    mov     x15, #MM_RSC
43: bl      fdt_val
    sub     x1, x0, #1
    cmp     x1, #1
    b.hi    49f                     // only 1 or 2 cells
    ldr     x2, =fdt_mm
    str     w0, [x2, x15]
    b       49f
45: cmp     x24, #1
    b.eq    46f
    cmp     x24, #2
    b.ne    49f
    adr     x3, s_acells            // the reserved-memory node's own cell sizes
    bl      fdt_meq
    cbz     w0, 451f
    mov     x15, #MM_QAC
    b       43b
451: adr    x3, s_scells
    bl      fdt_meq
    cbz     w0, 49f
    mov     x15, #MM_QSC
    b       43b
46: adr     x3, s_reg               // /memory*: reg
    bl      fdt_meq
    cbz     w0, 49f
    mov     x16, #MM_RAC
    ldr     x17, =mem_ranges
    bl      fdt_regs
    b       49f
47: cmp     x24, #2                 // child of /reserved-memory: reg
    b.ne    49f
    adr     x3, s_reg
    bl      fdt_meq
    cbz     w0, 49f
    mov     x16, #MM_QAC
    ldr     x17, =rsv_ranges
    bl      fdt_regs
49: add     x21, x21, x13
    add     x21, x21, #3
    and     x21, x21, #-4
    b       10b
60: ldr     x0, =fdt_mm
    ldr     x1, [x0, #MM_OVF]
    cbz     x1, 61f
    adr     x0, m_ovf
    bl      uart_puts
61: mov     w0, #1
    b       99f
90: mov     w0, #0
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
    ret
// mm_add(x0 = list, x1 = start, x2 = end): appends one range, or sets the overflow flag when the
// list holds 32. Clobbers x3, x10.
mm_add:
    ldr     x3, [x0]
    cmp     x3, #32
    b.hs    1f
    add     x10, x0, #8
    add     x10, x10, x3, lsl #4
    stp     x1, x2, [x10]
    add     x3, x3, #1
    str     x3, [x0]
    ret
1:  ldr     x10, =fdt_mm
    mov     x3, #1
    str     x3, [x10, #MM_OVF]
    ret
// fdt_meq(x14 = name, x3 = expected, x7 = 1 prefix match / 0 whole name, x20 = blob end) -> w0.
// Never reads at or beyond x20. Clobbers x4-x6.
fdt_meq:
    mov     x4, #0
1:  ldrb    w6, [x3, x4]
    cbnz    w6, 2f
    cbnz    w7, 8f
2:  add     x5, x14, x4
    cmp     x5, x20
    b.hs    9f
    ldrb    w5, [x5]
    cmp     w5, w6
    b.ne    9f
    add     x4, x4, #1
    cbnz    w6, 1b
8:  mov     w0, #1
    ret
9:  mov     w0, #0
    ret
// fdt_regs(x21 = value, x13 = length, x16 = offset in fdt_mm of the address-cells word (size-cells
// follows), x17 = list): adds every (address, size) entry. Ignores the property when the length is
// not a whole number of entries. Clobbers x0-x12, x15 (the return address is kept in x15).
fdt_regs:
    mov     x15, x30
    ldr     x0, =fdt_mm
    ldr     w8, [x0, x16]
    add     x16, x16, #4
    ldr     w9, [x0, x16]
    add     w11, w8, w9
    lsl     w11, w11, #2            // bytes per entry (8 or 12 or 16)
    udiv    x12, x13, x11
    msub    x0, x12, x11, x13
    cbnz    x0, 9f
    cbz     x12, 9f
    mov     x7, x21
1:  mov     x6, #0
    mov     x5, x8
2:  ldr     w0, [x7], #4
    rev     w0, w0
    lsl     x6, x6, #32
    orr     x6, x6, x0
    subs    x5, x5, #1
    b.ne    2b
    mov     x4, #0
    mov     x5, x9
3:  ldr     w0, [x7], #4
    rev     w0, w0
    lsl     x4, x4, #32
    orr     x4, x4, x0
    subs    x5, x5, #1
    b.ne    3b
    cbz     x4, 5f
    add     x2, x6, x4
    cmp     x2, x6
    b.lo    5f
    mov     x0, x17
    mov     x1, x6
    bl      mm_add
5:  subs    x12, x12, #1
    b.ne    1b
9:  ret     x15

.section .rodata
s_chosen:   .asciz "chosen"
s_istart:   .asciz "linux,initrd-start"
s_iend:     .asciz "linux,initrd-end"
m_dtb:      .asciz "DTB at 0x"
m_initrd:   .asciz " initrd 0x"
m_noinitrd: .asciz " no initrd in /chosen\r\n"
m_nodtb:    .asciz "no DTB (x0 at entry = 0x"
m_nl:       .asciz "\r\n"
s_memory:   .asciz "memory"
s_resmem:   .asciz "reserved-memory"
s_acells:   .asciz "#address-cells"
s_scells:   .asciz "#size-cells"
s_reg:      .asciz "reg"
m_ovf:      .asciz "fdt: more than 32 memory ranges, extra ones ignored\r\n"
.section .bss
.balign 8
boot_dtb:   .skip 8
fdt_initrd: .skip 16
.balign 8
fdt_mm:     .skip 48
mem_ranges: .skip (8 + 32 * 16)
rsv_ranges: .skip (8 + 32 * 16)
