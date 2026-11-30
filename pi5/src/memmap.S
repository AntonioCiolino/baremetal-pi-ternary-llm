// Physical memory map and allocator (FEAT-001 of pi5-sd-loader).
//
// One byte per 2 MiB granule of RAM_BASE..RAM_END (RAM_MB / 2 bytes, 4064 on the default build):
//   0     free
//   0xFF  reserved (firmware, kernel image, DTB, initrd, anything outside the DTB's /memory)
//   n     owned by slot n-1 (its model file or its arena), n = 1..8 (any value 1..0xFE works)
// 2 MiB is also the MMU block size (mmu.S), so a granule can be remapped read-only on its own.
//
// mem_init builds the map: everything reserved, then the DTB's /memory ranges freed (granules
// fully inside a range; with no usable DTB or no /memory node RAM_BASE..RAM_END is free), then
// reserved again: RAM_BASE..MODEL_BASE (kernel, .bss, page tables, stacks, guard arena), the DTB
// blob, the /chosen initrd range, the memreserve and /reserved-memory ranges (rounded outward to
// whole granules), MODEL_BASE..heap_start when models were found (mmu.S maps that read-only), and
// finally the initramfs model files from slot_tab (owner = slot + 1). That is
// what Linux honours from the same DTB; no other guard is invented.
//
// mem_alloc is first fit over contiguous free granules. All functions are callable from C-less
// assembly with x0-x7 arguments, return in x0 (x1), clobber x0-x12 and keep x19-x28.
// -DMEM_MUTATE (test only) ignores the memreserve and /reserved-memory ranges.
#include "model.inc"
.global mem_init
.global mem_alloc
.global mem_shrink
.global mem_free_owner
.global mem_owned_bytes
.global mem_free_bytes
.global mem_largest
.global mem_run_end
.global mem_report
.global chat_mem_cmd
.global mem_map
.equ MEM_GRAN, (RAM_MB >> 1)
.section .text
// mem_mark(x0 = start, x1 = end (exclusive), w2 = value, w3 = 0 round outward / 1 round inward):
// sets the map bytes of the granules covered. Addresses are clamped to RAM_BASE..RAM_END. Clobbers x4-x7.
mem_mark:
    ldr     x4, =RAM_BASE
    ldr     x5, =RAM_END
    cmp     x0, x4
    csel    x0, x4, x0, lo
    cmp     x1, x5
    csel    x1, x5, x1, hi
    cmp     x1, x0
    b.ls    9f
    ldr     x6, =0x1FFFFF
    sub     x0, x0, x4
    sub     x1, x1, x4
    cbnz    w3, 2f
    bic     x0, x0, x6              // outward
    add     x1, x1, x6
    bic     x1, x1, x6
    b       3f
2:  add     x0, x0, x6              // inward
    bic     x0, x0, x6
    bic     x1, x1, x6
3:  lsr     x0, x0, #21
    lsr     x1, x1, #21
    mov     x7, #MEM_GRAN
    cmp     x1, x7
    csel    x1, x7, x1, hi
    cmp     x1, x0
    b.ls    9f
    ldr     x7, =mem_map
4:  strb    w2, [x7, x0]
    add     x0, x0, #1
    cmp     x0, x1
    b.lo    4b
9:  ret
// mem_init(): see above. Call after model_scan (it reads slot_n and slot_tab) and after fdt_memmap.
mem_init:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    ldr     x0, =mem_map
    mov     x1, #MEM_GRAN
    mov     w2, #0xFF
1:  strb    w2, [x0], #1
    subs    x1, x1, #1
    b.ne    1b
    ldr     x4, =fdt_mm
    ldr     x1, [x4]
    cbz     x1, 5f
    ldr     x19, =mem_ranges
    ldr     x20, [x19]
    cbz     x20, 5f
    add     x19, x19, #8
2:  ldp     x0, x1, [x19], #16
    mov     w2, #0
    mov     w3, #1
    bl      mem_mark
    subs    x20, x20, #1
    b.ne    2b
    b       6f
5:  ldr     x0, =RAM_BASE
    ldr     x1, =RAM_END
    mov     w2, #0
    mov     w3, #0
    bl      mem_mark
6:  ldr     x0, =RAM_BASE           // kernel image, .bss, page tables, stacks, guard arena
#ifdef MODEL_LINKED
    ldr     x1, =heap_start
    ldr     x1, [x1]
#else
    ldr     x1, =MODEL_BASE
#endif
    mov     w2, #0xFF
    mov     w3, #0
    bl      mem_mark
#ifndef MODEL_LINKED
    ldr     x4, =slot_n             // mmu.S maps the model chain it found read-only (a file with a bad
    ldr     x4, [x4]                // header after the first one included): never hand that out
    cbz     x4, 15f
    ldr     x0, =MODEL_BASE
    ldr     x1, =heap_start
    ldr     x1, [x1]
    mov     w2, #0xFF
    mov     w3, #0
    bl      mem_mark
15:
#endif
    ldr     x4, =fdt_mm             // the DTB blob
    ldr     x0, [x4]
    cbz     x0, 7f
    ldp     x0, x1, [x4, #8]
    mov     w2, #0xFF
    mov     w3, #0
    bl      mem_mark
7:  ldr     x4, =fdt_initrd         // the range /chosen says the firmware used for the initramfs
    ldp     x0, x1, [x4]
    cbz     x0, 8f
    mov     w2, #0xFF
    mov     w3, #0
    bl      mem_mark
8:
#ifndef MEM_MUTATE
    ldr     x4, =fdt_mm
    ldr     x1, [x4]
    cbz     x1, 12f
    ldr     x19, =rsv_ranges
    ldr     x20, [x19]
    cbz     x20, 12f
    add     x19, x19, #8
9:  ldp     x0, x1, [x19], #16      // memreserve block and /reserved-memory children
    mov     w2, #0xFF
    mov     w3, #0
    bl      mem_mark
    subs    x20, x20, #1
    b.ne    9b
12:
#endif
    ldr     x19, =slot_n            // the initramfs model files, owner = slot + 1
    ldr     x20, [x19]
    mov     x21, #0
13: cmp     x21, x20
    b.hs    14f
    ldr     x4, =slot_tab
    add     x4, x4, x21, lsl #5
    ldp     x0, x1, [x4]
    add     x1, x0, x1
    add     w2, w21, #1
    mov     w3, #0
    bl      mem_mark
    add     x21, x21, #1
    b       13b
14: ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// mem_alloc(x0 = bytes, x1 = owner 1..254) -> x0 = base (2 MiB aligned) or 0. First fit; the size is
// rounded up to whole granules. Clobbers x0-x8.
mem_alloc:
    cbz     x0, 8f
    cbz     x1, 8f
    cmp     x1, #0xFF
    b.hs    8f
    ldr     x2, =(MEM_GRAN << 21)
    cmp     x0, x2
    b.hi    8f
    ldr     x3, =0x1FFFFF
    add     x0, x0, x3
    lsr     x0, x0, #21             // granules wanted
    ldr     x4, =mem_map
    mov     x5, #MEM_GRAN
    mov     x6, #0                  // index
    mov     x7, #0                  // free granules in a row ending at x6
1:  cmp     x6, x5
    b.hs    8f
    ldrb    w8, [x4, x6]
    cbnz    w8, 2f
    add     x7, x7, #1
    cmp     x7, x0
    b.hs    3f
    add     x6, x6, #1
    b       1b
2:  mov     x7, #0
    add     x6, x6, #1
    b       1b
3:  add     x2, x6, #1
    sub     x2, x2, x0              // first granule
    mov     x3, x2
    add     x6, x2, x0
4:  strb    w1, [x4, x3]
    add     x3, x3, #1
    cmp     x3, x6
    b.lo    4b
    ldr     x0, =RAM_BASE
    add     x0, x0, x2, lsl #21
    ret
8:  mov     x0, #0
    ret
// mem_shrink(x0 = base, x1 = bytes to keep) -> x0 = bytes freed. base is the first granule of an
// allocation; the granules after the kept ones that have the same owner, contiguous, become free.
// Keep 0 frees the whole run. Clobbers x0-x7.
mem_shrink:
    ldr     x2, =RAM_BASE
    sub     x3, x0, x2
    ldr     x4, =0x1FFFFF
    tst     x3, x4
    b.ne    8f
    cmp     x0, x2
    b.lo    8f
    lsr     x3, x3, #21
    mov     x5, #MEM_GRAN
    cmp     x3, x5
    b.hs    8f
    ldr     x6, =mem_map
    ldrb    w7, [x6, x3]            // owner
    cbz     w7, 8f
    cmp     w7, #0xFF
    b.eq    8f
    add     x1, x1, x4
    lsr     x1, x1, #21
    add     x3, x3, x1              // first granule to free
    mov     x0, #0
1:  cmp     x3, x5
    b.hs    9f
    ldrb    w1, [x6, x3]
    cmp     w1, w7
    b.ne    9f
    strb    wzr, [x6, x3]
    add     x0, x0, #0x200000
    add     x3, x3, #1
    b       1b
8:  mov     x0, #0
9:  ret
// mem_run_end(x0 = base) -> x0 = end (exclusive) of the run of granules with the owner of base's
// granule, starting at base; 0 when base is not an owned granule. Clobbers x0-x5.
mem_run_end:
    ldr     x2, =RAM_BASE
    sub     x3, x0, x2
    ldr     x4, =0x1FFFFF
    tst     x3, x4
    b.ne    8f
    cmp     x0, x2
    b.lo    8f
    lsr     x3, x3, #21
    mov     x5, #MEM_GRAN
    cmp     x3, x5
    b.hs    8f
    ldr     x4, =mem_map
    ldrb    w1, [x4, x3]
    cbz     w1, 8f
    cmp     w1, #0xFF
    b.eq    8f
1:  add     x3, x3, #1
    cmp     x3, x5
    b.hs    2f
    ldrb    w0, [x4, x3]
    cmp     w0, w1
    b.eq    1b
2:  lsl     x0, x3, #21
    add     x0, x0, x2
    ret
8:  mov     x0, #0
    ret
// mem_free_owner(x0 = owner) -> x0 = bytes freed. Clobbers x0-x5.
mem_free_owner:
    ldr     x4, =mem_map
    mov     x5, #MEM_GRAN
    mov     x2, #0
    mov     x3, #0
    cbz     x0, 9f
1:  ldrb    w1, [x4, x3]
    cmp     w1, w0
    b.ne    2f
    strb    wzr, [x4, x3]
    add     x2, x2, #0x200000
2:  add     x3, x3, #1
    cmp     x3, x5
    b.lo    1b
9:  mov     x0, x2
    ret
// mem_owned_bytes(x0 = owner) -> x0 = bytes held by that owner. Clobbers x1-x4.
mem_owned_bytes:
    ldr     x4, =mem_map
    mov     x2, #MEM_GRAN
    mov     x1, #0
    mov     x3, #0
    cbz     x0, 9f
1:  ldrb    w5, [x4, x3]
    cmp     w5, w0
    cinc    x1, x1, eq
    add     x3, x3, #1
    cmp     x3, x2
    b.lo    1b
9:  lsl     x0, x1, #21
    ret
// mem_free_bytes() -> x0 = free bytes. Clobbers x1-x4.
mem_free_bytes:
    ldr     x1, =mem_map
    mov     x2, #MEM_GRAN
    mov     x0, #0
1:  ldrb    w3, [x1], #1
    cmp     w3, #0
    cinc    x0, x0, eq
    subs    x2, x2, #1
    b.ne    1b
    lsl     x0, x0, #21
    ret
// mem_largest() -> x0 = base, x1 = bytes of the largest free extent (first one on ties); 0, 0 if none.
// Clobbers x0-x8.
mem_largest:
    ldr     x2, =mem_map
    mov     x3, #MEM_GRAN
    mov     x4, #0                  // index
    mov     x5, #0                  // best length
    mov     x6, #0                  // best start
    mov     x7, #0                  // current length
1:  cmp     x4, x3
    b.hs    4f
    ldrb    w8, [x2, x4]
    cbnz    w8, 3f
    add     x7, x7, #1
    cmp     x7, x5
    b.ls    2f
    mov     x5, x7
    sub     x6, x4, x7
    add     x6, x6, #1
2:  add     x4, x4, #1
    b       1b
3:  mov     x7, #0
    add     x4, x4, #1
    b       1b
4:  lsl     x1, x5, #21
    ldr     x0, =RAM_BASE
    add     x0, x0, x6, lsl #21
    cbnz    x5, 5f
    mov     x0, #0
5:  ret
// mem_report(): prints "mem free X MiB largest Y MiB", then one line per run of equal map bytes:
//   free 0xSTART-0xEND / rsv 0xSTART-0xEND / slot N 0xSTART-0xEND   (END exclusive)
mem_report:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    adr     x0, m_free
    bl      uart_puts
    bl      mem_free_bytes
    lsr     x0, x0, #20
    bl      uart_put_dec
    adr     x0, m_largest
    bl      uart_puts
    bl      mem_largest
    mov     x0, x1
    lsr     x0, x0, #20
    bl      uart_put_dec
    adr     x0, m_mib
    bl      uart_puts
    ldr     x23, =mem_map
    mov     x22, #MEM_GRAN
    mov     x19, #0
1:  cmp     x19, x22
    b.hs    9f
    ldrb    w21, [x23, x19]
    mov     x20, x19
2:  add     x20, x20, #1
    cmp     x20, x22
    b.hs    3f
    ldrb    w0, [x23, x20]
    cmp     w0, w21
    b.eq    2b
3:  cbz     w21, 4f
    cmp     w21, #0xFF
    b.eq    5f
    adr     x0, m_slot
    bl      uart_puts
    sub     w0, w21, #1
    bl      uart_put_dec
    adr     x0, m_sp0x
    bl      uart_puts
    b       6f
4:  adr     x0, m_freerun
    bl      uart_puts
    b       6f
5:  adr     x0, m_rsv
    bl      uart_puts
6:  ldr     x24, =RAM_BASE
    add     x0, x24, x19, lsl #21
    bl      uart_put_hex64
    adr     x0, m_dash0x
    bl      uart_puts
    ldr     x24, =RAM_BASE
    add     x0, x24, x20, lsl #21
    bl      uart_put_hex64
    adr     x0, m_nl
    bl      uart_puts
    mov     x19, x20
    b       1b
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #80
    ret
// chat_mem_cmd(x0 = line, x1 = length) -> w0 = 1 when the line is exactly "/mem" (handled).
chat_mem_cmd:
    cmp     x1, #4
    b.ne    1f
    ldr     w2, [x0]
    ldr     w3, =0x6d656d2f         // "/mem"
    cmp     w2, w3
    b.ne    1f
    stp     x29, x30, [sp, #-16]!
    bl      mem_report
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
1:  mov     w0, #0
    ret
.section .rodata
m_free:     .asciz "mem free "
m_largest:  .asciz " MiB largest "
m_mib:      .asciz " MiB\r\n"
m_slot:     .asciz "slot "
m_sp0x:     .asciz " 0x"
m_dash0x:   .asciz "-0x"
m_freerun:  .asciz "free 0x"
m_rsv:      .asciz "rsv 0x"
m_nl:       .asciz "\r\n"
.section .bss
.balign 8
mem_map:    .skip MEM_GRAN
