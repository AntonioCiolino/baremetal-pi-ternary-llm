// Test kernel only (-DMEM_TEST, tests/run-sdtests.sh --mem): memory map, allocator and mmu_set_ro/rw
// on whatever DTB QEMU's loader put at FDT_TEST (tools/mkfdt.py builds them together with the
// expected output). Prints between "MEMTEST BEGIN" and "MEMTEST END" the /mem report right after
// mem_init, the results of a fixed allocator sequence and the report again; the script compares
// that text with the manifest computed independently in Python. The mmu_set_ro/rw checks print
// their own PASS / FAIL lines. Returns the failure count in x0 (main.S then prints the verdict).
#ifdef MEM_TEST
#include "model.inc"
.global mem_test
.equ L2_ORG, ((RAM_BASE >> 30) << 30)
.section .text
// mt_hex(x0 = label, x1 = value): label, 16 hex digits, CRLF. Preserves x19-x28.
mt_hex:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    bl      uart_puts
    mov     x0, x19
    bl      uart_put_hex64
    adr     x0, m_crlf
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// mt_mib(x0 = label, x1 = bytes): label, MiB in decimal, CRLF.
mt_mib:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    bl      uart_puts
    lsr     x0, x19, #20
    bl      uart_put_dec
    adr     x0, m_crlf
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// mt_check(x0 = condition (nonzero = pass), x1 = PASS text, x2 = FAIL text) -> x0 = 0 pass / 1 fail.
mt_check:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    cbz     x0, 1f
    adr     x0, m_pass
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    mov     x0, #0
    b       2f
1:  adr     x0, m_fail
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    mov     x0, #1
2:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// l2desc(x0 = address) -> x0 = its L2 block descriptor.
l2desc:
    ldr     x1, =L2_ORG
    sub     x0, x0, x1
    lsr     x0, x0, #21
    ldr     x1, =l2_table
    ldr     x0, [x1, x0, lsl #3]
    ret
mem_test:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x21, #0
    bl      mem_init
    adr     x0, m_begin
    bl      uart_puts
    bl      mem_report
    mov     x0, #1                  // a1: one byte, owner 1 -> one granule
    mov     x1, #1
    bl      mem_alloc
    mov     x19, x0
    adr     x0, m_a1
    mov     x1, x19
    bl      mt_hex
    mov     x0, #(5 << 20)          // a2: 5 MiB, owner 2 -> three granules
    mov     x1, #2
    bl      mem_alloc
    mov     x20, x0
    adr     x0, m_a2
    mov     x1, x20
    bl      mt_hex
    ldr     x0, =0x7FFFFFFFFFF      // a3: far too big
    mov     x1, #3
    bl      mem_alloc
    mov     x1, x0
    adr     x0, m_a3
    bl      mt_hex
    mov     x0, x20                 // shrink a2 to 2 MiB: the third granule returns
    mov     x1, #(2 << 20)
    bl      mem_shrink
    mov     x1, x0
    adr     x0, m_shrink
    bl      mt_mib
    mov     x0, #(2 << 20)          // a4: first fit lands on the freed granule
    mov     x1, #3
    bl      mem_alloc
    mov     x1, x0
    adr     x0, m_a4
    bl      mt_hex
    mov     x0, #2                  // owner 2 frees its two remaining granules
    bl      mem_free_owner
    mov     x1, x0
    adr     x0, m_fo
    bl      mt_mib
    bl      mem_largest
    mov     x22, x0
    mov     x23, x1
    mov     x1, x22
    adr     x0, m_lb
    bl      mt_hex
    mov     x1, x23
    adr     x0, m_ls
    bl      mt_mib
    mov     x0, x23                 // a5: the whole largest extent
    mov     x1, #4
    bl      mem_alloc
    mov     x1, x0
    adr     x0, m_a5
    bl      mt_hex
    bl      mem_free_bytes
    mov     x1, x0
    adr     x0, m_ff
    bl      mt_mib
    bl      mem_report
    adr     x0, m_end
    bl      uart_puts
    // mmu_set_ro / mmu_set_rw on a free granule
    mov     x0, #(2 << 20)
    mov     x1, #5
    bl      mem_alloc
    mov     x24, x0
    cbnz    x24, 1f
    adr     x0, m_fail
    bl      uart_puts
    adr     x0, m_nogran
    bl      uart_puts
    add     x21, x21, #1
    b       9f
1:  mov     x0, x24                 // no model in this run: mmu.S left the whole model window read-only
    add     x1, x24, #0x200000
    bl      mmu_set_rw
    ldr     x1, =0x1122334455667788
    str     x1, [x24]
    mov     x0, x24
    add     x1, x24, #0x200000
    bl      mmu_set_ro
    mov     w19, w0
    mov     x0, x24
    bl      l2desc
    ubfx    x20, x0, #7, #1         // AP[2]
    ldr     x1, [x24]
    ldr     x2, =0x1122334455667788
    cmp     x1, x2
    cset    x1, eq
    cmp     w19, #0
    cset    x2, eq
    and     x1, x1, x2
    and     x1, x1, x20
    mov     x0, x1
    adr     x1, m_ro
    adr     x2, m_ro
    bl      mt_check
    add     x21, x21, x0
    mov     x0, x24
    add     x1, x24, #0x200000
    bl      mmu_set_rw
    mov     w19, w0
    mov     x0, x24
    bl      l2desc
    ubfx    x20, x0, #7, #1
    ldr     x1, =0x99AABBCCDDEEFF00
    str     x1, [x24]
    ldr     x2, [x24]
    cmp     x1, x2
    cset    x1, eq
    cmp     w19, #0
    cset    x2, eq
    and     x1, x1, x2
    cmp     x20, #0
    cset    x2, eq
    and     x0, x1, x2
    adr     x1, m_rw
    adr     x2, m_rw
    bl      mt_check
    add     x21, x21, x0
    // refused requests change nothing and return 1
    mov     x0, x24
    bl      l2desc
    mov     x22, x0                 // descriptor before
    add     x0, x24, #0x1000       // unaligned start
    add     x1, x24, #0x200000
    bl      mmu_set_ro
    mov     w19, w0
    ldr     x0, =(RAM_BASE + 0x200000)  // below MODEL_BASE
    ldr     x1, =(RAM_BASE + 0x400000)
    bl      mmu_set_ro
    orr     w19, w19, w0, lsl #1
    ldr     x0, =RAM_END            // beyond RAM_END
    ldr     x1, =(RAM_END + 0x200000)
    bl      mmu_set_ro
    orr     w19, w19, w0, lsl #2
    mov     x0, x24
    bl      l2desc
    cmp     x0, x22
    cset    x1, eq
    cmp     w19, #7
    cset    x2, eq
    and     x0, x1, x2
    adr     x1, m_ref
    adr     x2, m_ref
    bl      mt_check
    add     x21, x21, x0
    mov     x0, #5
    bl      mem_free_owner
9:  mov     x0, x21
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #96
    ret
.section .rodata
m_crlf:   .asciz "\r\n"
m_begin:  .asciz "MEMTEST BEGIN\r\n"
m_end:    .asciz "MEMTEST END\r\n"
m_a1:     .asciz "ALLOC a1 0x"
m_a2:     .asciz "ALLOC a2 0x"
m_a3:     .asciz "ALLOC a3 0x"
m_a4:     .asciz "ALLOC a4 0x"
m_a5:     .asciz "ALLOC a5 0x"
m_shrink: .asciz "SHRINK freed MiB "
m_fo:     .asciz "FREE_OWNER freed MiB "
m_lb:     .asciz "LARGEST base 0x"
m_ls:     .asciz "LARGEST MiB "
m_ff:     .asciz "FREE MiB "
m_pass:   .asciz "PASS mem "
m_fail:   .asciz "FAIL mem "
m_ro:     .asciz "mmu_set_ro: L2 descriptor read-only, data readable\r\n"
m_rw:     .asciz "mmu_set_rw: L2 descriptor writable again, data writable\r\n"
m_ref:    .asciz "mmu_set_ro refuses unaligned, below MODEL_BASE and beyond RAM_END requests, descriptor unchanged\r\n"
m_nogran: .asciz "no free granule for the mmu test\r\n"
#endif
