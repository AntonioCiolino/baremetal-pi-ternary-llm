// Identity-mapped MMU and cache setup for core 0 at EL1. Called once from boot.S after
// .bss is cleared and before any other code touches peripherals.
//
// Layout (4KB granule, 39-bit VA, translation starts at level 1). Nothing is both
// writable and executable (SCTLR_EL1.WXN is also set).
//   RAM_BASE .. RAM_BASE + 0x80000  unmapped (firmware stub area, catches null pointers; the
//                                   Zero 2 W and the Pi 5 have RAM_BASE 0, QEMU virt 0x40000000)
//   .text                           4KB pages, read-only, executable
//   .rodata                         4KB pages, read-only, no execute
//   .data                           4KB pages, read-write, no execute
//   rest of the first 2MB           unmapped
//   model (file at MODEL_BASE, or    2MB blocks, read-only, no execute. File mode: up to
//     linked .model, 2MB aligned)    the header total size rounded up to 2MB (the whole
//                                   MODEL_MAX window if no valid header)
//   other RAM up to RAM_END         2MB blocks, read-write, no execute (heap, KV cache;
//                                   heap_start = first 2MB block after the model)
//   .bss + page tables + stack      4KB pages, read-write, no execute; the page below the
//                                   stack (__stack_guard) is invalid, so overflow faults
//   guard arena (from link.ld)      4KB pages, read-write, last page invalid
//   RAM_END    .. 0x3F000000        unmapped (faults)
//   0x3F000000 .. 0x40000000        Device-nGnRnE (BCM2710 peripherals, UART)
//   0x40000000 .. 0x80000000        Device-nGnRnE (ARM local peripherals)
// Pi 5 with the header UART (not -DHDR_OFF): also 0x1f00000000 (1GB, the RP1 window) and
// 0x1000000000 (1GB, PCIe root complex registers) as Device-nGnRnE blocks.
// Zero 2 W as listed above (one L2 table for the first GB). Pi 5 and QEMU virt (PLAT_PSCI, see
// platform.inc): RAM_BASE .. RAM_END can span several GB, so L1 gets one entry per GB, each
// pointing at its own L2 table (L2_TABLES = 8 reserved, contiguous, indexed from the GB that holds
// RAM_BASE), 40-bit physical addresses (TCR_EL1.IPS), and the peripherals (UART) are one 1GB
// Device-nGnRnE block at DEV_BASE (Pi 5 0x1040000000, virt 0). Everything else is unmapped.
// All RAM is Normal, write-back cacheable, inner shareable. The page tables live in .bss
// and are written with the MMU off.
// RAM_END: top of RAM we map (platform.inc: RAM_BASE + RAM_MB, 8128 MB by default on the Pi 5).
#include "model.inc"
// GPU_MEM_MB and RAM_END live in platform.inc (the engine sizes its heap from RAM_END).
// L2_ORIGIN: address of the GB whose L2 table is l2_table (contiguous tables follow it).
.equ L2_ORIGIN,   ((RAM_BASE >> 30) << 30)
// l2idx \dst, \addr: byte offset of the L2 descriptor for \addr in l2_table.
.macro l2idx dst, addr
.if L2_ORIGIN != 0
    ldr     \dst, =L2_ORIGIN
    sub     \dst, \addr, \dst
    lsr     \dst, \dst, #21
.else
    lsr     \dst, \addr, #21
.endif
    lsl     \dst, \dst, #3
.endm
.equ PERI_START,  0x3F000000
.equ LOCAL_START, 0x40000000

// MAIR_EL1: index 0 = Device-nGnRnE (0x00), index 1 = Normal WB RW-allocate (0xFF).
.equ MAIR_VAL,    0xFF00
// TCR_EL1: T0SZ=25 (39-bit), IRGN0=ORGN0=WB WA, SH0=inner shareable, TG0=4KB,
// EPD1=1 (TTBR1 walks disabled), IPS=0 (32-bit PA, enough for everything mapped).
.equ TCR_VAL,     (25 | (1 << 8) | (1 << 10) | (3 << 12) | (1 << 23) | (2 << 32))  // IPS=40-bit PA
// SCTLR_EL1: RES1 bits 0x30D00800 | M (bit 0) | C (bit 2) | I (bit 12) | WXN (bit 19).
// A and SA stay 0.
.equ SCTLR_VAL,   (0x30D00800 | (1 << 0) | (1 << 2) | (1 << 12) | (1 << 19))

// Descriptor bits. AF=1 (bit 10), SH (bits 9:8), AttrIndx (bits 4:2), bit 0 = valid.
// Access permissions: AP[2] (bit 7) = read-only. PXN (bit 53) and UXN (bit 54) = no execute.
// Nothing runs at EL0, so UXN is always set.
.equ D_NORMAL_BASE, ((1 << 10) | (3 << 8) | (1 << 2))         // AF, inner shareable, Normal
.equ D_RW_BLK,     (D_NORMAL_BASE | 1 | (3 << 53))            // 2MB block, RW, no execute
.equ D_RO_BLK,     (D_RW_BLK | (1 << 7))                      // 2MB block, RO, no execute
.equ D_PAGE_RW,    (D_NORMAL_BASE | 3 | (3 << 53))            // 4KB page, RW, no execute
.equ D_PAGE_RO,    (D_PAGE_RW | (1 << 7))                     // 4KB page, RO, no execute
.equ D_PAGE_RX,    (D_NORMAL_BASE | 3 | (1 << 7) | (1 << 54)) // 4KB page, RO, executable
// Device blocks: outer shareable, never executable (PXN bit 53, UXN bit 54).
.equ D_DEVICE_BLK, ((1 << 10) | (2 << 8) | (0 << 2) | 1 | (3 << 53))

.global mmu_init
.global mmu_enable
.global heap_start
.global mmu_set_ro
.global mmu_set_rw
.global l2_table

.section .text
mmu_init:
    mov     x14, x30
    ldr     x9, =l1_table
    ldr     x10, =l2_table

    // L1: one entry per GB of RAM, each -> its own 4KB L2 table (reserved in .bss, contiguous);
    // L1[DEV_BASE >> 30] = 1GB Device block.
    ldr     x4, =RAM_END
    ldr     x6, =L2_ORIGIN
    mov     x7, x10                 // L2 table for the GB at x6
    mov     x8, #0
    mov     x5, #0x40000000         // 1GB
20: cmp     x6, x4
    b.hs    21f
    lsr     x0, x6, #30
    orr     x1, x7, #3
    str     x1, [x9, x0, lsl #3]
    add     x6, x6, x5
    add     x7, x7, #4096
    add     x8, x8, #1
    cmp     x8, #L2_TABLES
    b.lo    20b
21: ldr     x1, =(D_DEVICE_BLK | DEV_BASE)
    ldr     x0, =DEV_BASE
    lsr     x0, x0, #30
    str     x1, [x9, x0, lsl #3]
#ifdef PLAT_PI5
    // PCIe root complex registers and the SD controller (sdhci.S, SD_BASE 0x1000fff000) share the 1GB
    // Device block at 0x1000000000 (L1 slot 64), on every Pi 5 build (hdruart.S needs it only with
    // HDR_ENABLED). Device-nGnRnE loads are non-posted, so an unreachable window aborts at the load.
    ldr     x1, =(D_DEVICE_BLK | (PCIE_RC_BASE & ~0x3FFFFFFF))
    ldr     x0, =PCIE_RC_BASE
    lsr     x0, x0, #30
    str     x1, [x9, x0, lsl #3]
#ifdef HDR_ENABLED
    // Header UART (hdruart.S): the RP1 window (CPU 0x1f00000000, L1 slot 124) as one more 1GB block.
    ldr     x1, =(D_DEVICE_BLK | RP1_BASE)
    ldr     x0, =RP1_BASE
    lsr     x0, x0, #30
    str     x1, [x9, x0, lsl #3]
#endif
#endif
    // L2: 2MB RW blocks for [RAM_BASE, RAM_END), everything else invalid.
    ldr     x2, =D_RW_BLK
    ldr     x3, =RAM_BASE
    ldr     x6, =L2_ORIGIN          // address of this 2MB block
    mov     x7, #0                  // byte offset into the L2 tables
1:  cmp     x6, x3
    b.lo    5f
    cmp     x6, x4
    b.hs    5f
    orr     x0, x6, x2
    str     x0, [x10, x7]
5:  add     x6, x6, #0x200000
    add     x7, x7, #8
    cmp     x7, #L2_TABLES, lsl #12 // L2_TABLES tables x 512 entries x 8 bytes
    b.ne    1b
    // First 2MB block: 4KB pages with per-section permissions. Pages outside the three
    // ranges stay invalid.
    ldr     x3, =l3_low
    orr     x0, x3, #3
    str     x0, [x10]
    ldr     x0, =__text_start
    ldr     x1, =__text_end
    ldr     x2, =D_PAGE_RX
    bl      map_pages
    ldr     x0, =__text_end
    ldr     x1, =__rodata_end
    ldr     x2, =D_PAGE_RO
    bl      map_pages
    ldr     x0, =__rodata_end
    ldr     x1, =__data_end
    ldr     x2, =D_PAGE_RW
    bl      map_pages
    // Model weights: read-only 2MB blocks. Linked build: from __model_start up to
    // __model_end rounded up. Default build: the MODEL_MAX bytes at MODEL_BASE where the
    // firmware loads the model file (see model.inc).
#ifdef MODEL_LINKED
    ldr     x0, =__model_start
    ldr     x1, =__model_end
#else
    // Read-only only up to the real end of the model files: they sit back to back, each at the next
    // 2MB boundary after the previous one (at most MODEL_SLOTS), and their headers are read here
    // with the MMU and caches off. If the first header is not plausible (bad magic, size below 256
    // or above MODEL_MAX) the whole MODEL_MAX window stays read-only. A bad later header ends the
    // chain there; the heap starts above the last good file.
    ldr     x0, =MODEL_BASE
    ldr     x1, =(MODEL_BASE + MODEL_MAX)
    mov     x6, x0
    ldr     x7, =(MODEL_BASE + MODEL_MAX)
    mov     x8, #0
    ldr     x5, =MODEL_MAGIC
    ldr     x3, =0x1FFFFF
25: cmp     x8, #MODEL_SLOTS
    b.hs    26f
    cmp     x6, x7
    b.hs    26f
    ldr     x4, [x6]
    cmp     x4, x5
    b.ne    26f
    ldr     x4, [x6, #H_TOTAL]
    cmp     x4, #MODEL_HDR_SIZE
    b.lo    26f
    sub     x2, x7, x6
    cmp     x4, x2
    b.hi    26f
    add     x6, x6, x4
    add     x6, x6, x3
    bic     x6, x6, x3
    add     x8, x8, #1
    b       25b
26: cbz     x8, 27f
    mov     x1, x6
27:
#endif
    ldr     x4, =0x1FFFFF
    add     x1, x1, x4
    bic     x1, x1, x4
    ldr     x4, =heap_start
#ifdef MODEL_LINKED
    ldr     x5, =__guard_end        // everything above the guard arena is free RAM
    str     x5, [x4]
#else
    str     x1, [x4]                // heap starts at the first 2MB block after the model
#endif
    ldr     x2, =D_RO_BLK
13: cmp     x0, x1
    b.hs    14f
    l2idx   x4, x0
    orr     x5, x0, x2
    str     x5, [x10, x4]
    add     x0, x0, #0x200000
    b       13b
    // .bss, page tables and stack: 4KB pages, the page at __stack_guard stays invalid.
14: ldr     x3, =l3_high
    ldr     x4, =__bss_start
    l2idx   x0, x4
    orr     x1, x3, #3
    str     x1, [x10, x0]
    ldr     x0, =__bss_start
    ldr     x1, =__bss_end
    ldr     x2, =D_PAGE_RW
    bl      map_pages
    // Four stacks (one per core), each [guard page (invalid)][64KB], stride __stack_stride.
    mov     x13, #4
    ldr     x16, =__stack_base
    ldr     x17, =__stack_stride
16: mov     x0, x16
    add     x1, x16, #0x10000
    ldr     x2, =D_PAGE_RW
    bl      map_pages
    add     x16, x16, x17
    subs    x13, x13, #1
    b.ne    16b
    // Guard arena: replace its 2MB L2 entry with a table of 4KB pages, last one invalid.
    ldr     x11, =l3_guard
    ldr     x4, =__guard_start
    l2idx   x0, x4
    orr     x1, x11, #3
    str     x1, [x10, x0]
    ldr     x2, =D_PAGE_RW
    mov     x7, #0                  // page index
6:  lsl     x0, x7, #12
    add     x0, x0, x4
    orr     x0, x0, x2
    str     x0, [x11, x7, lsl #3]
    add     x7, x7, #1
    cmp     x7, #511                // pages 0..510 valid, page 511 stays invalid
    b.ne    6b

    mov     x0, #1
    bl      mmu_enable
    ret     x14
// mmu_set_ro / mmu_set_rw (x0 = start, x1 = end): rewrite the L2 block descriptors of the 2 MB
// blocks [start, end) as read-only or read-write (both no execute), then dsb ish; tlbi vmalle1is;
// dsb ish; isb. Both addresses must be 2 MB aligned, start at or above MODEL_BASE (the first blocks
// are 4KB pages and the kernel's) and end at or below RAM_END; otherwise nothing changes.
// -> w0 0 done, 1 refused. Clobbers x0-x6.
mmu_set_ro:
    ldr     x2, =D_RO_BLK
    b       mmu_set_attr
mmu_set_rw:
    ldr     x2, =D_RW_BLK
mmu_set_attr:
    orr     x3, x0, x1
    ldr     x4, =0x1FFFFF
    tst     x3, x4
    b.ne    8f
    ldr     x3, =MODEL_BASE
    cmp     x0, x3
    b.lo    8f
    ldr     x3, =RAM_END
    cmp     x1, x3
    b.hi    8f
    ldr     x3, =l2_table
1:  cmp     x0, x1
    b.hs    2f
    l2idx   x5, x0
    orr     x6, x0, x2
    str     x6, [x3, x5]
    add     x0, x0, #0x200000
    b       1b
2:  dsb     ish
    tlbi    vmalle1is
    dsb     ish
    isb
    mov     w0, #0
    ret
8:  mov     w0, #1
    ret
// Translation registers, caches and MMU on, with the tables mmu_init built. x0 != 0: first
// clean and invalidate the D cache by set/way (core 0, which may inherit firmware state).
// x0 == 0: secondary cores, whose caches start invalid, only invalidate I cache and TLBs.
mmu_enable:
    mov     x15, x30
    mov     x13, x0
    ldr     x9, =l1_table
    ldr     x0, =MAIR_VAL
    msr     mair_el1, x0
    ldr     x0, =TCR_VAL
    msr     tcr_el1, x0
    msr     ttbr0_el1, x9
    dsb     sy
    isb

    // Drop anything firmware left in the caches or TLBs: clean+invalidate D cache by
    // set/way (this also pushes out the table stores above), invalidate I cache and TLBs.
    cbz     x13, 12f
    mrs     x0, clidr_el1
    and     x3, x0, #0x7000000
    lsr     x3, x3, #23             // 2 x Level of Coherence
    cbz     x3, 12f
    mov     x10, #0                 // 2 x current cache level
7:  add     x2, x10, x10, lsr #1
    lsr     x1, x0, x2
    and     x1, x1, #7
    cmp     x1, #2
    b.lt    11f                     // no data cache at this level
    msr     csselr_el1, x10
    isb
    mrs     x1, ccsidr_el1
    and     x2, x1, #7
    add     x2, x2, #4              // log2(line bytes)
    mov     x4, #0x3FF
    and     x4, x4, x1, lsr #3      // max way
    clz     w5, w4                  // way field shift
    mov     x7, #0x7FFF
    and     x7, x7, x1, lsr #13     // max set
8:  mov     x9, x4
9:  lsl     x6, x9, x5
    lsl     x12, x7, x2
    orr     x6, x6, x12
    orr     x6, x6, x10
    dc      cisw, x6
    subs    x9, x9, #1
    b.ge    9b
    subs    x7, x7, #1
    b.ge    8b
11: add     x10, x10, #2
    cmp     x3, x10
    b.gt    7b
12: dsb     sy
    ic      iallu
    tlbi    vmalle1
    dsb     sy
    isb

    // Turn the MMU and both caches on.
    ldr     x0, =SCTLR_VAL
    msr     sctlr_el1, x0
    isb
    ret     x15

// map_pages(x0 = start, x1 = end, x2 = page attributes, x3 = level 3 table): writes one
// 4KB page descriptor for each page in [start, end). Both addresses are page aligned and
// inside the 2MB block that x3 describes. Clobbers x0, x4, x5.
map_pages:
1:  cmp     x0, x1
    b.hs    2f
    lsr     x4, x0, #12
    and     x4, x4, #511
    orr     x5, x0, x2
    str     x5, [x3, x4, lsl #3]
    add     x0, x0, #4096
    b       1b
2:  ret
.section .bss
// First free RAM address above the model (2MB aligned), set by mmu_init. The engine
// carves its KV cache and scratch from heap_start up to RAM_END.
.balign 8
heap_start: .skip 8
.balign 4096
l1_table: .skip 4096
.balign 4096
l2_table: .skip 4096
.skip (L2_TABLES - 1) * 4096        // L2 tables for the following GBs, contiguous
.if (RAM_END - L2_ORIGIN) > (L2_TABLES << 30)
.error "RAM_END is beyond the L2 tables reserved in mmu.S (raise L2_TABLES)"
.endif
.balign 4096
l3_guard: .skip 4096
.balign 4096
l3_low: .skip 4096
.balign 4096
l3_high: .skip 4096
