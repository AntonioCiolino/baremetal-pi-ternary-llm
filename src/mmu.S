// Identity-mapped MMU and cache setup for core 0 at EL1. Called once from boot.S after
// .bss is cleared and before any other code touches peripherals.
//
// Layout (4KB granule, 39-bit VA, translation starts at level 1):
//   0x00000000 .. RAM_END           Normal, write-back cacheable, inner shareable
//   RAM_END    .. 0x3F000000        unmapped (faults)
//   0x3F000000 .. 0x40000000        Device-nGnRnE (BCM2710 peripherals, UART)
//   0x40000000 .. 0x80000000        Device-nGnRnE (ARM local peripherals)
//   guard arena (from link.ld)      4KB pages in Normal memory, last page invalid
// The page tables live in .bss and are written with the MMU off.

// RAM_END: top of ARM-visible RAM we map. 448MB leaves room for the GPU split on a
// 512MB Zero 2 W. QEMU raspi3b has more RAM, only this much is mapped.
.equ RAM_END,     0x1C000000
.equ PERI_START,  0x3F000000
.equ LOCAL_START, 0x40000000

// MAIR_EL1: index 0 = Device-nGnRnE (0x00), index 1 = Normal WB RW-allocate (0xFF).
.equ MAIR_VAL,    0xFF00
// TCR_EL1: T0SZ=25 (39-bit), IRGN0=ORGN0=WB WA, SH0=inner shareable, TG0=4KB,
// EPD1=1 (TTBR1 walks disabled), IPS=0 (32-bit PA, enough for everything mapped).
.equ TCR_VAL,     (25 | (1 << 8) | (1 << 10) | (3 << 12) | (1 << 23))
// SCTLR_EL1: RES1 bits 0x30D00800 | M (bit 0) | C (bit 2) | I (bit 12). A, WXN, SA stay 0.
.equ SCTLR_VAL,   (0x30D00800 | (1 << 0) | (1 << 2) | (1 << 12))

// Descriptor bits. AF=1 (bit 10), SH (bits 9:8), AttrIndx (bits 4:2), bit 0 = valid.
.equ D_NORMAL_BLK, ((1 << 10) | (3 << 8) | (1 << 2) | 1)      // 2MB/1GB block, Normal
.equ D_NORMAL_PG,  ((1 << 10) | (3 << 8) | (1 << 2) | 3)      // 4KB page, Normal
// Device blocks: outer shareable, never executable (PXN bit 53, UXN bit 54).
.equ D_DEVICE_BLK, ((1 << 10) | (2 << 8) | (0 << 2) | 1 | (3 << 53))

.global mmu_init

.section .text
mmu_init:
    mov     x15, x30
    ldr     x9, =l1_table
    ldr     x10, =l2_table
    ldr     x11, =l3_guard

    // L1[0] -> L2 table, L1[1] = 1GB Device block at 0x40000000.
    orr     x0, x10, #3
    str     x0, [x9]
    ldr     x1, =(D_DEVICE_BLK | LOCAL_START)
    str     x1, [x9, #8]

    // L2: 512 x 2MB blocks covering the first 1GB.
    ldr     x2, =D_NORMAL_BLK
    ldr     x3, =D_DEVICE_BLK
    ldr     x4, =RAM_END
    ldr     x5, =PERI_START
    mov     x6, #0                  // address of this 2MB block
    mov     x7, #0                  // byte offset into L2
1:  cmp     x6, x4
    b.hs    2f
    orr     x0, x6, x2
    b       4f
2:  cmp     x6, x5
    b.lo    5f                      // gap between RAM_END and peripherals: leave invalid
    orr     x0, x6, x3
4:  str     x0, [x10, x7]
5:  add     x6, x6, #0x200000
    add     x7, x7, #8
    cmp     x7, #4096
    b.ne    1b

    // Guard arena: replace its 2MB L2 entry with a table of 4KB pages, last one invalid.
    ldr     x4, =__guard_start
    lsr     x0, x4, #21
    lsl     x0, x0, #3
    orr     x1, x11, #3
    str     x1, [x10, x0]
    ldr     x2, =D_NORMAL_PG
    mov     x7, #0                  // page index
6:  lsl     x0, x7, #12
    add     x0, x0, x4
    orr     x0, x0, x2
    str     x0, [x11, x7, lsl #3]
    add     x7, x7, #1
    cmp     x7, #511                // pages 0..510 valid, page 511 stays invalid
    b.ne    6b

    // Translation registers.
    ldr     x0, =MAIR_VAL
    msr     mair_el1, x0
    ldr     x0, =TCR_VAL
    msr     tcr_el1, x0
    msr     ttbr0_el1, x9
    dsb     sy
    isb

    // Drop anything firmware left in the caches or TLBs: clean+invalidate D cache by
    // set/way (this also pushes out the table stores above), invalidate I cache and TLBs.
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

.section .bss
.balign 4096
l1_table: .skip 4096
.balign 4096
l2_table: .skip 4096
.balign 4096
l3_guard: .skip 4096
