// FAT32 reader on top of sd_read (task pi5-sd-loader, FEAT-003). Read only, MBR + FAT32 only.
//   fat_mount()                         -> w0 0 ok / 1 read error / 2 bad signature / 3 no FAT32 partition /
//                                          4 bad BPB / 5 not FAT32 (prints "fat: <reason>" for every failure)
//   fat_next(x0 cluster)                -> w0 0 next in w1 / 1 end of chain / 2 bad cluster / 3 read error
//   fat_cluster_lba(x0 cluster)         -> x0 absolute LBA of the cluster's first sector
//   fat_dir_open(x0 state, x1 cluster)  state = 32 bytes owned by the caller
//   fat_dir_next(x0 state, x1 out)      -> w0 0 entry / 1 end / 2 error; out (32 bytes): +0 name 11 raw bytes,
//                                          +11 attr, +12 first cluster (u32), +16 size (u32). Deleted (0xE5),
//                                          long-name (attr 0x0F) and volume-label entries are skipped, 0x00 ends.
//   fat_find(x0 dir cluster, x1 name11) -> w0 0 found (x1 cluster, x2 size, x3 attr) / 1 not found / 2 error;
//                                          name11 = 11 raw upper-case bytes ("MODELS     ", "BITNET  BIN")
//   fat_read(x0 first cluster, x1 size, x2 dest, x3 progress) -> w0 0 ok / 1 read error / 2 bad cluster /
//                                          3 chain ends early / 4 chain loop / 5 size exceeds volume.
//                                          Writes exactly `size` bytes. progress (0 = none) is called as
//                                          progress(x0 bytes done, x1 size) after every sd_read group and may
//                                          clobber x0-x17 only. Failures print "fat: <reason>".
// All clobber x0-x17 and keep x19-x28. Every cluster number, size and chain read from the card is checked
// (range, loop by Brent's cycle test, size against the volume); nothing outside the partition is read.
// One 512-byte FAT sector cache and one directory sector cache (keyed by LBA, dropped at mount).
// -DFAT_MUTATE (test builds): fat_read assumes contiguous clusters and never follows the FAT.
#include "platform.inc"
.global fat_mount
.global fat_next
.global fat_cluster_lba
.global fat_dir_open
.global fat_dir_next
.global fat_find
.global fat_read
.global fat_vol
// fat_vol offsets
.equ V_PLBA,   0        // u64 partition start LBA
.equ V_PSEC,   8        // u64 partition sectors
.equ V_FAT,    16       // u64 absolute LBA of FAT 1
.equ V_DATA,   24       // u64 absolute LBA of cluster 2
.equ V_CLUS,   32       // u32 cluster count
.equ V_SPC,    36       // u32 sectors per cluster
.equ V_ROOT,   40       // u32 root cluster
.equ V_FATSZ,  44       // u32 sectors per FAT
.equ V_MOUNT,  48       // u32 mounted
.equ V_CBYTES, 52       // u32 bytes per cluster
.equ V_FCACHE, 56       // u64 LBA held in fat_fbuf (0 = none)
.equ V_DCACHE, 64       // u64 LBA held in fat_dbuf (0 = none)
.equ FAT_MAXRUN, 2048   // blocks per sd_read call
.section .text
// fat_rd(x0 abs lba, x1 count, x2 dest) -> w0 0 ok / 1 failed (prints). Inside the partition only.
fat_rd:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x9, =fat_vol
    ldr     x10, [x9, #V_PLBA]
    ldr     x11, [x9, #V_PSEC]
    add     x11, x11, x10           // partition end (exclusive)
    cmp     x0, x10
    b.lo    1f
    add     x12, x0, x1
    cmp     x12, x0                 // wrapped
    b.lo    1f
    cmp     x12, x11
    b.hi    1f
    bl      sd_read
    cbz     w0, 2f
    adr     x0, m_rderr
    bl      uart_puts
    mov     w0, #1
    b       2f
1:  adr     x0, m_outside
    bl      uart_puts
    mov     w0, #1
2:  ldp     x29, x30, [sp], #16
    ret
// fat_mount() -> w0 rc. Uses fat_dbuf as scratch (before the partition is known sd_read is called directly).
fat_mount:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ldr     x19, =fat_vol
    str     wzr, [x19, #V_MOUNT]
    str     xzr, [x19, #V_FCACHE]
    str     xzr, [x19, #V_DCACHE]
    ldr     x20, =fat_dbuf
    mov     x0, #0
    mov     x1, #1
    mov     x2, x20
    bl      sd_read
    cbnz    w0, 90f
    ldrh    w0, [x20, #510]
    mov     w1, #0xAA55
    cmp     w0, w1
    b.ne    91f
    mov     x2, #0                  // partition entry index
1:  add     x3, x20, #446
    add     x3, x3, x2, lsl #4
    ldrb    w4, [x3, #4]
    cmp     w4, #0x0B
    b.eq    2f
    cmp     w4, #0x0C
    b.ne    3f
2:  ldr     w5, [x3, #8]            // start LBA
    ldr     w6, [x3, #12]           // sectors
    cbz     w5, 3f                  // a partition cannot start in the MBR
    cbnz    w6, 4f
3:  add     x2, x2, #1
    cmp     x2, #4
    b.lo    1b
    b       92f                     // no FAT32 partition
4:  str     x5, [x19, #V_PLBA]      // (w5/w6 zero-extended by the loads)
    str     x6, [x19, #V_PSEC]
    mov     x0, x5
    mov     x1, #1
    mov     x2, x20
    bl      sd_read
    cbnz    w0, 90f
    ldrh    w0, [x20, #510]
    mov     w1, #0xAA55
    cmp     w0, w1
    b.ne    93f
    ldrh    w0, [x20, #11]          // bytes per sector
    cmp     w0, #512
    b.ne    93f
    ldrb    w1, [x20, #13]          // sectors per cluster: power of two, 1..128
    cbz     w1, 93f
    sub     w2, w1, #1
    tst     w1, w2
    b.ne    93f
    ldrh    w2, [x20, #14]          // reserved sectors
    cbz     w2, 93f
    ldrb    w3, [x20, #16]          // FATs
    cbz     w3, 93f
    cmp     w3, #2
    b.hi    93f
    ldrh    w4, [x20, #22]          // FATSz16 (nonzero: FAT12/16)
    cbnz    w4, 94f
    ldr     w4, [x20, #36]          // FATSz32
    cbz     w4, 93f
    ldr     w5, [x20, #44]          // root cluster
    cmp     w5, #2
    b.lo    93f
    ldr     w6, [x20, #32]          // total sectors (32 bit, else the 16 bit field)
    cbnz    w6, 5f
    ldrh    w6, [x20, #19]
5:  cbz     w6, 93f
    ldr     x7, [x19, #V_PSEC]
    cmp     x6, x7                  // the volume must fit its partition
    b.hi    93f
    umull   x8, w3, w4              // FATs * FATSz32
    add     x8, x8, x2              // data start relative to the partition
    cmp     x8, x6
    b.hs    93f
    sub     x9, x6, x8
    udiv    x9, x9, x1              // cluster count
    mov     x10, #65525
    cmp     x9, x10
    b.lo    94f
    ldr     x10, =0x0FFFFFF5
    cmp     x9, x10
    b.hi    93f
    add     x10, x9, #2             // entries the FAT must hold
    add     x11, x10, #127
    lsr     x11, x11, #7
    cmp     x11, x4                 // FATSz32 * 128 >= count + 2
    b.hi    93f
    cmp     x5, x10                 // root cluster < count + 2
    b.hs    93f
    ldr     x12, [x19, #V_PLBA]
    add     x13, x12, x2
    str     x13, [x19, #V_FAT]
    add     x13, x12, x8
    str     x13, [x19, #V_DATA]
    str     w9, [x19, #V_CLUS]
    str     w1, [x19, #V_SPC]
    str     w5, [x19, #V_ROOT]
    str     w4, [x19, #V_FATSZ]
    lsl     w1, w1, #9
    str     w1, [x19, #V_CBYTES]
    mov     w0, #1
    str     w0, [x19, #V_MOUNT]
    mov     w0, #0
    b       99f
90: adr     x0, m_rderr
    mov     w20, #1
    b       98f
91: adr     x0, m_sig
    mov     w20, #2
    b       98f
92: adr     x0, m_nopart
    mov     w20, #3
    b       98f
93: adr     x0, m_badbpb
    mov     w20, #4
    b       98f
94: adr     x0, m_notfat32
    mov     w20, #5
98: bl      uart_puts
    mov     w0, w20
99: ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// fat_cluster_lba(x0 cluster) -> x0
fat_cluster_lba:
    ldr     x9, =fat_vol
    ldr     w10, [x9, #V_SPC]
    ldr     x11, [x9, #V_DATA]
    sub     x0, x0, #2
    madd    x0, x0, x10, x11
    ret
// fat_next(x0 cluster) -> w0 status, w1 next cluster
fat_next:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    ldr     x19, =fat_vol
    mov     w0, w0                  // zero-extend
    ldr     w9, [x19, #V_CLUS]
    add     x9, x9, #2
    cmp     x0, #2
    b.lo    81f
    cmp     x0, x9
    b.hs    81f
    mov     x20, x0
    ldr     x9, [x19, #V_FAT]
    add     x0, x9, x20, lsr #7     // FAT sector holding the entry
    ldr     x10, [x19, #V_FCACHE]
    cmp     x0, x10
    b.eq    1f
    str     xzr, [x19, #V_FCACHE]
    mov     x21, x0
    ldr     x2, =fat_fbuf
    mov     x1, #1
    bl      fat_rd
    cbnz    w0, 82f
    str     x21, [x19, #V_FCACHE]
1:  ldr     x2, =fat_fbuf
    and     x3, x20, #127
    ldr     w4, [x2, x3, lsl #2]
    and     w4, w4, #0x0FFFFFFF
    mov     w5, #0xFFF8
    movk    w5, #0x0FFF, lsl #16    // 0x0FFFFFF8
    cmp     w4, w5
    b.hs    80f                     // end of chain
    sub     w6, w5, #1              // 0x0FFFFFF7 bad cluster
    cmp     w4, w6
    b.eq    81f
    cmp     w4, #2
    b.lo    81f
    ldr     w6, [x19, #V_CLUS]
    add     w6, w6, #2
    cmp     w4, w6
    b.hs    81f
    mov     w1, w4
    mov     w0, #0
    b       99f
80: mov     w1, #0
    mov     w0, #1
    b       99f
81: mov     w1, #0
    mov     w0, #2
    b       99f
82: mov     w1, #0
    mov     w0, #3
99: ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// fat_dir_open(x0 state, x1 cluster)
fat_dir_open:
    str     x1, [x0]                // +0 current cluster (0 = ended)
    str     xzr, [x0, #8]           // +8 sector index (w), +12 entry index (w)
    str     xzr, [x0, #16]          // +16 clusters walked
    ret
// fat_dir_next(x0 state, x1 out) -> w0 0 entry / 1 end / 2 error
fat_dir_next:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    ldr     x21, =fat_vol
1:  ldr     x0, [x19]
    cbz     x0, 80f                 // ended
    ldr     w9, [x21, #V_CLUS]
    add     x9, x9, #2
    cmp     x0, #2
    b.lo    85f
    cmp     x0, x9
    b.hs    85f
    bl      fat_cluster_lba
    ldr     w9, [x19, #8]
    add     x0, x0, x9              // LBA of the directory sector
    ldr     x10, [x21, #V_DCACHE]
    cmp     x0, x10
    b.eq    2f
    str     xzr, [x21, #V_DCACHE]
    mov     x22, x0
    mov     x1, #1
    ldr     x2, =fat_dbuf
    bl      fat_rd
    cbnz    w0, 86f
    str     x22, [x21, #V_DCACHE]
2:  ldr     w9, [x19, #12]
    ldr     x2, =fat_dbuf
    add     x2, x2, x9, lsl #5      // entry
    ldrb    w3, [x2]
    cbz     w3, 82f                 // end marker: the directory ends here
    cmp     w3, #0xE5
    b.eq    5f
    ldrb    w4, [x2, #11]
    and     w5, w4, #0x3F
    cmp     w5, #0x0F
    b.eq    5f                      // long file name part
    tst     w4, #0x08
    b.ne    5f                      // volume label
    ldr     x5, [x2]                // copy name (11 bytes), attr, cluster, size
    str     x5, [x20]
    ldr     w5, [x2, #8]
    str     w5, [x20, #8]
    strb    w4, [x20, #11]
    ldrh    w5, [x2, #20]
    ldrh    w6, [x2, #26]
    orr     w5, w6, w5, lsl #16
    str     w5, [x20, #12]
    ldr     w5, [x2, #28]
    str     w5, [x20, #16]
    mov     w22, #1                 // 1 = return the entry after advancing
    b       6f
5:  mov     w22, #0
6:  ldr     w9, [x19, #12]          // advance: entry, sector, cluster
    add     w9, w9, #1
    str     w9, [x19, #12]
    cmp     w9, #16
    b.lo    7f
    str     wzr, [x19, #12]
    ldr     w9, [x19, #8]
    add     w9, w9, #1
    str     w9, [x19, #8]
    ldr     w10, [x21, #V_SPC]
    cmp     w9, w10
    b.lo    7f
    str     wzr, [x19, #8]
    ldr     x9, [x19, #16]
    add     x9, x9, #1
    str     x9, [x19, #16]
    ldr     w10, [x21, #V_CLUS]
    cmp     x9, x10
    b.hi    87f                     // more directory clusters than the volume has: loop
    ldr     x0, [x19]
    bl      fat_next
    cbz     w0, 8f
    cmp     w0, #1
    b.ne    85f
    str     xzr, [x19]              // last cluster done
    b       7f
8:  str     x1, [x19]
7:  cbz     w22, 1b
    mov     w0, #0
    b       99f
82: str     xzr, [x19]
80: mov     w0, #1
    b       99f
85: adr     x0, m_baddir
    b       88f
86: mov     w0, #2
    b       99f                     // fat_rd printed
87: adr     x0, m_dirloop
88: bl      uart_puts
    str     xzr, [x19]
    mov     w0, #2
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
// fat_find(x0 dir cluster, x1 name11) -> w0 0 found (x1 cluster, x2 size, x3 attr) / 1 not found / 2 error
fat_find:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x1
    mov     x1, x0
    add     x0, sp, #32             // state
    bl      fat_dir_open
1:  add     x0, sp, #32
    add     x1, sp, #64             // out
    bl      fat_dir_next
    cbnz    w0, 90f                 // 1 not found / 2 error pass through
    add     x2, sp, #64
    mov     x3, #0
2:  ldrb    w4, [x2, x3]
    ldrb    w5, [x19, x3]
    cmp     w4, w5
    b.ne    1b
    add     x3, x3, #1
    cmp     x3, #11
    b.lo    2b
    ldr     w1, [sp, #76]
    ldr     w2, [sp, #80]
    ldrb    w3, [sp, #75]
    mov     w0, #0
90: ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
// fat_read(x0 first, x1 size, x2 dest, x3 progress) -> w0 rc
// x19 dest, x20 remaining, x21 run start, x22 progress, x23 size, x24 clusters left, x25 Brent saved,
// x26 Brent power, x27 Brent steps, x28 run length (clusters).
// Stack: [sp+96] start of the next run, [sp+104] run LBA, [sp+112] run blocks, [sp+120] run bytes.
fat_read:
    stp     x29, x30, [sp, #-144]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x2
    mov     x20, x1
    mov     x21, x0
    mov     x22, x3
    mov     x23, x1
    mov     w0, #0
    cbz     x1, 99f                 // empty file: nothing to read, first cluster may be 0
    ldr     x9, =fat_vol
    ldr     w10, [x9, #V_CLUS]
    add     x11, x10, #2
    cmp     x21, #2
    b.lo    81f
    cmp     x21, x11
    b.hs    81f
    ldr     w11, [x9, #V_CBYTES]
    add     x12, x1, x11
    sub     x12, x12, #1
    udiv    x24, x12, x11           // clusters needed
    cmp     x24, x10
    b.hi    85f
    mov     x25, x21
    mov     x26, #1
    mov     x27, #0
1:  mov     x28, #1
2:  cmp     x28, x24
    b.hs    5f                      // the run covers every cluster still needed
    add     x9, x21, x28
    sub     x9, x9, #1              // last cluster of the run
#ifdef FAT_MUTATE
    add     x1, x9, #1              // test build: pretend the file is contiguous
    b       4f
#endif
    mov     x0, x9
    bl      fat_next
    cbz     w0, 3f
    cmp     w0, #1
    b.eq    84f
    cmp     w0, #2
    b.eq    81f
    mov     w0, #1
    b       99f
3:  mov     w1, w1
    cmp     x1, x25                 // Brent: back at the saved cluster
    b.eq    83f
    add     x27, x27, #1
    cmp     x27, x26
    b.ne    4f
    mov     x25, x1
    lsl     x26, x26, #1
    mov     x27, #0
4:  str     x1, [sp, #96]
    add     x9, x21, x28            // last + 1
    cmp     x1, x9
    b.ne    5f                      // not contiguous: the run ends
    ldr     x9, =fat_vol
    ldr     w10, [x9, #V_SPC]
    add     x11, x28, #1
    mul     x11, x11, x10
    cmp     x11, #FAT_MAXRUN
    b.hi    5f                      // call limit: the next run starts at the next cluster
    add     x28, x28, #1
    b       2b
5:  ldr     x9, =fat_vol            // read the run
    ldr     w10, [x9, #V_CBYTES]
    mul     x11, x28, x10
    cmp     x11, x20
    csel    x11, x11, x20, ls       // bytes in this run
    str     x11, [sp, #120]
    lsr     x12, x11, #9            // whole blocks
    str     x12, [sp, #112]
    mov     x0, x21
    bl      fat_cluster_lba
    str     x0, [sp, #104]
    ldr     x1, [sp, #112]
    cbz     x1, 6f
    mov     x2, x19
    bl      fat_rd
    cbnz    w0, 86f
6:  ldr     x15, [sp, #112]
    lsl     x9, x15, #9
    add     x19, x19, x9
    ldr     x11, [sp, #120]
    and     x13, x11, #511          // tail bytes through a bounce sector
    cbz     x13, 7f
    ldr     x14, [sp, #104]
    add     x0, x14, x15
    mov     x1, #1
    ldr     x2, =fat_bounce
    bl      fat_rd
    cbnz    w0, 86f
    ldr     x11, [sp, #120]
    and     x13, x11, #511
    ldr     x9, =fat_bounce
    mov     x10, #0
61: ldrb    w12, [x9, x10]
    strb    w12, [x19, x10]
    add     x10, x10, #1
    cmp     x10, x13
    b.lo    61b
    add     x19, x19, x13
7:  ldr     x11, [sp, #120]
    sub     x20, x20, x11
    sub     x24, x24, x28
    cbz     x22, 8f
    sub     x0, x23, x20
    mov     x1, x23
    blr     x22
8:  mov     w0, #0
    cbz     x20, 99f
    ldr     x21, [sp, #96]
    b       1b
81: adr     x0, m_badclu
    mov     w20, #2
    b       89f
83: adr     x0, m_loop
    mov     w20, #4
    b       89f
84: adr     x0, m_early
    mov     w20, #3
    b       89f
85: adr     x0, m_size
    mov     w20, #5
    b       89f
86: mov     w0, #1
    b       99f
89: bl      uart_puts
    mov     w0, w20
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #144
    ret
.section .rodata
m_rderr:    .asciz "fat: read error\r\n"
m_outside:  .asciz "fat: read outside the partition\r\n"
m_sig:      .asciz "fat: bad signature\r\n"
m_nopart:   .asciz "fat: no FAT32 partition\r\n"
m_badbpb:   .asciz "fat: bad BPB\r\n"
m_notfat32: .asciz "fat: not FAT32\r\n"
m_baddir:   .asciz "fat: bad directory cluster\r\n"
m_dirloop:  .asciz "fat: directory chain loop\r\n"
m_badclu:   .asciz "fat: bad cluster in chain\r\n"
m_loop:     .asciz "fat: chain loop\r\n"
m_early:    .asciz "fat: chain ends early\r\n"
m_size:     .asciz "fat: size exceeds volume\r\n"
.section .bss
.balign 8
fat_vol:    .skip 80
.balign 16
fat_fbuf:   .skip 512
fat_dbuf:   .skip 512
fat_bounce: .skip 512
