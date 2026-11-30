// Test kernel only (-DFAT_TEST, tests/run-sdtests.sh --fat): FAT32 reader against an image made by
// tools/mkfat32.py. Mounts the card, walks the root directory and one level of subdirectories (names
// starting with '.' skipped), reads every file with fat_read into a 80 MiB buffer and prints
//     FAT mount ok part P spc S clusters C root R        (or: FAT mount failed rc N, after the "fat: ..." line)
//     FAT crc32 /DIR/NAME.EXT 0xXXXXXXXXXXXXXXXX size N  (or: FAT read failed /DIR/NAME.EXT rc N,
//                                                          FAT skip /DIR/NAME.EXT size N for files > 80 MiB)
// in directory order. The script compares these lines and the "fat: ..." messages with the expected
// text tools/mkfat32.py writes next to the image. Three PASS lines check fat_find (missing name),
// fat_next (cluster 0, 1 and count + 2 rejected) and fat_read (bad first cluster, nothing written).
// -DFAT_MUTATE (fat32.S) makes fat_read ignore the FAT chain. Returns the failure count in x0.
#ifdef FAT_TEST
#include "platform.inc"
.global fat_test
.equ FT_BUFSZ, (80 << 20)
.section .text
// ft_puts_dec(x0 label, x1 value): label, decimal, CRLF-less (caller adds text). Preserves x19-x28.
ft_str_dec:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// ft_chk(x0 cond, x1 text) -> x0 0 pass / 1 fail
ft_chk:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    cbz     x0, 1f
    adr     x0, f_pass
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    adr     x0, f_crlf
    bl      uart_puts
    mov     x0, #0
    b       2f
1:  adr     x0, f_fail
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    adr     x0, f_crlf
    bl      uart_puts
    mov     x0, #1
2:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// ft_crc32(x0 ptr, x1 len) -> w0 crc32 (IEEE, reflected, bitwise)
ft_crc32:
    mvn     w2, wzr
    ldr     w8, =0xEDB88320
    cbz     x1, 3f
1:  ldrb    w3, [x0], #1
    eor     w2, w2, w3
    mov     w5, #8
2:  lsr     w6, w2, #1
    eor     w7, w6, w8
    tst     w2, #1
    csel    w2, w7, w6, ne
    subs    w5, w5, #1
    b.ne    2b
    subs    x1, x1, #1
    b.ne    1b
3:  mvn     w0, w2
    ret
// ft_walk(x0 dir cluster, x1 path length, x2 depth) -> x0 failures
// frame: x19-x22 at 16.., state at sp+48 (32 B), out at sp+80 (32 B)
ft_walk:
    stp     x29, x30, [sp, #-144]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #112]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x23, #0                 // failures
    mov     x1, x19
    add     x0, sp, #48
    bl      fat_dir_open
1:  add     x0, sp, #48
    add     x1, sp, #80
    bl      fat_dir_next
    cbz     w0, 2f
    cmp     w0, #1
    b.eq    90f
    adr     x0, f_direrr
    bl      uart_puts
    b       90f
2:  ldrb    w0, [sp, #80]
    cmp     w0, #'.'
    b.eq    1b
    // path = prefix + '/' + NAME[.EXT]
    ldr     x9, =ft_path
    add     x9, x9, x20
    mov     w0, #'/'
    strb    w0, [x9], #1
    add     x10, sp, #80
    mov     x11, #8
3:  ldrb    w0, [x10], #1
    subs    x11, x11, #1
    b.lt    4f
    cmp     w0, #' '
    b.eq    3b
    strb    w0, [x9], #1
    b       3b
4:  add     x10, sp, #88
    ldrb    w0, [x10]
    cmp     w0, #' '
    b.eq    6f
    mov     w0, #'.'
    strb    w0, [x9], #1
    mov     x11, #3
5:  ldrb    w0, [x10], #1
    subs    x11, x11, #1
    b.lt    6f
    cmp     w0, #' '
    b.eq    6f
    strb    w0, [x9], #1
    b       5b
6:  strb    wzr, [x9]
    ldr     x22, =ft_path
    sub     x22, x9, x22            // new path length
    ldrb    w0, [sp, #91]           // attr
    tst     w0, #0x10
    b.eq    10f
    cmp     x21, #2
    b.hs    1b
    ldr     w0, [sp, #92]           // directory: recurse
    mov     x1, x22
    add     x2, x21, #1
    bl      ft_walk
    add     x23, x23, x0
    b       1b
10: ldr     w9, [sp, #96]           // size
    mov     x0, #FT_BUFSZ
    cmp     x9, x0
    b.ls    11f
    adr     x0, f_skip
    bl      uart_puts
    b       12f
11: ldr     w0, [sp, #92]
    mov     x1, x9
    ldr     x2, =ft_buf
    ldr     x2, [x2]
    mov     x3, #0
    bl      fat_read
    cbz     w0, 13f
    mov     w19, w0                 // rc (x19 no longer needed: cluster only used at open)
    adr     x0, f_rdfail
    bl      uart_puts
    ldr     x0, =ft_path
    bl      uart_puts
    adr     x0, f_rc
    mov     w1, w19
    bl      ft_str_dec
    adr     x0, f_crlf
    bl      uart_puts
    b       1b
13: ldr     w1, [sp, #96]
    ldr     x0, =ft_buf
    ldr     x0, [x0]
    bl      ft_crc32
    mov     w9, w0
    adr     x0, f_crc
    bl      uart_puts
    ldr     x0, =ft_path
    bl      uart_puts
    adr     x0, f_hex
    bl      uart_puts
    mov     w0, w9
    bl      uart_put_hex64
    b       14f
12: ldr     x0, =ft_path
    bl      uart_puts
14: adr     x0, f_size
    ldr     w1, [sp, #96]
    bl      ft_str_dec
    adr     x0, f_crlf
    bl      uart_puts
    b       1b
90: mov     x0, x23
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldr     x23, [sp, #112]
    ldp     x29, x30, [sp], #144
    ret
fat_test:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, #0
    bl      mem_init
    mov     x0, #FT_BUFSZ
    mov     x1, #1
    bl      mem_alloc
    mov     x21, x0
    cbz     x21, 95f
    mov     x1, #FT_BUFSZ
    add     x1, x0, x1
    bl      mmu_set_rw
    cbnz    w0, 95f
    ldr     x0, =ft_buf
    str     x21, [x0]
    bl      sd_init
    cbz     w0, 1f
    mov     w1, w0
    adr     x0, f_sdrc
    bl      ft_str_dec
    adr     x0, f_crlf
    bl      uart_puts
    mov     x19, #1
    b       99f
1:  bl      fat_mount
    cbz     w0, 2f
    mov     w1, w0
    adr     x0, f_mfail
    bl      ft_str_dec
    adr     x0, f_crlf
    bl      uart_puts
    b       99f
2:  ldr     x9, =fat_vol
    adr     x0, f_mok
    bl      uart_puts
    ldr     x9, =fat_vol
    ldr     x1, [x9]
    mov     w0, w1
    bl      uart_put_dec
    adr     x0, f_spc
    bl      uart_puts
    ldr     x9, =fat_vol
    ldr     w0, [x9, #36]
    bl      uart_put_dec
    adr     x0, f_clus
    bl      uart_puts
    ldr     x9, =fat_vol
    ldr     w0, [x9, #32]
    bl      uart_put_dec
    adr     x0, f_root
    bl      uart_puts
    ldr     x9, =fat_vol
    ldr     w0, [x9, #40]
    bl      uart_put_dec
    adr     x0, f_crlf
    bl      uart_puts
    ldr     x9, =fat_vol
    ldr     w0, [x9, #40]
    mov     x1, #0
    mov     x2, #0
    bl      ft_walk
    add     x19, x19, x0
    // fat_find: a name that does not exist
    ldr     x9, =fat_vol
    ldr     w0, [x9, #40]
    adr     x1, f_nosuch
    bl      fat_find
    cmp     w0, #1
    cset    x0, eq
    adr     x1, f_t1
    bl      ft_chk
    add     x19, x19, x0
    // fat_next rejects cluster 0, 1 and count + 2
    mov     w20, #0
    mov     x0, #0
    bl      fat_next
    cmp     w0, #2
    cinc    w20, w20, eq
    mov     x0, #1
    bl      fat_next
    cmp     w0, #2
    cinc    w20, w20, eq
    ldr     x9, =fat_vol
    ldr     w0, [x9, #32]
    add     w0, w0, #2
    bl      fat_next
    cmp     w0, #2
    cinc    w20, w20, eq
    cmp     w20, #3
    cset    x0, eq
    adr     x1, f_t2
    bl      ft_chk
    add     x19, x19, x0
    // fat_read: bad first cluster fails with 2 and writes nothing
    ldr     w0, =0x600DF00D
    str     w0, [x21]
    mov     x0, #1
    mov     x1, #1000
    mov     x2, x21
    mov     x3, #0
    bl      fat_read
    cmp     w0, #2
    cset    x20, eq
    ldr     w1, [x21]
    ldr     w2, =0x600DF00D
    cmp     w1, w2
    cset    x1, eq
    and     x0, x20, x1
    adr     x1, f_t3
    bl      ft_chk
    add     x19, x19, x0
    b       99f
95: adr     x0, f_fail
    bl      uart_puts
    adr     x0, f_nobuf
    bl      uart_puts
    mov     x19, #1
99: mov     x0, x19
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #64
    ret
.section .rodata
f_crlf:   .asciz "\r\n"
f_pass:   .asciz "PASS fat "
f_fail:   .asciz "FAIL fat "
f_nobuf:  .asciz "test buffer\r\n"
f_sdrc:   .asciz "FATTEST sd_init rc "
f_mfail:  .asciz "FAT mount failed rc "
f_mok:    .asciz "FAT mount ok part "
f_spc:    .asciz " spc "
f_clus:   .asciz " clusters "
f_root:   .asciz " root "
f_crc:    .asciz "FAT crc32 "
f_hex:    .asciz " 0x"
f_size:   .asciz " size "
f_skip:   .asciz "FAT skip "
f_rdfail: .asciz "FAT read failed "
f_rc:     .asciz " rc "
f_direrr: .asciz "FATTEST directory error\r\n"
f_nosuch: .ascii "NOSUCH  BIN"
.byte 0
f_t1:     .asciz "fat_find reports a missing name as not found"
f_t2:     .asciz "fat_next rejects cluster 0, 1 and count + 2"
f_t3:     .asciz "fat_read rejects a bad first cluster and writes nothing"
.section .bss
.balign 8
ft_buf:   .skip 8
ft_path:  .skip 128
#endif
