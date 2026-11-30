// Test kernel only (-DSD_TEST, tests/run-sdtests.sh --sd): SD driver self-test against the image made by
// tools/mkfat32.py --raw-pattern. Word j of block i is
//     (i * 0x9E3779B1 + j * 0x85EBCA6B + 0xA5A5A5A5) mod 2^32
// (block 0, word 127: low half kept, high half 0xAA55, so bytes 510/511 are 0x55 0xAA). The image holds
// the pattern in blocks 0..16383 and the last 64 blocks; the tests stay inside those ranges.
// With no card (rc 2) or no controller (rc 1) it only reports the code and the elapsed time.
// Prints "SDTEST ..." information lines (read by the script) and PASS / FAIL lines. Returns the
// failure count in x0 (main.S then prints the verdict).
#ifdef SD_TEST
#include "platform.inc"
.global sd_test
.equ T_BUFSZ, (4 << 20)
.section .text
// t_puts_dec(x0 label, x1 value): label, decimal, CRLF. Preserves x19-x28.
t_dec:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    adr     x0, t_crlf
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
t_hex:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    bl      uart_puts
    mov     x0, x19
    bl      uart_put_hex64
    adr     x0, t_crlf
    bl      uart_puts
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// t_chk(x0 cond (nonzero = pass), x1 text) -> x0 0 pass / 1 fail
t_chk:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     x19, x1
    cbz     x0, 1f
    adr     x0, t_pass
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    adr     x0, t_crlf
    bl      uart_puts
    mov     x0, #0
    b       2f
1:  adr     x0, t_fail
    bl      uart_puts
    mov     x0, x19
    bl      uart_puts
    adr     x0, t_crlf
    bl      uart_puts
    mov     x0, #1
2:  ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// t_rv(x0 lba, x1 count) -> w0 0 ok / 1 sd_read failed / 2 data or canary mismatch, w1 sum32 of the words.
// Reads into t_buf with a canary word after the data and compares with the pattern.
t_rv:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    ldr     x21, =t_buf
    ldr     x21, [x21]
    lsl     x22, x20, #9
    ldr     w0, =0xDEADBEEF
    str     w0, [x21, x22]          // canary
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    bl      sd_read
    ldr     x1, =t_lastrc
    str     w0, [x1]
    cbz     w0, 1f
    mov     w0, #1
    mov     w1, #0
    b       9f
1:  mov     w23, #0                 // sum
    mov     w24, #0                 // mismatches
    ldr     w5, =0x9E3779B1
    ldr     w6, =0x85EBCA6B
    ldr     w7, =0xA5A5A5A5
    mov     x8, x19                 // block number
    mov     x9, x20
    mov     x10, x21
2:  mul     w11, w8, w5
    add     w11, w11, w7            // pattern word 0 of this block
    mov     w12, #128
    mov     w13, #0                 // j
3:  ldr     w14, [x10], #4
    mul     w15, w13, w6
    add     w15, w15, w11
    cbnz    x8, 4f
    cmp     w13, #127
    b.ne    4f
    and     w15, w15, #0xFFFF
    mov     w16, #0xAA55            // block 0: signature 0x55 0xAA at bytes 510/511
    orr     w15, w15, w16, lsl #16
4:  cmp     w14, w15
    cinc    w24, w24, ne
    add     w23, w23, w14
    add     w13, w13, #1
    subs    w12, w12, #1
    b.ne    3b
    add     x8, x8, #1
    subs    x9, x9, #1
    b.ne    2b
    ldr     w0, [x21, x22]
    ldr     w1, =0xDEADBEEF
    cmp     w0, w1
    cinc    w24, w24, ne
    mov     w0, #0
    cbz     w24, 5f
    mov     w0, #2
5:  mov     w1, w23
9:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #80
    ret
// t_rd(x0 lba, x1 count, x2 label) -> x0 1 fail: read, compare, print PASS / FAIL "sd read <label>"
t_rd:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x21, x2
    bl      t_rv
    cmp     w0, #0
    cset    x20, eq                 // 1 = ok
    cbnz    x20, 1f
    ldr     x1, =t_lastrc           // failure: sd_read code and last error status first
    ldr     w1, [x1]
    adr     x0, t_rcmsg
    bl      t_dec
    ldr     x1, =sd_info
    ldr     w1, [x1, #32]
    adr     x0, t_stmsg
    bl      t_hex
1:  mov     x0, x20
    mov     x1, x21
    bl      t_chk
    ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// t_ms() -> x0 ms since boot of the counter (cntvct * 1000 / cntfrq)
t_ms:
    mrs     x0, cntvct_el0
    mov     x1, #1000
    mul     x0, x0, x1
    mrs     x1, cntfrq_el0
    udiv    x0, x0, x1
    ret
sd_test:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, #0                 // failures
    bl      mem_init
    mov     x0, #T_BUFSZ
    mov     x1, #1
    bl      mem_alloc
    mov     x21, x0
    cbz     x21, 90f
    mov     x1, #T_BUFSZ
    add     x1, x0, x1
    bl      mmu_set_rw
    cbnz    w0, 90f
    ldr     x0, =t_buf
    str     x21, [x0]
    bl      t_ms
    mov     x22, x0
    bl      sd_init
    mov     w23, w0
    bl      t_ms
    sub     x24, x0, x22            // init time in ms
    adr     x0, t_irc
    mov     x1, x23
    bl      t_dec
    adr     x0, t_ims
    mov     x1, x24
    bl      t_dec
    cbz     w23, 10f
    // no card (2) or no controller (1): bounded and reported, nothing else to test
    cmp     x24, #1000
    cset    x0, lo
    adr     x1, t_nobound
    bl      t_chk
    add     x19, x19, x0
    b       80f
10: ldr     x1, =sd_info
    ldr     w2, [x1, #24]
    adr     x0, t_padopt
    cbnz    w2, 12f
    adr     x0, t_pfull
12: bl      uart_puts
    ldr     x1, =sd_info
    ldr     x1, [x1, #8]
    adr     x0, t_cap
    bl      t_hex
    ldr     x1, =sd_info
    ldr     w1, [x1, #16]
    adr     x0, t_ccs
    bl      t_dec
    mov     x0, #0
    mov     x1, #1
    adr     x2, t_s0
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #1000
    mov     x1, #1
    adr     x2, t_s1
    bl      t_rd
    add     x19, x19, x0
    // multi-block reads
    mov     x0, #3
    mov     x1, #1
    adr     x2, t_m1
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #10
    mov     x1, #2
    adr     x2, t_m2
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #100
    mov     x1, #255
    adr     x2, t_m255
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #2000
    mov     x1, #2048
    adr     x2, t_m2048
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #8000
    mov     x1, #2049
    adr     x2, t_m2049
    bl      t_rd
    add     x19, x19, x0
    mov     x0, #7
    mov     x1, #4097
    bl      t_rv
    mov     w25, w1
    cmp     w0, #0
    cset    x0, eq
    adr     x1, t_m4097
    bl      t_chk
    add     x19, x19, x0
    mov     x1, x25
    adr     x0, t_sum
    bl      t_hex
    // last blocks
    ldr     x1, =sd_info
    ldr     x20, [x1, #8]
    sub     x0, x20, #1
    mov     x1, #1
    adr     x2, t_last1
    bl      t_rd
    add     x19, x19, x0
    sub     x0, x20, #3
    mov     x1, #3
    adr     x2, t_last3
    bl      t_rd
    add     x19, x19, x0
    // out of range: fails at once with code 10 and writes nothing
    ldr     w0, =0x12345678
    str     w0, [x21]
    bl      t_ms
    mov     x22, x0
    mov     w24, #0                 // number of requests that returned 10
    sub     x0, x20, #1             // lba = cap - 1, count 2
    mov     x1, #2
    mov     x2, x21
    bl      sd_read
    cmp     w0, #10
    cinc    w24, w24, eq
    mov     x0, x20                 // lba = cap
    mov     x1, #1
    mov     x2, x21
    bl      sd_read
    cmp     w0, #10
    cinc    w24, w24, eq
    mvn     x0, xzr                 // lba = 2^64 - 1
    mov     x1, #1
    mov     x2, x21
    bl      sd_read
    cmp     w0, #10
    cinc    w24, w24, eq
    mov     x0, #0                  // count = cap + 1
    add     x1, x20, #1
    mov     x2, x21
    bl      sd_read
    cmp     w0, #10
    cinc    w24, w24, eq
    mov     x0, #5                  // count so large that lba + count wraps
    mvn     x1, xzr
    mov     x2, x21
    bl      sd_read
    cmp     w0, #10
    cinc    w24, w24, eq
    bl      t_ms
    sub     x25, x0, x22
    ldr     w1, [x21]
    ldr     w2, =0x12345678
    cmp     w1, w2
    cset    x1, eq
    cmp     w24, #5
    cset    x0, eq
    and     x0, x0, x1
    cmp     x25, #50
    cset    x2, lo
    and     x0, x0, x2
    adr     x1, t_oor
    bl      t_chk
    add     x19, x19, x0
    mov     x0, #0                  // count 0 is a successful no-op
    mov     x1, #0
    mov     x2, x21
    bl      sd_read
    cmp     w0, #0
    cset    x0, eq
    adr     x1, t_zero
    bl      t_chk
    add     x19, x19, x0
    // adopt: the controller keeps its state, a second sd_init takes the adopt path
    bl      sd_init
    mov     w23, w0
    ldr     x1, =sd_info
    ldr     w2, [x1, #24]
    cmp     w23, #0
    cset    x0, eq
    cmp     w2, #1
    cset    x1, eq
    and     x0, x0, x1
    adr     x1, t_adopt
    bl      t_chk
    add     x19, x19, x0
    adr     x0, t_padopt
    ldr     x1, =sd_info
    ldr     w2, [x1, #24]
    cbnz    w2, 20f
    adr     x0, t_pfull
20: bl      uart_puts
    mov     x0, #5000
    mov     x1, #4
    adr     x2, t_ad4
    bl      t_rd
    add     x19, x19, x0
    ldr     x1, =sd_info
    ldr     x1, [x1, #8]
    cmp     x1, x20
    cset    x0, eq
    adr     x1, t_capsame
    bl      t_chk
    add     x19, x19, x0
    bl      sd_diag
    b       80f
90: adr     x0, t_fail
    bl      uart_puts
    adr     x0, t_nobuf
    bl      uart_puts
    mov     x19, #1
80: mov     x0, x19
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #112
    ret
.section .rodata
t_rcmsg:  .asciz "SDTEST read rc "
t_stmsg:  .asciz "SDTEST last status 0x"
t_crlf:   .asciz "\r\n"
t_pass:   .asciz "PASS sd "
t_fail:   .asciz "FAIL sd "
t_irc:    .asciz "SDTEST init rc "
t_ims:    .asciz "SDTEST init ms "
t_pfull:  .asciz "SDTEST path full\r\n"
t_padopt: .asciz "SDTEST path adopt\r\n"
t_cap:    .asciz "SDTEST capacity 0x"
t_ccs:    .asciz "SDTEST ccs "
t_sum:    .asciz "SDTEST sum lba 7 count 4097 0x"
t_nobound: .asciz "init without card or controller returns in under 1 s"
t_nobuf:  .asciz "test buffer\r\n"
t_s0:     .asciz "read LBA 0 equals the pattern (0x55AA at byte 510)"
t_s1:     .asciz "read block 1000 equals the pattern"
t_m1:     .asciz "read 1 block at LBA 3"
t_m2:     .asciz "read 2 blocks at LBA 10"
t_m255:   .asciz "read 255 blocks at LBA 100"
t_m2048:  .asciz "read 2048 blocks at LBA 2000 (one full command)"
t_m2049:  .asciz "read 2049 blocks at LBA 8000 (two commands)"
t_m4097:  .asciz "read 4097 blocks at LBA 7 (three commands) equals the pattern"
t_last1:  .asciz "read the last block"
t_last3:  .asciz "read the last 3 blocks"
t_oor:    .asciz "five out-of-range requests fail with code 10 in under 50 ms and write nothing"
t_zero:   .asciz "count 0 succeeds"
t_adopt:  .asciz "second sd_init adopts the running controller"
t_ad4:    .asciz "read 4 blocks at LBA 5000 after the adopt path"
t_capsame: .asciz "capacity after adopt equals the capacity after the full init"
.section .bss
.balign 8
t_buf:    .skip 8
t_lastrc: .skip 8
#endif
