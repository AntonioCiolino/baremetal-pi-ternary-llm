// Kernel entry called from _start after boot setup (EL1, NEON enabled).
// Runs the ternary dot-product self-test and prints results over the PL011 UART.
//
// Each case fills activations and weights, computes a scalar reference with a plain
// sign-testing loop, and compares both NEON kernels against it. Buffers are zeroed and
// padded to a whole number of 64-element groups so the packed kernel sees zero tails.

.equ MAXBLOCKS, 1024
.equ ACT_SZ,    (MAXBLOCKS * 16 + 64)
.equ PACK_SZ,   (MAXBLOCKS * 4 + 16)

.global main
.section .text

main:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    adr     x0, banner
    bl      uart_puts
    movi    v0.16b, #0              // would trap if NEON were disabled
    adr     x0, neon_ok
    bl      uart_puts

    adr     x19, cases
    adr     x20, cases_end
    mov     x21, #0                 // failure count
    ldr     x22, =0x9E3779B97F4A7C15 // xorshift64 state
1:  cmp     x19, x20
    b.hs    9f
    ldp     x23, x24, [x19], #16    // name, nblocks
    ldp     x25, x26, [x19], #16    // act kind (0 const, 1 random), const value
    ldr     x27, [x19], #8          // weight kind (0 zero, 1 +1, 2 -1, 3 random)

    // Clear buffers.
    ldr     x0, =act_buf
    mov     x1, #ACT_SZ
    bl      zero_buf
    ldr     x0, =w_buf
    mov     x1, #ACT_SZ
    bl      zero_buf
    ldr     x0, =pack_buf
    mov     x1, #PACK_SZ
    bl      zero_buf

    // Fill activations (nblocks * 16 bytes).
    ldr     x11, =act_buf
    lsl     x12, x24, #4
    cbz     x12, 5f
2:  cbnz    x25, 3f
    strb    w26, [x11], #1
    b       4f
3:  bl      next_rand
    lsr     x13, x22, #24
    strb    w13, [x11], #1
4:  subs    x12, x12, #1
    b.ne    2b

    // Fill weights.
5:  ldr     x11, =w_buf
    lsl     x12, x24, #4
    cbz     x12, 8f
6:  cmp     x27, #3
    b.eq    7f
    mov     w13, #0
    cmp     x27, #1
    b.ne    60f
    mov     w13, #1
60: cmp     x27, #2
    b.ne    61f
    mov     w13, #0xFF
61: strb    w13, [x11], #1
    b       62f
7:  bl      next_rand
    lsr     x14, x22, #16
    and     x14, x14, #0xFFFFFF
    mov     x15, #3
    udiv    x16, x14, x15
    msub    x14, x16, x15, x14      // 0, 1, 2
    mov     w13, w14
    cmp     w14, #2
    b.ne    71f
    mov     w13, #0xFF              // 2 -> -1
71: strb    w13, [x11], #1
62: subs    x12, x12, #1
    b.ne    6b

    // Scalar reference.
8:  ldr     x0, =act_buf
    ldr     x1, =w_buf
    lsl     x2, x24, #4
    bl      ref_dot
    mov     w28, w0

    // Pack weights for the packed kernel.
    ldr     x0, =w_buf
    ldr     x1, =pack_buf
    add     x2, x24, #3
    lsr     x2, x2, #2              // groups
    bl      pack_w

    // Kernel 1: int8 weights.
    ldr     x0, =act_buf
    ldr     x1, =w_buf
    mov     x2, x24
    bl      ternary_dot_i8
    mov     w1, w28
    mov     x2, x23
    adr     x3, kind_i8
    bl      check
    add     x21, x21, x0

    // Kernel 2: packed 2-bit weights.
    ldr     x0, =act_buf
    ldr     x1, =pack_buf
    add     x2, x24, #3
    lsr     x2, x2, #2
    bl      ternary_dot_packed2
    mov     w1, w28
    mov     x2, x23
    adr     x3, kind_packed
    bl      check
    add     x21, x21, x0
    b       1b

9:  cbnz    x21, 10f
    adr     x0, selftest_pass
    bl      uart_puts
    b       11f
10: adr     x0, selftest_fail
    bl      uart_puts
11: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret

// next_rand: advance xorshift64 state in x22. Clobbers x9.
next_rand:
    lsl     x9, x22, #13
    eor     x22, x22, x9
    lsr     x9, x22, #7
    eor     x22, x22, x9
    lsl     x9, x22, #17
    eor     x22, x22, x9
    ret

// zero_buf(x0 = ptr, x1 = bytes, multiple of 16)
zero_buf:
1:  stp     xzr, xzr, [x0], #16
    subs    x1, x1, #16
    b.hi    1b
    ret

// ref_dot(x0 = act, x1 = w, x2 = bytes) -> w0 = sum act[i] * sign(w[i]). Clobbers x3-x5.
ref_dot:
    mov     w3, #0
    cbz     x2, 3f
1:  ldrsb   w4, [x0], #1
    ldrsb   w5, [x1], #1
    cmp     w5, #0
    b.eq    2f
    b.gt    4f
    sub     w3, w3, w4
    b       2f
4:  add     w3, w3, w4
2:  subs    x2, x2, #1
    b.ne    1b
3:  mov     w0, w3
    ret

// pack_w(x0 = w int8, x1 = packed (zeroed), x2 = groups). Code: 0->00, +1->01, -1->11.
// Element j of group g lands in byte g*16 + (j & 15), bit position 2 * ((j >> 4) & 3).
pack_w:
    lsl     x2, x2, #6              // total elements
    mov     x3, #0
    cbz     x2, 3f
1:  ldrsb   w4, [x0, x3]
    cmp     w4, #0
    b.eq    2f
    mov     w5, #1
    b.gt    4f
    mov     w5, #3
4:  lsr     x6, x3, #6
    lsl     x6, x6, #4
    and     x7, x3, #15
    add     x6, x6, x7              // byte index
    lsr     x7, x3, #4
    and     x7, x7, #3
    lsl     x7, x7, #1              // shift
    lsl     w5, w5, w7
    ldrb    w8, [x1, x6]
    orr     w8, w8, w5
    strb    w8, [x1, x6]
2:  add     x3, x3, #1
    cmp     x3, x2
    b.lo    1b
3:  ret

// check(w0 = got, w1 = want, x2 = name, x3 = kind string) -> x0 = 1 on failure else 0
check:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     w19, w0
    mov     w20, w1
    mov     x21, x2
    mov     x22, x3
    cmp     w19, w20
    b.ne    1f
    adr     x0, pass_s
    bl      uart_puts
    mov     x0, x21
    bl      uart_puts
    mov     x0, x22
    bl      uart_puts
    adr     x0, nl
    bl      uart_puts
    mov     x0, #0
    b       2f
1:  adr     x0, fail_s
    bl      uart_puts
    mov     x0, x21
    bl      uart_puts
    mov     x0, x22
    bl      uart_puts
    adr     x0, got_s
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
    adr     x0, want_s
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_dec
    adr     x0, nl
    bl      uart_puts
    mov     x0, #1
2:  ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret

.section .rodata
.balign 8
banner:  .asciz "Hello from bare-metal Pi Zero 2 W\r\n"
neon_ok: .asciz "NEON OK\r\n"
pass_s:  .asciz "PASS "
fail_s:  .asciz "FAIL "
got_s:   .asciz " got="
want_s:  .asciz " want="
nl:      .asciz "\r\n"
kind_i8:     .asciz " i8"
kind_packed: .asciz " packed"
selftest_pass: .asciz "SELFTEST PASS\r\n"
selftest_fail: .asciz "SELFTEST FAIL\r\n"

n_zero_w:   .asciz "zero_weights"
n_all_pos:  .asciz "all_plus1"
n_all_neg:  .asciz "all_minus1"
n_min_neg:  .asciz "act_-128_w_-1"
n_min_pos:  .asciz "act_-128_w_+1"
n_max_pos:  .asciz "act_127_w_+1_1024blk"
n_min_big:  .asciz "act_-128_w_-1_1024blk"
n_max_neg:  .asciz "act_127_w_-1_1024blk"
n_rand_big: .asciz "random_1024blk"
n_rand_64:  .asciz "random_64blk"
n_n0:       .asciz "nblocks_0"
n_n1:       .asciz "nblocks_1"
n_n1m:      .asciz "nblocks_1_act_-128_w_-1"
n_n2:       .asciz "nblocks_2"
n_n17:      .asciz "nblocks_17"

// name, nblocks, act kind (0 const, 1 random), const act value, weight kind
.balign 8
cases:
    .quad n_zero_w,   4,    1, 0,    0
    .quad n_all_pos,  4,    1, 0,    1
    .quad n_all_neg,  4,    1, 0,    2
    .quad n_min_neg,  4,    0, 0x80, 2
    .quad n_min_pos,  4,    0, 0x80, 1
    .quad n_max_pos,  1024, 0, 0x7F, 1
    .quad n_min_big,  1024, 0, 0x80, 2
    .quad n_max_neg,  1024, 0, 0x7F, 2
    .quad n_rand_big, 1024, 1, 0,    3
    .quad n_rand_64,  64,   1, 0,    3
    .quad n_n0,       0,    1, 0,    3
    .quad n_n1,       1,    1, 0,    3
    .quad n_n1m,      1,    0, 0x80, 2
    .quad n_n2,       2,    1, 0,    3
    .quad n_n17,      17,   1, 0,    3
cases_end:

.section .bss
.balign 16
act_buf:  .skip ACT_SZ
w_buf:    .skip ACT_SZ
pack_buf: .skip PACK_SZ
