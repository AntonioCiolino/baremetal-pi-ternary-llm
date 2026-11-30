#include "platform.inc"
// Kernel entry called from _start after boot setup (EL1, NEON enabled).
// Runs the ternary dot-product self-test and prints results over the PL011 UART.
//
// Each case fills activations and weights, computes a scalar reference with a plain
// sign-testing loop, and compares both NEON kernels against it. Buffers are zeroed and
// padded to a whole number of 64-element groups so the packed kernel sees zero tails.
// Weight kinds: 0 zero, 1 +1, 2 -1, 3 random ternary, 4 random int8 (full range, sign
// counts), 5 kind 3 packed with random reserved codes (10) in place of some 00 fields.
// guard_tests then places buffers so they end at an unmapped page (see mmu.S).

.equ MAXBLOCKS, 1024
.equ ACT_SZ,    (MAXBLOCKS * 16 + 64)
.equ PACK_SZ,   (MAXBLOCKS * 4 + 64)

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
    bl      smp_settle              // SMP cores=N (falls back to core 0 alone)
#ifdef FDT_TEST
    ldr     x0, =boot_dtb           // test: the DTB was put at FDT_TEST by QEMU's loader
    ldr     x1, =FDT_TEST
    str     x1, [x0]
#endif
    bl      fdt_report              // DTB address and the initramfs range from /chosen (fdt.S)
    bl      fdt_memmap              // /memory, /reserved-memory and memreserve ranges (fdt.S)
    bl      model_report
#ifdef MEM_TEST
    bl      mem_test                // memory map and allocator unit run (memtest.S), no self-test
    mov     x21, x0
    b       verdict
#endif
#ifdef SD_TEST
    bl      sd_test                 // SD driver self-test (sdtest.S), no self-test
    mov     x21, x0
    b       verdict
#endif
#ifdef FAT_TEST
    bl      fat_test                // FAT32 reader test (fattest.S), no self-test
    mov     x21, x0
    b       verdict
#endif
#ifdef LLM_JOB
    bl      llm_job                 // engine test mode (llmjob.S), no self-test
    mov     x21, x0
    b       verdict
#endif
#ifdef NO_SELFTEST
    adr     x0, selftest_skipped    // test kernels only: no self-test, straight to the prompt
    bl      uart_puts
    bl      chat_main
    mov     x21, #0
    b       11f
#endif
#ifdef FAULT_TEST
    bl      fault_test              // never returns: ends in an exception (see faulttest.S)
#endif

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
6:  cmp     x27, #4
    b.ne    63f
    bl      next_rand
    lsr     x13, x22, #24
    strb    w13, [x11], #1          // arbitrary int8 weight
    b       62f
63: cmp     x27, #3
    b.eq    7f
    cmp     x27, #5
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
    cmp     x27, #5
    b.ne    12f
    // Turn random 00 fields into the reserved code 10: per byte b,
    // nz = (b | b >> 1) & 0x55, zf = ~nz & 0x55, b |= (rand & zf) << 1.
    ldr     x11, =pack_buf
    add     x12, x24, #3
    lsl     x12, x12, #2
    and     x12, x12, #-16          // groups * 16 bytes
    cbz     x12, 12f
13: ldrb    w4, [x11]
    lsr     w5, w4, #1
    orr     w5, w5, w4
    mov     w6, #0x55
    and     w5, w5, w6
    bic     w6, w6, w5
    bl      next_rand
    lsr     x7, x22, #24
    and     w7, w7, w6
    orr     w4, w4, w7, lsl #1
    strb    w4, [x11], #1
    subs    x12, x12, #1
    b.ne    13b

12: // Kernel 1: int8 weights.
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
    mov     x2, x24
    bl      ternary_dot_packed2
    mov     w1, w28
    mov     x2, x23
    adr     x3, kind_packed
    bl      check
    add     x21, x21, x0
    b       1b

9:  bl      guard_tests
    add     x21, x21, x0
    bl      guard_zero_tests
    add     x21, x21, x0
    bl      llm_tests               // matvec and float library (llmtests.S)
    add     x21, x21, x0
    bl      hdr_selftests           // header UART divisor and clock decode (hdruart.S)
    add     x21, x21, x0
verdict:
    cbnz    x21, 10f
    adr     x0, selftest_pass
    bl      uart_puts
#if defined(PLAT_PI5) && !defined(LLM_JOB) && !defined(CHAT_TRACE) && !defined(NO_CLOCK_BOOST)
    mov     x0, #0                  // the firmware leaves the ARM at 1500 MHz: ask for its maximum
    bl      clock_set               // (helper.S; -DNO_CLOCK_BOOST keeps the firmware's clock)
#endif
#ifndef LLM_JOB
    bl      chat_main               // returns at once without a valid model (chat.S)
#endif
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

// guard_tests() -> x0 = failure count. For nblocks 1..9 and 67, copies the operands so
// they end exactly at the unmapped last page of the guard arena (variants 0 and 1) or 3
// bytes before it (2 and 3, unaligned). Variants 0/2 put act there, 1/3 put the weights
// there (i8 weights, then packed weights, one kernel at a time). Any read past the end
// of a buffer faults into fault_handler. Uses x22 as the shared random state.
guard_tests:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x23, [sp, #32]
    stp     x24, x25, [sp, #48]
    stp     x26, x27, [sp, #64]
    stp     x28, xzr, [sp, #80]
    mov     x21, #0                 // failures
    mov     x19, #1                 // nblocks
g_n:
    mov     x20, #0                 // variant
g_v:
    // Clear and fill operands in the normal buffers.
    ldr     x0, =act_buf
    mov     x1, #1088
    bl      zero_buf
    ldr     x0, =w_buf
    mov     x1, #1088
    bl      zero_buf
    ldr     x0, =pack_buf
    mov     x1, #1088
    bl      zero_buf
    lsl     x23, x19, #4            // bytes
    ldr     x11, =act_buf
    mov     x12, x23
1:  bl      next_rand
    lsr     x13, x22, #24
    strb    w13, [x11], #1
    subs    x12, x12, #1
    b.ne    1b
    ldr     x11, =w_buf
    mov     x12, x23
2:  bl      next_rand
    lsr     x14, x22, #16
    and     x14, x14, #0xFFFFFF
    mov     x15, #3
    udiv    x16, x14, x15
    msub    x14, x16, x15, x14
    cmp     w14, #2
    csetm   w13, eq                 // 2 -> 0xFF (-1)
    cmp     w14, #1
    csinc   w13, w13, wzr, ne       // 1 -> 1
    strb    w13, [x11], #1
    subs    x12, x12, #1
    b.ne    2b
    ldr     x0, =act_buf
    ldr     x1, =w_buf
    mov     x2, x23
    bl      ref_dot
    mov     w28, w0
    add     x24, x19, #3
    lsr     x24, x24, #2            // groups
    ldr     x0, =w_buf
    ldr     x1, =pack_buf
    mov     x2, x24
    bl      pack_w
    lsl     x24, x24, #4            // packed bytes

    // End address of the guarded buffer: guard page, or 3 bytes below it.
    ldr     x26, =__guard_end
    sub     x26, x26, #4096
    tst     x20, #2
    b.eq    3f
    sub     x26, x26, #3
3:  tbnz    x20, #0, 5f

    // Variants 0/2: act ends at x26.
    sub     x25, x26, x23
    mov     x0, x25
    ldr     x1, =act_buf
    mov     x2, x23
    bl      copy_buf
    mov     x0, x25
    ldr     x1, =w_buf
    mov     x2, x19
    bl      ternary_dot_i8
    mov     w1, w28
    bl      g_check_i8
    mov     x0, x25
    ldr     x1, =pack_buf
    mov     x2, x19
    bl      ternary_dot_packed2
    mov     w1, w28
    bl      g_check_packed
    b       6f

    // Variants 1/3: weights end at x26.
5:  sub     x25, x26, x23
    mov     x0, x25
    ldr     x1, =w_buf
    mov     x2, x23
    bl      copy_buf
    ldr     x0, =act_buf
    mov     x1, x25
    mov     x2, x19
    bl      ternary_dot_i8
    mov     w1, w28
    bl      g_check_i8
    sub     x25, x26, x24
    mov     x0, x25
    ldr     x1, =pack_buf
    mov     x2, x24
    bl      copy_buf
    ldr     x0, =act_buf
    mov     x1, x25
    mov     x2, x19
    bl      ternary_dot_packed2
    mov     w1, w28
    bl      g_check_packed
6:  add     x20, x20, #1
    cmp     x20, #4
    b.lo    g_v
    cmp     x19, #67
    b.eq    7f
    cmp     x19, #9
    b.lo    8f
    mov     x19, #66
8:  add     x19, x19, #1
    b       g_n
7:  mov     x0, x21
    ldp     x19, x20, [sp, #16]
    ldp     x21, x23, [sp, #32]
    ldp     x24, x25, [sp, #48]
    ldp     x26, x27, [sp, #64]
    ldp     x28, xzr, [sp, #80]
    ldp     x29, x30, [sp], #112
    ret

// guard_zero_tests() -> x0 = failure count. With nblocks == 0 both kernels must return 0
// without touching either pointer, so both point at the unmapped last guard page: any load
// faults into fault_handler.
guard_zero_tests:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    ldr     x19, =__guard_end
    sub     x19, x19, #4096
    mov     x20, #0
    mov     x0, x19
    mov     x1, x19
    mov     x2, #0
    bl      ternary_dot_i8
    mov     w1, #0
    adr     x2, zero_name
    adr     x3, kind_i8
    bl      check
    add     x20, x20, x0
    mov     x0, x19
    mov     x1, x19
    mov     x2, #0
    bl      ternary_dot_packed2
    mov     w1, #0
    adr     x2, zero_name
    adr     x3, kind_packed
    bl      check
    add     x0, x20, x0
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
zero_name: .asciz "guard_nblocks_0"
// g_check_i8 / g_check_packed(w0 = got, w1 = want): build the case name from x20
// (variant) and x19 (nblocks), compare, add the failure to x21.
g_check_i8:
    adr     x3, kind_i8
    b       g_check
g_check_packed:
    adr     x3, kind_packed
g_check:
    stp     x29, x30, [sp, #-16]!
    mov     x29, x3
    mov     w27, w0
    adr     x4, guard_prefixes
    ldr     x0, [x4, x20, lsl #3]
    mov     x1, x19
    bl      mkname
    mov     x2, x0
    mov     x3, x29
    mov     w0, w27
    mov     w1, w28                 // want
    bl      check
    add     x21, x21, x0
    ldp     x29, x30, [sp], #16
    ret

// mkname(x0 = prefix, x1 = n < 100) -> x0 = name_buf holding prefix, n, "blk".
mkname:
    ldr     x9, =name_buf
    mov     x10, x9
1:  ldrb    w11, [x0], #1
    cbz     w11, 2f
    strb    w11, [x10], #1
    b       1b
2:  mov     x12, #10
    udiv    x13, x1, x12
    msub    x14, x13, x12, x1       // ones
    cbz     x13, 3f
    add     w13, w13, #'0'
    strb    w13, [x10], #1
3:  add     w14, w14, #'0'
    strb    w14, [x10], #1
    mov     w11, #'b'
    strb    w11, [x10], #1
    mov     w11, #'l'
    strb    w11, [x10], #1
    mov     w11, #'k'
    strb    w11, [x10], #1
    strb    wzr, [x10]
    mov     x0, x9
    ret

// copy_buf(x0 = dst, x1 = src, x2 = bytes), byte copy, any alignment.
copy_buf:
    cbz     x2, 2f
1:  ldrb    w9, [x1], #1
    strb    w9, [x0], #1
    subs    x2, x2, #1
    b.ne    1b
2:  ret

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

// Header UART pure functions (hdruart.S): divisor for 115200 8N1 from the UART clock, and the
// clk_uart register decode. Returns x0 = number of failures.
hdr_selftests:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x21, #0
    adr     x19, hdr_baud_cases
    adr     x20, hdr_baud_cases_end
1:  cmp     x19, x20
    b.hs    2f
    ldp     w0, w1, [x19]           // clock, baud
    bl      hdr_baud_calc
    lsl     w0, w0, #8
    orr     w0, w0, w1              // got = IBRD << 8 | FBRD
    ldp     w2, w3, [x19, #8]
    lsl     w1, w2, #8
    orr     w1, w1, w3              // want
    ldr     x2, [x19, #16]
    adr     x3, empty_s
    bl      check
    add     x21, x21, x0
    add     x19, x19, #24
    b       1b
2:  adr     x19, hdr_clk_cases
    adr     x20, hdr_clk_cases_end
3:  cmp     x19, x20
    b.hs    4f
    ldp     w0, w1, [x19]           // CTRL, DIV_INT
    bl      hdr_clk_decode
    mov     w2, #1000
    udiv    w0, w0, w2
    lsl     w0, w0, #1
    orr     w0, w0, w1              // got = rate / 1000 << 1 | assumed
    ldr     w1, [x19, #8]
    ldr     x2, [x19, #16]
    adr     x3, empty_s
    bl      check
    add     x21, x21, x0
    add     x19, x19, #24
    b       3b
4:  mov     x0, x21
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
    ret
.section .rodata
.balign 8
hdr_baud_cases:
    .word 50000000, 115200, 27, 8
    .quad hn_b50
    .word 48000000, 115200, 26, 3
    .quad hn_b48
    .word 100000000, 115200, 54, 16
    .quad hn_b100
    .word 54000000, 115200, 29, 19
    .quad hn_b54
    .word 50000000, 9600, 325, 33
    .quad hn_b9600
    .word 51596400, 115200, 28, 0
    .quad hn_bcarry
hdr_baud_cases_end:
hdr_clk_cases:                      // ctrl, div_int, want = rate / 1000 << 1 | assumed
    .word 0x800, 2, 100000, 0       // enabled, source 0 (100 MHz) / 2
    .quad hn_c0
    .word 0x840, 1, 100000, 0       // enabled, source 2 (50 MHz) / 1
    .quad hn_c2
    .word 0x820, 1, 100001, 1       // enabled, source 1 (pll_video): assumed 50 MHz
    .quad hn_c1
    .word 0x040, 1, 100001, 1       // clock not enabled: assumed
    .quad hn_cdis
    .word 0x800, 0, 200000, 0       // DIV_INT 0 counts as 1: 100 MHz
    .quad hn_cdiv0
    .word 0x800, 100, 100001, 1     // 1 MHz, below 16 x 115200: assumed
    .quad hn_cslow
hdr_clk_cases_end:
hn_b50:    .asciz "hdr_baud_50MHz_115200"
hn_b48:    .asciz "hdr_baud_48MHz_115200_round_up"
hn_b100:   .asciz "hdr_baud_100MHz_115200"
hn_b54:    .asciz "hdr_baud_54MHz_115200"
hn_b9600:  .asciz "hdr_baud_50MHz_9600"
hn_bcarry: .asciz "hdr_baud_fbrd_64_carries"
hn_c0:     .asciz "hdr_clk_pll_sys_div2"
hn_c2:     .asciz "hdr_clk_xosc"
hn_c1:     .asciz "hdr_clk_other_source_assumed"
hn_cdis:   .asciz "hdr_clk_disabled_assumed"
hn_cdiv0:  .asciz "hdr_clk_div0_is_1"
hn_cslow:  .asciz "hdr_clk_too_slow_assumed"
.section .text
.section .rodata
.balign 8
guard_prefixes: .quad gp0, gp1, gp2, gp3
gp0: .asciz "guard_act_"
gp1: .asciz "guard_w_"
gp2: .asciz "guard_act_unal_"
gp3: .asciz "guard_w_unal_"
banner:  .asciz "Hello from bare-metal Pi 5\r\n"
neon_ok: .asciz "NEON OK\r\n"
rsts_s:  .asciz "RESET rsts=0x"
imsc_name: .asciz "uart_imsc_rxim_rtim"
empty_s: .asciz ""
pass_s:  .asciz "PASS "
fail_s:  .asciz "FAIL "
got_s:   .asciz " got="
want_s:  .asciz " want="
nl:      .asciz "\r\n"
kind_i8:     .asciz " i8"
kind_packed: .asciz " packed"
selftest_pass: .asciz "SELFTEST PASS\r\n"
selftest_skipped: .asciz "SELFTEST SKIPPED\r\n"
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
n_arb64:    .asciz "arbitrary_w_64blk"
n_arb17:    .asciz "arbitrary_w_17blk"
n_res64:    .asciz "reserved_code_64blk"
n_res17:    .asciz "reserved_code_17blk"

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
    .quad n_arb64,    64,   1, 0,    4
    .quad n_arb17,    17,   1, 0,    4
    .quad n_res64,    64,   1, 0,    5
    .quad n_res17,    17,   1, 0,    5
cases_end:

.section .bss
.balign 64
act_buf:  .skip ACT_SZ
w_buf:    .skip ACT_SZ
pack_buf: .skip PACK_SZ
name_buf: .skip 64
