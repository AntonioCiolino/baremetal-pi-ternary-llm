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
    bl      st_mode                 // quiet self-test unless the cmdline says debug
    adr     x0, banner
    bl      uart_puts
    adr     x0, m_ver               // "version: zero2w X.Y.Z git HASH built DATE"
    bl      uart_puts
    ldr     x0, =kernel_version
    bl      uart_puts
    adr     x0, nl
    bl      uart_puts
    movi    v0.16b, #0              // would trap if NEON were disabled
    adr     x0, neon_ok
    bl      uart_puts
    // Reset reason: raw BCM2835 PM_RSTS (power manager reset status). Read before anything can
    // reset the board; compare the value after a cold power-on with the one after /reboot
    // (watchdog) to tell a brownout from a watchdog reset (docs/hardware-bringup.md).
    adr     x0, rsts_s
    bl      uart_puts
    ldr     x0, =0x3F100020         // PM_BASE + PM_RSTS
    ldr     w0, [x0]
    bl      uart_put_hex32
    adr     x0, nl
    bl      uart_puts
#ifdef KERNEL_TAG_B
    adr     x0, m_tag_b             // tests/run-sboottests.sh: marks the kernel sent over serial
    bl      uart_puts
#endif
    bl      smp_settle              // SMP cores=N (falls back to core 0 alone)
    bl      model_report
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
    // Kernel 3: four tokens at once (engine_prefill4), all reading the same activations
    // (stride 0): every lane must equal the dot; lanes that disagree make the value wrong.
    ldr     x0, =act_buf
    ldr     x1, =pack_buf
    mov     x2, x24
    mov     x3, #0
    bl      ternary_dot_packed2_x4
    mov     w0, v0.s[0]
    mov     w4, v0.s[1]
    mov     w5, v0.s[2]
    mov     w6, v0.s[3]
    eor     w4, w4, w0
    eor     w5, w5, w0
    eor     w6, w6, w0
    orr     w4, w4, w5
    orr     w4, w4, w6
    cbz     w4, 2f
    mvn     w0, w0
2:  mov     w1, w28
    mov     x2, x23
    adr     x3, kind_x4
    bl      check
    add     x21, x21, x0
    b       1b

9:  bl      guard_tests
    add     x21, x21, x0
    bl      guard_zero_tests
    add     x21, x21, x0
    bl      llm_tests               // matvec and float library (llmtests.S)
    add     x21, x21, x0
    // uart_init must unmask RXIM and RTIM: on the real PL011, RXIM alone fires only at the FIFO
    // trigger level, so keystrokes lagged tens of seconds. QEMU fires RXIM per byte, so this
    // register check is the only QEMU-side guard (hardware: tools/hw_echo_test.py).
    ldr     x0, =0x3F201038         // UART0_IMSC
    ldr     w0, [x0]
    mov     w1, #0x50               // RXIM (bit 4) | RTIM (bit 6)
    and     w0, w0, w1
    adr     x2, imsc_name
    adr     x3, empty_s
    bl      check
    add     x21, x21, x0
    bl      usb_tests               // USB descriptors, requests, rings (usbtests.S)
    add     x21, x21, x0
verdict:
    cbnz    x21, 10f
    ldr     x0, =st_quiet
    ldr     w0, [x0]
    cbz     w0, 12f
    adr     x0, st_sum1             // quiet: one line instead of the PASS lines
    bl      uart_puts
    ldr     x0, =st_npass
    ldr     w0, [x0]
    bl      uart_put_dec
    adr     x0, st_sum2
    bl      uart_puts
12: adr     x0, selftest_pass
    bl      uart_puts
#ifndef LLM_JOB
    bl      usb_connect             // let the USB host see the console now (no-op without USB)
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
.global check
// st_mode: st_quiet = 1 on card kernels (quiet by default) unless the firmware command line (cmdline.txt,
// mailbox tag 0x50001) contains "debug" (e.g. "debug=on"); test kernels keep every PASS line.
st_mode:
#if (defined(SERIAL_BOOT) || defined(QUIET_SELFTEST)) && !defined(VERBOSE_SELFTEST)
    stp     x29, x30, [sp, #-16]!
    ldr     x7, =st_mbox
    mov     w0, #256
    str     w0, [x7]
    str     wzr, [x7, #4]
    ldr     w0, =0x00050001
    str     w0, [x7, #8]
    mov     w0, #232
    stp     w0, wzr, [x7, #12]      // value buffer size, request
    strb    wzr, [x7, #20]          // empty string until answered
    str     wzr, [x7, #252]         // end tag (after the value buffer)
    mov     x0, x7
    add     x1, x7, #256
1:  dc      civac, x0
    add     x0, x0, #64
    cmp     x0, x1
    b.lo    1b
    dsb     sy
    ldr     x8, =0x3F00B880
    ldr     x5, =10000000
2:  ldr     w3, [x8, #0x38]         // write mailbox status: bit 31 full
    tbz     w3, #31, 3f
    subs    x5, x5, #1
    b.ne    2b
    b       8f
3:  orr     w6, w7, #8
    str     w6, [x8, #0x20]
    ldr     x5, =10000000
4:  ldr     w3, [x8, #0x18]         // read mailbox status: bit 30 empty
    tbz     w3, #30, 5f
    subs    x5, x5, #1
    b.ne    4b
    b       8f
5:  ldr     w3, [x8]
    cmp     w3, w6
    b.ne    4b
    dsb     sy
    mov     x0, x7
1:  dc      civac, x0
    add     x0, x0, #64
    cmp     x0, x1
    b.lo    1b
    dsb     sy
    ldr     w3, [x7, #4]
    ldr     w2, =0x80000000
    cmp     w3, w2
    b.ne    8f
    add     x0, x7, #20             // search "debug" in the answer (at most 230 bytes)
    add     x1, x7, #250
    ldr     x2, =0x6775626564       // "debug" little endian (5 bytes)
6:  cmp     x0, x1
    b.hs    8f
    ldrb    w3, [x0]
    cbz     w3, 8f
    ldr     x3, [x0]
    and     x3, x3, #0xFFFFFFFFFF
    cmp     x3, x2
    b.eq    7f
    add     x0, x0, #1
    b       6b
7:  ldr     x0, =st_quiet           // debug: verbose
    str     wzr, [x0]
    b       9f
8:  ldr     x0, =st_quiet
    mov     w1, #1
    str     w1, [x0]
9:  ldp     x29, x30, [sp], #16
#endif
    ret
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
    ldr     x0, =st_npass           // count every pass; print it unless the self-test is quiet
    ldr     w1, [x0]
    add     w1, w1, #1
    str     w1, [x0]
    ldr     x0, =st_quiet
    ldr     w0, [x0]
    cbnz    w0, 3f
    adr     x0, pass_s
    bl      uart_puts
    mov     x0, x21
    bl      uart_puts
    mov     x0, x22
    bl      uart_puts
    adr     x0, nl
    bl      uart_puts
3:  mov     x0, #0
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
guard_prefixes: .quad gp0, gp1, gp2, gp3
gp0: .asciz "guard_act_"
gp1: .asciz "guard_w_"
gp2: .asciz "guard_act_unal_"
gp3: .asciz "guard_w_unal_"
banner:  .asciz "Hello from bare-metal Pi Zero 2 W\r\n"
m_ver:   .asciz "version: "
.global kernel_version
kernel_version:
#include "version.inc"
#ifdef KERNEL_TAG_B
m_tag_b: .asciz "KERNEL B\r\n"
#endif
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
kind_x4:    .asciz " packed x4"
selftest_pass: .asciz "SELFTEST PASS\r\n"
st_sum1: .asciz "self-test: "
st_sum2: .asciz " checks passed (add debug to cmdline.txt for every PASS line)\r\n"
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

.section .bss
.balign 64
st_mbox:  .skip 256                 // mailbox buffer for st_mode
.global st_quiet
.global st_npass
st_quiet: .skip 4
st_npass: .skip 4
