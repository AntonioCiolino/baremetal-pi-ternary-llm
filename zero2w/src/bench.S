// /bench (helper.S): is token generation limited by memory bandwidth or by the ternary kernel?
// Prints MB/s for
//   read  1 core / 4 cores          plain NEON loads over the loaded model file (DRAM bandwidth)
//   ternary L1 1 core / 4 cores     ternary_dot_packed2 on 16 KB of packed weights per core that
//                                   stay in L1 (compute ceiling of the kernel)
//   ternary v1 / v2 / v3 L1         the same with the earlier kernels (ternary_dot_packed2_v1.._v3);
//                                   "ternary L1" and "ternary DRAM" use the default kernel (v4)
//   ternary DRAM 1 core / 4 cores   ternary_dot_packed2 streaming the model file as 2048-weight
//                                   rows (what a matvec over the whole model can reach)
//   DRAM pf256 / pf512 / pf1024     the same on 4 cores with prfm that many bytes ahead
//   dispatch 4 cores                microseconds per smp_run of an empty job (the cost the engine
//                                   pays about 170 times per token)
//   matvec up 4 cores               the engine's real path (bitlin: smp_run, tmv_job, ternary_matvec)
//                                   on layer 0's up projection, MB/s of packed weights and us per call
// MB/s counts packed weight bytes (2 bits per weight) for the ternary lines. A token reads roughly
// the whole model once, so tok/s is at most (ternary DRAM 4 cores MB/s) / (model MB). Timing uses
// cntvct_el0 / cntfrq_el0. Needs a valid model (the prompt loop only runs with one). Results are
// not checked; the numbers are for comparison on the real board (QEMU numbers mean nothing).
// The weights in the L1 buffers are zero; the kernel has no data-dependent branches.
.global bench_run
.equ BW_ROW,   512                  // packed bytes of one 2048-weight row
.equ BW_NB,    128                  // 16-weight blocks per row
.equ L1_ROWS,  32                   // 32 rows = 16 KB per core
.equ L1_REPS,  2048                 // 2048 * 16 KB = 32 MB of packed weights per core
.section .text
bench_run:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    bl      model_locate            // w0 status, x1 base, x2 size
    cbnz    w0, 90f
    mov     x19, x1
    and     x20, x2, #-4096         // whole 2048-weight rows in each quarter
    adr     x0, m_b0
    bl      uart_puts
    mov     w0, w20
    bl      uart_put_dec
    adr     x0, m_b1
    bl      uart_puts
    lsr     x23, x20, #2            // quarter (multiple of 1024)
    // 1. read, 1 core
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    bl      bench_read
    adr     x0, m_r1
    mov     x1, x20
    bl      bench_rate
    // 2. read, 4 cores
    mrs     x21, cntvct_el0
    adr     x0, bench_read
    mov     x1, x19
    mov     x2, x23
    bl      smp_run
    adr     x0, m_r4
    lsl     x1, x23, #2
    bl      bench_rate
    // 3. ternary, L1, 1 core
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, #L1_REPS
    bl      bench_tl1
    adr     x0, m_t1
    ldr     x1, =(L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 4. ternary, L1, 4 cores
    mrs     x21, cntvct_el0
    adr     x0, bench_tl1
    mov     x1, #L1_REPS
    bl      smp_run
    adr     x0, m_t4
    ldr     x1, =(4 * L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 4b. first kernel (v1), L1, 1 and 4 cores
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, #L1_REPS
    bl      bench_tl1_v1
    adr     x0, m_v1
    ldr     x1, =(L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    mrs     x21, cntvct_el0
    adr     x0, bench_tl1_v1
    mov     x1, #L1_REPS
    bl      smp_run
    adr     x0, m_v4
    ldr     x1, =(4 * L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 4c. v2 kernel, L1, 1 and 4 cores
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, #L1_REPS
    bl      bench_tl1_v2
    adr     x0, m_w1
    ldr     x1, =(L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    mrs     x21, cntvct_el0
    adr     x0, bench_tl1_v2
    mov     x1, #L1_REPS
    bl      smp_run
    adr     x0, m_w4
    ldr     x1, =(4 * L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 4d. v3 kernel, L1, 1 and 4 cores
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, #L1_REPS
    bl      bench_tl1_v3
    adr     x0, m_x1
    ldr     x1, =(L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    mrs     x21, cntvct_el0
    adr     x0, bench_tl1_v3
    mov     x1, #L1_REPS
    bl      smp_run
    adr     x0, m_x4
    ldr     x1, =(4 * L1_REPS * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 5. ternary, DRAM, 1 core
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    bl      bench_tdram
    adr     x0, m_d1
    mov     x1, x20
    bl      bench_rate
    // 6. ternary, DRAM, 4 cores
    mrs     x21, cntvct_el0
    adr     x0, bench_tdram
    mov     x1, x19
    mov     x2, x23
    bl      smp_run
    adr     x0, m_d4
    lsl     x1, x23, #2
    bl      bench_rate
    // 6b. the same with software prefetch 256 / 512 / 1024 bytes ahead
    adr     x25, pf_tab
69: ldr     x3, [x25], #16
    cbz     x3, 68f
    mrs     x21, cntvct_el0
    adr     x0, bench_tdram_k
    mov     x1, x19
    mov     x2, x23
    bl      smp_run
    ldur    x0, [x25, #-8]
    lsl     x1, x23, #2
    bl      bench_rate
    b       69b
68:
    // 7. dispatch: 2000 empty jobs
    mov     x20, #2000
    mrs     x21, cntvct_el0
7:  adr     x0, bench_nop
    bl      smp_run
    subs    x20, x20, #1
    b.ne    7b
    mrs     x0, cntvct_el0
    sub     x0, x0, x21
    mov     x1, #2000
    bl      bench_us
    mov     x20, x0                 // tenths of us per call
    adr     x0, m_disp
    bl      uart_puts
    mov     x0, x20
    adr     x1, m_usc
    bl      bench_print_tenths
    // 8. the engine's matvec on layer 0 up, 20 calls
    mov     x0, #20
    bl      engine_bench
    cbz     x0, 8f
    mov     x23, x1                 // bytes per call
    mov     x1, #20
    stp     x0, x23, [sp, #-16]!
    bl      bench_us
    ldp     x9, x23, [sp], #16
    mov     x20, x0                 // tenths of us per call
    mrs     x21, cntvct_el0
    sub     x21, x21, x9            // fake start tick so bench_rate measures the 20 calls
    adr     x0, m_mv
    mov     x2, #20
    mul     x1, x23, x2
    bl      bench_rate_noeol
    adr     x0, m_mv2
    bl      uart_puts
    mov     x0, x20
    adr     x1, m_usc
    bl      bench_print_tenths
8:  adr     x0, m_done
    bl      uart_puts
    b       99f
90: adr     x0, m_nomodel
    bl      uart_puts
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret
// bench_rate(x0 = label, x1 = bytes; x21 = start tick) prints "<label><MB/s> MB/s".
// Uses x22, x24 (saved by bench_run).
bench_rate:
    mrs     x22, cntvct_el0
    sub     x22, x22, x21
    cmp     x22, #1
    csinc   x22, x22, xzr, hs       // at least 1 tick
    mov     x24, x1
    stp     x29, x30, [sp, #-16]!
    bl      uart_puts
    mov     x1, #1000
    udiv    x0, x24, x1             // kB
    mrs     x2, cntfrq_el0
    mul     x0, x0, x2
    udiv    x0, x0, x22             // kB/s
    udiv    x0, x0, x1              // MB/s (10^6 bytes)
    bl      uart_put_dec
    adr     x0, m_mbs
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret
// bench_rate_noeol: bench_rate without the line end (prints "<label><MB/s> MB/s").
bench_rate_noeol:
    mrs     x22, cntvct_el0
    sub     x22, x22, x21
    cmp     x22, #1
    csinc   x22, x22, xzr, hs
    mov     x24, x1
    stp     x29, x30, [sp, #-16]!
    bl      uart_puts
    mov     x1, #1000
    udiv    x0, x24, x1
    mrs     x2, cntfrq_el0
    mul     x0, x0, x2
    udiv    x0, x0, x22
    udiv    x0, x0, x1
    bl      uart_put_dec
    adr     x0, m_mbs0
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret
// bench_us(x0 = ticks, x1 = calls) -> x0 = tenths of microseconds per call.
bench_us:
    ldr     x2, =10000000
    mul     x0, x0, x2
    mrs     x2, cntfrq_el0
    udiv    x0, x0, x2
    udiv    x0, x0, x1
    ret
bench_nop:
    ret
// bench_print_tenths(x0 = tenths, x1 = suffix): prints "<n>.<d><suffix>".
bench_print_tenths:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     x20, x1
    mov     x2, #10
    udiv    x19, x0, x2
    msub    x0, x19, x2, x0
    str     x0, [sp, #-16]!
    mov     w0, w19
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    ldr     x0, [sp], #16
    bl      uart_put_dec
    mov     x0, x20
    bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// bench_read(x0 = share, x1 = base, x2 = chunk): NEON loads over [base + share*chunk, + chunk).
// chunk is a multiple of 64. smp_run job contract: clobbers x0-x4, v0-v3, v16.
bench_read:
    madd    x3, x0, x2, x1
    add     x4, x3, x2
    movi    v16.16b, #0
1:  ldp     q0, q1, [x3], #32
    ldp     q2, q3, [x3], #32
    eor     v16.16b, v16.16b, v0.16b
    eor     v16.16b, v16.16b, v1.16b
    eor     v16.16b, v16.16b, v2.16b
    eor     v16.16b, v16.16b, v3.16b
    cmp     x3, x4
    b.lo    1b
    ret
// bench_tl1(x0 = share, x1 = reps): reps passes of ternary_dot_packed2 over this share's 16 KB
// weight buffer (L1-resident) with one 2048-byte activation vector.
bench_tl1:
    stp     x29, x30, [sp, #-16]!
    ldr     x4, =bench_w
    add     x4, x4, x0, lsl #14
    mov     x5, x1
1:  mov     x6, #0
2:  ldr     x0, =bench_act
    add     x1, x4, x6, lsl #9
    mov     x2, #BW_NB
    bl      ternary_dot_packed2     // clobbers x0-x3, v0-v7, v16-v31
    add     x6, x6, #1
    cmp     x6, #L1_ROWS
    b.lo    2b
    subs    x5, x5, #1
    b.ne    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_tl1_v1: bench_tl1 with ternary_dot_packed2_v1.
bench_tl1_v1:
    stp     x29, x30, [sp, #-16]!
    ldr     x4, =bench_w
    add     x4, x4, x0, lsl #14
    mov     x5, x1
1:  mov     x6, #0
2:  ldr     x0, =bench_act
    add     x1, x4, x6, lsl #9
    mov     x2, #BW_NB
    bl      ternary_dot_packed2_v1
    add     x6, x6, #1
    cmp     x6, #L1_ROWS
    b.lo    2b
    subs    x5, x5, #1
    b.ne    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_tl1_v2: bench_tl1 with ternary_dot_packed2_v2.
bench_tl1_v2:
    stp     x29, x30, [sp, #-16]!
    ldr     x4, =bench_w
    add     x4, x4, x0, lsl #14
    mov     x5, x1
1:  mov     x6, #0
2:  ldr     x0, =bench_act
    add     x1, x4, x6, lsl #9
    mov     x2, #BW_NB
    bl      ternary_dot_packed2_v2
    add     x6, x6, #1
    cmp     x6, #L1_ROWS
    b.lo    2b
    subs    x5, x5, #1
    b.ne    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_tl1_v3: bench_tl1 with ternary_dot_packed2_v3.
bench_tl1_v3:
    stp     x29, x30, [sp, #-16]!
    ldr     x4, =bench_w
    add     x4, x4, x0, lsl #14
    mov     x5, x1
1:  mov     x6, #0
2:  ldr     x0, =bench_act
    add     x1, x4, x6, lsl #9
    mov     x2, #BW_NB
    bl      ternary_dot_packed2_v3
    add     x6, x6, #1
    cmp     x6, #L1_ROWS
    b.lo    2b
    subs    x5, x5, #1
    b.ne    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_tdram(x0 = share, x1 = base, x2 = chunk): ternary_dot_packed2 over 512-byte rows of the
// model file in [base + share*chunk, + chunk); chunk is a multiple of 512.
bench_tdram:
    ldr     x3, =ternary_dot_packed2
// bench_tdram_k: bench_tdram with the kernel in x3 (it keeps x4-x6).
bench_tdram_k:
    stp     x29, x30, [sp, #-16]!
    mov     x6, x3
    madd    x4, x0, x2, x1
    add     x5, x4, x2
1:  ldr     x0, =bench_act
    mov     x1, x4
    mov     x2, #BW_NB
    blr     x6
    add     x4, x4, #BW_ROW
    cmp     x4, x5
    b.lo    1b
    ldp     x29, x30, [sp], #16
    ret
.section .rodata
m_b0:      .asciz "bench: model "
m_b1:      .asciz " bytes\r\n"
m_r1:      .asciz "read          1 core   "
m_r4:      .asciz "read          4 cores  "
m_t1:      .asciz "ternary L1    1 core   "
m_t4:      .asciz "ternary L1    4 cores  "
m_w1:      .asciz "ternary v2 L1 1 core   "
m_w4:      .asciz "ternary v2 L1 4 cores  "
m_x1:      .asciz "ternary v3 L1 1 core   "
m_x4:      .asciz "ternary v3 L1 4 cores  "
m_v1:      .asciz "ternary v1 L1 1 core   "
m_v4:      .asciz "ternary v1 L1 4 cores  "
m_d1:      .asciz "ternary DRAM  1 core   "
m_d4:      .asciz "ternary DRAM  4 cores  "
m_p2:      .asciz "DRAM pf256    4 cores  "
m_p5:      .asciz "DRAM pf512    4 cores  "
m_p10:     .asciz "DRAM pf1024   4 cores  "
.balign 8
pf_tab:    .quad ternary_dot_packed2_pf256, m_p2, ternary_dot_packed2_pf512, m_p5
           .quad ternary_dot_packed2_pf1024, m_p10, 0, 0
m_mbs:     .asciz " MB/s\r\n"
m_disp:    .asciz "dispatch      4 cores  "
m_mv:      .asciz "matvec up     4 cores  "
m_mv2:     .asciz ", "
m_usc:     .asciz " us/call\r\n"
m_mbs0:    .asciz " MB/s"
m_done:    .asciz "bench: done\r\n"
m_nomodel: .asciz "bench: no model loaded\r\n"
.section .bss
.balign 64
bench_w:   .skip (4 * L1_ROWS * BW_ROW)   // 16 KB of zero packed weights per core
bench_act: .skip 2048
