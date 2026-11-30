#include "model.inc"
// /bench (helper.S): is token generation limited by memory bandwidth or by the ternary kernel?
// Prints MB/s for
//   read  1 core / 4 cores          plain NEON loads over the loaded model file (DRAM bandwidth)
//   ternary L1 1 core / 4 cores     ternary_dot_packed2 on 16 KB of packed weights per core that
//                                   stay in L1 (compute ceiling of the kernel)
//   ternary DRAM 1 core / 4 cores   ternary_dot_packed2 streaming the model file as 2048-weight
//                                   rows (what a matvec over the whole model can reach)
//   i4 sdot L1 / DRAM 1 core / 4 cores   i4_dot_g64 (FEAT-002, INT4 group 64 x int8 activations)
//                                   on the same buffers as 2048-weight rows of 1024 bytes
//   dispatch 4 cores                microseconds per smp_run of an empty job (paid per matvec/attention/head)
//   matvec L0 up / down 4 cores     the engine's real path (bitlin) for the active model's layer 0
//                                   projections: MB/s of weight bytes (T_BYTES) and us per call
// The model lines use the active model (/model switches it), not only the initramfs one.
// The ternary lines run ternary_dot_packed2, which is the tbl + sdot kernel on the Pi 5 (FEAT-002).
// MB/s counts packed weight bytes (2 bits per weight) for the ternary lines, 4 bits for the i4 lines. A token reads roughly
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
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    ldr     x1, =model_state        // the active model (initramfs or card slot)
    ldr     x1, [x1]
    cbz     x1, 90f
    ldr     x2, [x1, #H_TOTAL]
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
    // 2b. read, 4 cores, shares interleaved in 4 KB blocks (core c reads blocks c, c+4, ...)
    mrs     x21, cntvct_el0
    adr     x0, bench_read_il
    mov     x1, x19
    mov     x2, x23
    mov     x3, #4096
    bl      smp_run
    adr     x0, m_ri4
    lsl     x1, x23, #2
    bl      bench_rate
    // 2c. same with 64 KB blocks
    mrs     x21, cntvct_el0
    adr     x0, bench_read_il
    mov     x1, x19
    mov     x2, x23
    mov     x3, #65536
    bl      smp_run
    adr     x0, m_ri64
    lsl     x1, x23, #2
    bl      bench_rate
    // 2d. read, 1 core again (after the 4-core runs: is the first 1-core figure a cold-start artefact?)
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    bl      bench_read
    adr     x0, m_r1b
    mov     x1, x20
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
    // 7./8. i4 sdot, L1, 1 core / 4 cores
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, #(L1_REPS / 2)
    bl      bench_il1
    adr     x0, m_i1
    ldr     x1, =(L1_REPS / 2 * L1_ROWS * BW_ROW)
    bl      bench_rate
    mrs     x21, cntvct_el0
    adr     x0, bench_il1
    mov     x1, #(L1_REPS / 2)
    bl      smp_run
    adr     x0, m_i4
    ldr     x1, =(4 * L1_REPS / 2 * L1_ROWS * BW_ROW)
    bl      bench_rate
    // 9./10. i4 sdot, DRAM, 1 core / 4 cores
    mrs     x21, cntvct_el0
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    bl      bench_idram
    adr     x0, m_e1
    mov     x1, x20
    bl      bench_rate
    mrs     x21, cntvct_el0
    adr     x0, bench_idram
    mov     x1, x19
    mov     x2, x23
    bl      smp_run
    adr     x0, m_e4
    lsl     x1, x23, #2
    bl      bench_rate
    // dispatch: 2000 empty smp_run jobs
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
    mov     x20, x0
    adr     x0, m_disp
    bl      uart_puts
    mov     x0, x20
    adr     x1, m_usc
    bl      bench_print_tenths
    // the engine's real matvec (bitlin: ternary, INT4 or INT8 path of the active model) on layer 0
    // up and down, 20 calls each
    mov     x0, #20
    mov     x1, #0
    adr     x2, m_mvu
    bl      bench_mv
    mov     x0, #20
    mov     x1, #1
    adr     x2, m_mvd
    bl      bench_mv
    adr     x0, m_done
    bl      uart_puts
    b       99f
90: adr     x0, m_nomodel
    bl      uart_puts
99: ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp], #64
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
// bench_mv(x0 = reps, x1 = 0 up / 1 down, x2 = label): "<label><MB/s> MB/s, <t> us/call".
bench_mv:
    stp     x29, x30, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x23, x0
    mov     x24, x2
    bl      engine_bench            // x0 ticks, x1 bytes per call
    cbz     x0, 9f
    mov     x22, x0
    mul     x1, x1, x23
    mrs     x21, cntvct_el0
    sub     x21, x21, x22           // start tick so bench_rate measures the calls
    stp     x22, xzr, [sp, #-16]!
    mov     x0, x24
    bl      bench_rate_noeol
    adr     x0, m_mv2
    bl      uart_puts
    ldp     x0, xzr, [sp], #16
    mov     x1, x23
    bl      bench_us
    adr     x1, m_usc
    bl      bench_print_tenths
9:  ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// bench_rate_noeol: bench_rate without the line end.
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
    msub    x2, x19, x2, x0
    stp     x2, xzr, [sp, #-16]!
    mov     w0, w19
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    ldp     x0, xzr, [sp], #16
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
// bench_read_il(x0 = share, x1 = base, x2 = quarter, x3 = block): the same loads as bench_read over
// [base, base + 4*quarter), but core c reads blocks c, c+4, c+8, ... of `block` bytes (a multiple
// of 64), so all four cores stream neighbouring memory at once. Same job contract as bench_read.
bench_read_il:
    lsl     x2, x2, #2
    add     x2, x1, x2              // end of the region
    madd    x4, x0, x3, x1          // first block of this share
    lsl     x0, x3, #2
    sub     x0, x0, x3              // skip: 3 blocks belong to the other cores
    movi    v16.16b, #0
1:  add     x1, x4, x3              // end of this block
    cmp     x1, x2
    b.hi    3f
2:  ldp     q0, q1, [x4], #32
    ldp     q2, q3, [x4], #32
    eor     v16.16b, v16.16b, v0.16b
    eor     v16.16b, v16.16b, v1.16b
    eor     v16.16b, v16.16b, v2.16b
    eor     v16.16b, v16.16b, v3.16b
    cmp     x4, x1
    b.lo    2b
    add     x4, x4, x0
    b       1b
3:  ret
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
// bench_tdram(x0 = share, x1 = base, x2 = chunk): ternary_dot_packed2 over 512-byte rows of the
// model file in [base + share*chunk, + chunk); chunk is a multiple of 512.
bench_tdram:
    stp     x29, x30, [sp, #-16]!
    madd    x4, x0, x2, x1
    add     x5, x4, x2
1:  ldr     x0, =bench_act
    mov     x1, x4
    mov     x2, #BW_NB
    bl      ternary_dot_packed2
    add     x4, x4, #BW_ROW
    cmp     x4, x5
    b.lo    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_il1(x0 = share, x1 = reps): reps passes of i4_dot_g64 over this share's 16 KB buffer as
// 16 rows of 1024 bytes (2048 weights, 32 groups).
bench_il1:
    stp     x29, x30, [sp, #-16]!
    ldr     x6, =bench_w
    add     x6, x6, x0, lsl #14
    mov     x7, x1
1:  mov     x8, #0
2:  add     x0, x6, x8, lsl #10
    ldr     x1, =bench_act
    ldr     x2, =bench_sc
    mov     x3, x2
    mov     x4, #32
    bl      i4_dot_g64              // clobbers x0-x4, v0-v7, v16-v31
    add     x8, x8, #1
    cmp     x8, #(L1_ROWS / 2)
    b.lo    2b
    subs    x7, x7, #1
    b.ne    1b
    ldp     x29, x30, [sp], #16
    ret
// bench_idram(x0 = share, x1 = base, x2 = chunk): i4_dot_g64 over 1024-byte rows of the model file.
bench_idram:
    stp     x29, x30, [sp, #-16]!
    madd    x6, x0, x2, x1
    add     x7, x6, x2
1:  mov     x0, x6
    ldr     x1, =bench_act
    ldr     x2, =bench_sc
    mov     x3, x2
    mov     x4, #32
    bl      i4_dot_g64
    add     x6, x6, #1024
    cmp     x6, x7
    b.lo    1b
    ldp     x29, x30, [sp], #16
    ret
.section .rodata
m_b0:      .asciz "bench: model "
m_b1:      .asciz " bytes\r\n"
m_r1:      .asciz "read               1 core   "
m_r4:      .asciz "read               4 cores  "
m_ri4:     .asciz "read il 4K         4 cores  "
m_ri64:    .asciz "read il 64K        4 cores  "
m_r1b:     .asciz "read (again)       1 core   "
m_t1:      .asciz "ternary sdot L1    1 core   "
m_t4:      .asciz "ternary sdot L1    4 cores  "
m_d1:      .asciz "ternary sdot DRAM  1 core   "
m_d4:      .asciz "ternary sdot DRAM  4 cores  "
m_i1:      .asciz "i4 sdot L1         1 core   "
m_i4:      .asciz "i4 sdot L1         4 cores  "
m_e1:      .asciz "i4 sdot DRAM       1 core   "
m_e4:      .asciz "i4 sdot DRAM       4 cores  "
m_mbs:     .asciz " MB/s\r\n"
m_disp:    .asciz "dispatch           4 cores  "
m_mvu:     .asciz "matvec L0 up       4 cores  "
m_mvd:     .asciz "matvec L0 down     4 cores  "
m_mv2:     .asciz ", "
m_usc:     .asciz " us/call\r\n"
m_mbs0:    .asciz " MB/s"
m_done:    .asciz "bench: done\r\n"
m_nomodel: .asciz "bench: no model loaded\r\n"
.section .bss
.balign 64
bench_w:   .skip (4 * L1_ROWS * BW_ROW)   // 16 KB of zero packed weights per core
bench_act: .skip 2048
bench_sc:  .skip 128                       // 32 zero group scales (i4 lines)
