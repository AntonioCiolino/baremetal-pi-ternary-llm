// Multi-core dispatch for the engine. Cores 1-3 sit in smp_worker (entered from
// secondary_entry in boot.S, MMU and caches on). Core 0 calls smp_run(fn, a0..a5): every
// core, core 0 included, runs fn(core, a0..a5) and core 0 waits until the other three are
// done. fn gets x0 = share number 0..3 and x1..x6 = a0..a5 and may clobber x0-x17 and
// v0-v7/v16-v31; it must keep x19-x28 (AAPCS64). Jobs only read shared data and write
// disjoint output ranges (smp_range), they never touch the UART or engine_state fields.
//
// Job slot (.bss, outside engine_state, which engine_reset zeroes):
//   +0 generation (stlr by core 0, ldar by workers)   +8 fn   +16..+56 a0..a5
//   +64 done count (ldaxr/stlxr by workers: Cortex-A53 has no LSE atomics)
// Core 0 stores fn and args, clears done, then bumps the generation and rings the workers.
// A worker that sees a new generation runs the job, wakes core 0 and adds one to done.
// Core 0 only starts the next
// job after done == 3, so a worker never misses a generation.
//
// -DSINGLE_CORE: smp_run runs the four shares one after another on core 0, so partitions
// and results are identical to the four-core build.
// -DSMP_MUTATE (tests only): smp_range drops the last row of every chunk.
// -DSMP_NOWAKE (tests only, boot.S): cores 1-3 are never started, to test the fallback below.
// Start-up check: each worker adds one to smp_online when it reaches smp_worker. smp_settle
// (core 0, from main) waits up to 200 ms for all three, sets smp_cores to 4, or to 1 when any
// is missing, and prints "SMP cores=N". With smp_cores != 4 smp_run runs the four shares one
// after another on core 0 (the -DSINGLE_CORE path, same partition and results), so a core that
// fails to start on real hardware cannot hang the engine.
// Pi 5 / QEMU virt (PLAT_PSCI, platform.inc): no ARM-local mailboxes and no interrupt controller
// set up, so the waits use events. A worker reads the generation with ldaxr and sleeps in wfe; core 0
// publishes it with stlr (which clears the workers' exclusive monitors and so wakes them) plus
// dsb sy and sev. Core 0 waits for done == 3 the same way (the workers' stlxr and a sev wake it).
// -DSMP_SPIN replaces every wfe by yield (pure polling), the fallback if events misbehave.
// Hardware behaviour is unverified.
#include "platform.inc"
.macro WAIT_EVENT
#ifdef SMP_SPIN
    yield
#else
    wfe
#endif
.endm
.equ J_FN,   8
.equ J_A0,   16
.equ J_DONE, 64
.global smp_run
.global smp_range
.global smp_worker
.global smp_rows
.global smp_settle
.global smp_cores
// ARM local peripherals (BCM2836 style, also emulated by QEMU raspi3b): core N mailbox 0 is
// written at LOCAL + 0x80 + 16 * N, read and cleared at + 0xC0 + 16 * N; its interrupt
// enable is bit 4 of LOCAL + 0x50 + 4 * N. An idle worker sleeps in wfi (PSTATE.I stays
// masked, a pending interrupt still wakes it, same as the UART wait in boot.S); core 0
// rings the mailbox of cores 1-3 after publishing a job. Core 0 waits for the workers the
// same way: each worker sets core 0's mailbox 1 (enable bit 5) before it counts itself done,
// core 0 sleeps in wfi until done == 3 and then clears it, so no stale request is left to
// wake later wfi waits (uart_getc). wfe/sev was tried first: under QEMU 11.1 raspi3b core 0
// sometimes stayed in wfe after the last worker's sev (done == 3 in memory, all four vCPUs
// asleep), so events are not used.
.equ LOCAL_BASE, 0x40000000
.section .rodata
m_smp:    .asciz "SMP cores="
m_smp1:   .asciz " (single-core build)\r\n"
m_nl_smp: .asciz "\r\n"
m_smpfb:  .asciz " (cores 1-3 did not start, running on core 0)\r\n"
.section .text
// smp_run(x0 = fn, x1..x6 = args)
smp_run:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    ldr     x19, =smp_job
    str     x0, [x19, #J_FN]
    stp     x1, x2, [x19, #J_A0]
    stp     x3, x4, [x19, #(J_A0 + 16)]
    stp     x5, x6, [x19, #(J_A0 + 32)]
#ifndef SINGLE_CORE
    ldr     x8, =smp_cores
    ldr     w8, [x8]
    cmp     w8, #4
    b.eq    5f
#endif
    mov     x20, #0                 // serial: shares 0-3 one after another on core 0
1:  ldr     x9, [x19, #J_FN]
    mov     x0, x20
    ldp     x1, x2, [x19, #J_A0]
    ldp     x3, x4, [x19, #(J_A0 + 16)]
    ldp     x5, x6, [x19, #(J_A0 + 32)]
    blr     x9
    add     x20, x20, #1
    cmp     x20, #4
    b.lo    1b
#ifndef SINGLE_CORE
    b       6f
5:  str     xzr, [x19, #J_DONE]
    ldr     x8, [x19]
    add     x8, x8, #1
    stlr    x8, [x19]               // release: fn, args and done are visible before this
    dsb     sy                      // and the generation before the mailbox writes below
#ifdef PLAT_PSCI
    sev
#else
    ldr     x1, =(LOCAL_BASE + 0x50)
    mov     w2, #(1 << 5)           // core 0: mailbox 1 interrupt (wake from wfi)
    str     w2, [x1]
    ldr     x1, =(LOCAL_BASE + 0x80)
    mov     w2, #1
    str     w2, [x1, #16]           // wake workers 1-3
    str     w2, [x1, #32]
    str     w2, [x1, #48]
#endif
    ldr     x9, [x19, #J_FN]
    mov     x0, #0
    ldp     x1, x2, [x19, #J_A0]
    ldp     x3, x4, [x19, #(J_A0 + 16)]
    ldp     x5, x6, [x19, #(J_A0 + 32)]
    blr     x9
    add     x1, x19, #J_DONE
#ifdef PLAT_PSCI
2:  ldaxr   x2, [x1]                // arms the exclusive monitor: a worker's stlxr wakes the wfe
    cmp     x2, #3
    b.eq    3f
    WAIT_EVENT
    b       2b
3:  clrex
#else
2:  ldar    x2, [x1]
    cmp     x2, #3
    b.eq    3f
    wfi
    b       2b
3:  ldr     x1, =(LOCAL_BASE + 0xC4)  // core 0 mailbox 1 read/clear
    mov     w2, #-1
    str     w2, [x1]
    dsb     sy
#endif
6:
#endif
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// smp_settle(): see the start-up check above. Prints one line. Clobbers x0-x12.
smp_settle:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     w19, #1
#ifndef SINGLE_CORE
    mrs     x20, cntfrq_el0
    mov     x1, #5
    udiv    x20, x20, x1            // 200 ms in ticks
    isb
    mrs     x2, cntvct_el0
    add     x20, x20, x2            // deadline
    ldr     x1, =smp_online
1:  ldar    x3, [x1]
    cmp     x3, #3
    b.eq    2f
    isb
    mrs     x2, cntvct_el0
    cmp     x2, x20
    b.lo    1b
    b       3f
2:  mov     w19, #4
3:
#endif
    ldr     x0, =smp_cores
    str     w19, [x0]
    adr     x0, m_smp
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_dec
#ifdef SINGLE_CORE
    adr     x0, m_smp1
#else
    adr     x0, m_nl_smp
    cmp     w19, #4
    b.eq    4f
    adr     x0, m_smpfb
#endif
4:  bl      uart_puts
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// smp_worker: cores 1-3 forever.
smp_worker:
    CORE_ID x19
    ldr     x21, =smp_job
    mov     x20, #0                 // last generation run
    ldr     x1, =smp_online         // start-up check: count this core in
7:  ldaxr   x2, [x1]
    add     x2, x2, #1
    stlxr   w3, x2, [x1]
    cbnz    w3, 7b
#ifndef PLAT_PSCI
    ldr     x1, =(LOCAL_BASE + 0x50)
    mov     w2, #(1 << 4)           // mailbox 0 interrupt on this core
    str     w2, [x1, x19, lsl #2]
    ldr     x23, =(LOCAL_BASE + 0xC0)
    add     x23, x23, x19, lsl #4   // this core's mailbox 0 read/clear register
#endif
#ifdef PLAT_PSCI
1:  ldaxr   x22, [x21]              // arms the exclusive monitor: core 0's stlr wakes the wfe
    cmp     x22, x20
    b.ne    2f
    WAIT_EVENT
    b       1b
2:  clrex
#else
1:  ldar    x22, [x21]
    cmp     x22, x20
    b.ne    2f
    wfi
    mov     w2, #-1
    str     w2, [x23]               // acknowledge, then look at the generation again
    b       1b
2:
#endif
    mov     x20, x22
    ldr     x9, [x21, #J_FN]
    mov     x0, x19
    ldp     x1, x2, [x21, #J_A0]
    ldp     x3, x4, [x21, #(J_A0 + 16)]
    ldp     x5, x6, [x21, #(J_A0 + 32)]
    blr     x9
#ifndef PLAT_PSCI
    ldr     x1, =(LOCAL_BASE + 0x84)  // core 0 mailbox 1 set: wake core 0
    mov     w2, #1
    str     w2, [x1]
    dsb     sy                      // the wake request lands before done counts this core
#endif
    add     x1, x21, #J_DONE
3:  ldaxr   x2, [x1]
    add     x2, x2, #1
    stlxr   w3, x2, [x1]
    cbnz    w3, 3b
#ifdef PLAT_PSCI
    dsb     sy
    sev                             // wake core 0 even if the monitor event was missed
#endif
    b       1b
// smp_range(x0 = n, x1 = share) -> x0 = lo, x1 = hi: this share's rows [lo, hi). chunk =
// ceil(n / 4), rounded up to a multiple of 16 when n >= 64 so that the float outputs of two
// shares never sit on one 64-byte cache line. Adds hi - lo to this share's smp_rows counter
// (one cache line per share). Clobbers x2-x8.
smp_range:
    add     x2, x0, #3
    lsr     x2, x2, #2
    cmp     x0, #64
    b.lo    1f
    add     x2, x2, #15
    and     x2, x2, #-16
1:  mul     x3, x1, x2
    cmp     x3, x0
    csel    x3, x3, x0, lo          // lo = min(share * chunk, n)
    add     x4, x3, x2
    cmp     x4, x0
    csel    x4, x4, x0, lo          // hi = min(lo + chunk, n)
#ifdef SMP_MUTATE
    cmp     x4, x3
    b.ls    2f
    sub     x4, x4, #1              // mutant: the last row of every chunk is never computed
2:
#endif
    ldr     x5, =smp_rows
    add     x5, x5, x1, lsl #6
    ldr     x7, [x5]
    sub     x8, x4, x3
    add     x7, x7, x8
    str     x7, [x5]
    mov     x0, x3
    mov     x1, x4
    ret
.section .bss
.balign 64
smp_job:  .skip 128
smp_online: .skip 8                 // workers that reached smp_worker
smp_cores:  .skip 8                 // cores used by smp_run (4, or 1 = serial)
smp_rows: .skip 256
