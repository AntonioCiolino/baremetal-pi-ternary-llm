// Console commands that need no chat state (helper.S). cli_dispatch(x0 = line, x1 = length) ->
// w0 = 1 when the line is one of the commands below and has been executed, 0 otherwise (the caller
// then treats the line as text). A line matches a name when it equals the name or starts with the
// name and a space; the handler gets x0 = argument (after the space), x1 = its length (0 when
// there is none) and returns w0 = 1 (handled) or 0 (not ours: e.g. /help with an argument is sent to
// the model as before). Clobbers x0-x17 and v0-v7/v16-v31 only, so the caller's x19-x28 survive.
// Commands that touch the conversation (/clear, /context) stay in chat.S.
//   /help      list the commands
//   /reboot N  restart the board. Pi 5: BCM2712 power-manager watchdog with partition N (0..62) in
//              PM_RSTS, so the firmware boots partition N of the card (multi-set card); falls back to
//              PSCI SYSTEM_RESET. QEMU virt: PSCI SYSTEM_RESET, N ignored. Unverified on hardware.
//   /bench     memory and ternary-kernel throughput (bench.S)
// To add a command: add a name string, a handler (ends with ret) and one table entry.
#include "platform.inc"
.global cli_dispatch
.section .text
cli_dispatch:
    adr     x2, cli_table
1:  ldr     x3, [x2]                // name pointer, 0 ends the table
    cbz     x3, 8f
    mov     x4, #0
2:  ldrb    w5, [x3, x4]            // compare name and line
    cbz     w5, 4f                  // end of name: the line must end here or continue with ' '
    cmp     x4, x1
    b.hs    5f
    ldrb    w6, [x0, x4]
    cmp     w5, w6
    b.ne    5f
    add     x4, x4, #1
    b       2b
4:  cmp     x4, x1
    b.eq    6f
    ldrb    w6, [x0, x4]
    cmp     w6, #' '
    b.ne    5f
    add     x4, x4, #1              // argument starts after the space
6:  ldr     x3, [x2, #8]
    stp     x29, x30, [sp, #-16]!
    add     x0, x0, x4
    sub     x1, x1, x4
    blr     x3
    ldp     x29, x30, [sp], #16
    ret
5:  add     x2, x2, #16
    b       1b
8:  mov     w0, #0
    ret
cli_help:
    cbnz    x1, 9f                  // "/help something" goes to the model
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_help
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
cli_bench:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-16]!
    bl      bench_run
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
// reboot_partition(x0 = partition): print and reset into that card partition (chat.S /model across
// sets). Never returns.
.global reboot_partition
reboot_partition:
    stp     x29, x30, [sp, #-16]!
    mov     x11, x0
    b       cli_reboot_go
// /reboot [N]: N = 0..62 decimal (no argument: 0, a plain reset)
cli_reboot:
    stp     x29, x30, [sp, #-16]!
    mov     x11, #0                 // partition (x11: uart_put_dec uses x4-x10)
    cbz     x1, 3f
    add     x6, x0, x1
2:  ldrb    w3, [x0], #1
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    7f
    mov     x4, #10
    madd    x11, x11, x4, x3
    cmp     x11, #62
    b.hi    7f
    cmp     x0, x6
    b.lo    2b
3:
cli_reboot_go:                      // x11 = partition (Pi 5: PM_RSTS; virt: ignored), frame pushed
    adr     x0, m_reboot
    bl      uart_puts
    mov     w0, w11
    bl      uart_put_dec
    adr     x0, m_reboot2
    bl      uart_puts
#ifdef PLAT_PI5
    // BCM2712 power manager (bcm2712-rpi.dtsi pm: watchdog@7d200000, CPU 0x10_7d20_0000), the same
    // registers as the BCM2835 (Linux bcm2835_wdt.c): partition N into PM_RSTS bits 0,2,4,6,8,10,
    // then a full watchdog reset. The firmware boots partition N of the card (multi-set card,
    // scripts/prep-sd-pi5-multi.sh). If the board still runs about 250 ms later, fall back to PSCI
    // SYSTEM_RESET (no partition). Unverified on hardware.
    mov     w3, #0
    mov     w4, #0
50: lsr     w6, w11, w4
    and     w6, w6, #1
    lsl     w7, w4, #1
    lsl     w6, w6, w7
    orr     w3, w3, w6
    add     w4, w4, #1
    cmp     w4, #6
    b.lo    50b
    ldr     x1, =0x107d200000
    ldr     w2, [x1, #0x20]         // PM_RSTS
    ldr     w6, =0xFFFFFAAA         // keep the other bits, clear the partition field
    and     w2, w2, w6
    and     w2, w2, #0x00FFFFFF
    orr     w2, w2, w3
    ldr     w6, =0x5A000000         // password
    orr     w2, w2, w6
    str     w2, [x1, #0x20]
    ldr     w2, =0x5A00000A         // PM_WDOG: 10 ticks
    str     w2, [x1, #0x24]
    ldr     w2, [x1, #0x1C]         // PM_RSTC: WRCFG = full reset
    and     w2, w2, #0xFFFFFFCF
    orr     w2, w2, #0x20
    and     w2, w2, #0x00FFFFFF
    orr     w2, w2, w6
    str     w2, [x1, #0x1C]
    dsb     sy
    mrs     x3, cntfrq_el0
    lsr     x3, x3, #2              // about 250 ms
    mrs     x4, cntvct_el0
51: mrs     x5, cntvct_el0
    sub     x5, x5, x4
    cmp     x5, x3
    b.lo    51b
#endif
    ldr     x0, =0x84000009         // PSCI SYSTEM_RESET
    PSCI_CALL
1:  wfi
    b       1b
7:  adr     x0, m_rebootuse
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
// /clock: ARM clock, its maximum, core and SDRAM clocks, core voltage, SoC temperature and the
// firmware's throttle flags, read with the VideoCore mailbox property interface (channel 8; tags
// 0x30002 clock rate (ids 3 ARM, 4 core, 8 SDRAM), 0x30004 max clock rate, 0x30003 voltage (id 1
// core), 0x30006 temperature, 0x30046 get throttled). Throttle bits: 0 under-voltage now, 1 ARM frequency
// capped now, 2 throttled now, 3 soft temperature limit now; bits 16-19 the same "has occurred since
// boot". The buffer is cleaned and invalidated around the call (D-cache on). Gives up after about
// 10^7 polls instead of hanging.
// Pi 5: the VideoCore mailbox is at 0x107C013880 (inside the DEV_BASE device block); the buffer address
// (low RAM, below 1 GB) is passed as is. Unverified on the board. virt has no mailbox: "/clock" says so.
.equ MBOX_BASE,   0x107C013880
.equ MBOX_TSZ,    148             // mbox_tmpl bytes
cli_clock:
    stp     x29, x30, [sp, #-16]!
#ifndef PLAT_PI5
    adr     x0, m_clknone
    bl      uart_puts
    b       7f
#endif
    cbz     x1, 10f
    // "/clock max" or "/clock N" (MHz): SET_CLOCK_RATE for the ARM, then the report below
    mov     x9, #0
    ldrb    w2, [x0]
    cmp     w2, #'m'
    b.eq    12f
    add     x6, x0, x1
11: ldrb    w3, [x0], #1
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    13f
    mov     x4, #10
    madd    x9, x9, x4, x3
    cmp     x0, x6
    b.lo    11b
    cmp     x9, #100
    b.lo    13f
    ldr     x4, =1000000
    mul     x9, x9, x4
12: mov     x0, x9
    bl      clock_set               // 0 = the firmware's maximum
    b       10f
13: adr     x0, m_clkuse
    bl      uart_puts
    b       7f
10:
    ldr     x0, =mbox_buf
    adr     x1, mbox_tmpl
    mov     x2, #0
1:  ldr     w3, [x1, x2]
    str     w3, [x0, x2]
    add     x2, x2, #4
    cmp     x2, #MBOX_TSZ           // template size (mbox_tmpl)
    b.lo    1b
    dc      civac, x0
    add     x2, x0, #64
    dc      civac, x2
    add     x2, x0, #128
    dc      civac, x2
    dsb     sy
    ldr     x4, =MBOX_BASE
    ldr     x5, =10000000
2:  ldr     w3, [x4, #0x18]         // status: bit 31 full
    tbz     w3, #31, 3f
    subs    x5, x5, #1
    b.ne    2b
    b       8f
3:  orr     w6, w0, #8              // buffer address | channel 8
    str     w6, [x4, #0x20]
    ldr     x5, =10000000
4:  ldr     w3, [x4, #0x18]         // status: bit 30 empty
    tbz     w3, #30, 5f
    subs    x5, x5, #1
    b.ne    4b
    b       8f
5:  ldr     w3, [x4]
    cmp     w3, w6
    b.ne    4b
    dsb     sy
    dc      civac, x0
    add     x2, x0, #64
    dc      civac, x2
    add     x2, x0, #128
    dc      civac, x2
    dsb     sy
    ldr     w3, [x0, #4]
    mov     w2, #0x80000000
    cmp     w3, w2
    b.ne    8f
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    adr     x0, m_clk1
    bl      uart_puts
    ldr     w0, [x19, #24]          // ARM clock, Hz
    bl      clk_mhz
    adr     x0, m_clk2
    bl      uart_puts
    ldr     w0, [x19, #44]          // max ARM clock
    bl      clk_mhz
    adr     x0, m_clk6
    bl      uart_puts
    ldr     w0, [x19, #100]         // core clock (L2 cache, memory bus)
    bl      clk_mhz
    adr     x0, m_clk7
    bl      uart_puts
    ldr     w0, [x19, #120]         // SDRAM clock
    bl      clk_mhz
    adr     x0, m_clk8
    bl      uart_puts
    ldr     w0, [x19, #140]         // core voltage, microvolts -> millivolts
    mov     w1, #1000
    udiv    w0, w0, w1
    bl      uart_put_dec
    adr     x0, m_clk3
    bl      uart_puts
    ldr     w0, [x19, #64]          // temperature, millidegrees C
    mov     w1, #1000
    udiv    w20, w0, w1
    msub    w2, w20, w1, w0
    mov     w1, #100
    udiv    w2, w2, w1              // tenths
    str     w2, [sp, #-16]!
    mov     w0, w20
    bl      uart_put_dec
    mov     w0, #'.'
    bl      uart_putc
    ldr     w0, [sp], #16
    bl      uart_put_dec
    adr     x0, m_clk4
    bl      uart_puts
    ldr     w0, [x19, #80]          // throttled flags
    bl      uart_put_hex32
    adr     x0, m_clk5
    bl      uart_puts
    ldp     x19, x20, [sp], #16
    b       7f
8:  adr     x0, m_clkfail
    bl      uart_puts
7:  ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
// mbox_call(x0 = 64-byte aligned property buffer, at most 64 bytes): channel 8 request; w0 = 0 when the
// firmware answered with success, 1 otherwise (bounded waits). Clobbers x0-x6.
mbox_call:
    dc      civac, x0
    dsb     sy
    ldr     x4, =MBOX_BASE
    ldr     x5, =10000000
2:  ldr     w3, [x4, #0x18]
    tbz     w3, #31, 3f
    subs    x5, x5, #1
    b.ne    2b
    b       8f
3:  orr     w6, w0, #8
    str     w6, [x4, #0x20]
    ldr     x5, =10000000
4:  ldr     w3, [x4, #0x18]
    tbz     w3, #30, 5f
    subs    x5, x5, #1
    b.ne    4b
    b       8f
5:  ldr     w3, [x4]
    cmp     w3, w6
    b.ne    4b
    dsb     sy
    dc      civac, x0
    dsb     sy
    ldr     w3, [x0, #4]
    mov     w2, #0x80000000
    cmp     w3, w2
    b.ne    8f
    mov     w0, #0
    ret
8:  mov     w0, #1
    ret
// clock_tag(w0 = tag, w1 = value) -> x0 = the value word of the answer for the ARM clock (id 3), or
// -1 when the mailbox failed. Tags: 0x30002 get rate, 0x30004 get max rate, 0x38002 set rate
// (value = Hz, skip_turbo 0). Clobbers x0-x7.
clock_tag:
    stp     x29, x30, [sp, #-16]!
    ldr     x7, =mbox_cbuf
    mov     w2, #36
    stp     w2, wzr, [x7]           // size, request
    mov     w2, #12
    stp     w0, w2, [x7, #8]        // tag, value buffer size
    mov     w2, #3
    stp     wzr, w2, [x7, #16]      // request code, clock id ARM
    stp     w1, wzr, [x7, #24]      // value, skip_turbo
    str     wzr, [x7, #32]          // end tag
    mov     x0, x7
    bl      mbox_call
    mov     x1, #-1
    cbnz    w0, 9f
    ldr     w1, [x7, #24]
9:  mov     x0, x1
    ldp     x29, x30, [sp], #16
    ret
// clock_set(x0 = Hz, 0 = the firmware's maximum): sets the ARM clock and prints
// "clock: arm A -> B MHz (max M)". Clobbers x0-x9.
.global clock_set
clock_set:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    ldr     w0, =0x30002
    mov     w1, #0
    bl      clock_tag
    mov     x20, x0                 // clock now
    ldr     w0, =0x30004
    mov     w1, #0
    bl      clock_tag
    mov     x21, x0                 // max
    tbnz    x21, #63, 8f
    cbnz    x19, 1f
    mov     x19, x21
1:  ldr     w0, =0x38002
    mov     w1, w19
    bl      clock_tag
    tbnz    x0, #63, 8f
    ldr     w0, =0x30002            // read back
    mov     w1, #0
    bl      clock_tag
    mov     x22, x0
    adr     x0, m_cs1
    bl      uart_puts
    mov     w0, w20
    bl      clk_mhz
    adr     x0, m_cs2
    bl      uart_puts
    mov     w0, w22
    bl      clk_mhz
    adr     x0, m_cs3
    bl      uart_puts
    mov     w0, w21
    bl      clk_mhz
    adr     x0, m_cs4
    bl      uart_puts
    b       9f
8:  adr     x0, m_clkfail
    bl      uart_puts
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
// clk_mhz(w0 = Hz) prints MHz.
clk_mhz:
    ldr     w1, =1000000
    udiv    w0, w0, w1
    b       uart_put_dec
.section .rodata
.balign 8
cli_table:
    .quad   n_help, cli_help
    .quad   n_reboot, cli_reboot
    .quad   n_bench, cli_bench
    .quad   n_clock, cli_clock
    .quad   0, 0
n_help:     .asciz "/help"
n_reboot:   .asciz "/reboot"
n_bench:    .asciz "/bench"
n_clock:    .asciz "/clock"
m_help:     .ascii "Commands (a line that is not one of these is sent to the model):\r\n"
            .ascii "  /help      this list\r\n"
            .ascii "  /context   print the whole current context as text\r\n"
            .ascii "  /clear     empty the context\r\n"
            .ascii "  /time      toggle prompt/reply timing after each reply\r\n"
            .ascii "  /system    show the system prompt; /system <text> sets it, /system off\r\n"
            .ascii "             removes it (both empty the context; instruct models only)\r\n"
            .ascii "  /temp X    sampling temperature 0..2 (0 = greedy, default 0.70); /temp shows\r\n"
            .ascii "  /topk N    sample from the N most likely tokens (1..64, default 40)\r\n"
            .ascii "  /seed N    restart the random sequence (repeatable replies)\r\n"
            .ascii "  /model     list the models on the card; /model N or /model NAME switches (each\r\n"
            .ascii "             model keeps its own context, system prompt, sampler and KV cache)\r\n"
            .ascii "  /fim       code completion (FIM models): paste code with <CURSOR>, then a line /end\r\n"
            .ascii "  /fimmax N  longest completion in tokens (default 256)\r\n"
            .ascii "  /bench     memory and ternary-kernel speed (MB/s)\r\n"
            .ascii "  /clock     ARM/core/SDRAM clocks, core voltage, temperature, throttle flags;\r\n"
            .ascii "             /clock max or /clock MHz sets the ARM clock (boot sets max)\r\n"
            .asciz "  /reboot N  restart the board, into card partition N (model set) on the Pi 5\r\n"
m_clk1:     .asciz "clock: arm "
m_clk2:     .asciz " MHz (max "
m_clk6:     .asciz " MHz), core "
m_clk7:     .asciz " MHz, sdram "
m_clk8:     .asciz " MHz, "
m_clk3:     .asciz " mV, temp "
m_clk4:     .asciz " C, throttled 0x"
m_clk5:     .asciz " (bits: 0 under-voltage, 1 freq capped, 2 throttled, 3 soft temp limit; +16 since boot)\r\n"
m_clkfail:  .asciz "clock: mailbox did not answer\r\n"
.balign 4
mbox_tmpl:  .word MBOX_TSZ, 0
            .word 0x00030002, 8, 0, 3, 0     // clock rate, ARM
            .word 0x00030004, 8, 0, 3, 0     // max clock rate, ARM
            .word 0x00030006, 8, 0, 0, 0     // temperature
            .word 0x00030046, 4, 0, 0        // get throttled
            .word 0x00030002, 8, 0, 4, 0     // clock rate, CORE (value at 100)
            .word 0x00030002, 8, 0, 8, 0     // clock rate, SDRAM (value at 120)
            .word 0x00030003, 8, 0, 1, 0     // voltage, core (value at 140, microvolts)
            .word 0
m_cs1:      .asciz "clock: arm "
m_cs2:      .asciz " -> "
m_cs3:      .asciz " MHz (max "
m_cs4:      .asciz " MHz)\r\n"
m_clkuse:   .asciz "usage: /clock [max | MHz]\r\n"
m_clknone:  .asciz "clock: no VideoCore mailbox on this platform\r\n"
m_reboot:   .asciz "rebooting, partition "
m_reboot2:  .asciz "...\r\n"
m_rebootuse: .asciz "usage: /reboot [0..62]\r\n"

.section .bss
.balign 64
mbox_buf:   .skip 192
.balign 64
mbox_cbuf:  .skip 64               // clock_tag buffer (one cache line)              // mailbox property buffer (64-byte aligned, 3 cache lines)
