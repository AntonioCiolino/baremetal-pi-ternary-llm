// Console commands that need no chat state (helper.S). cli_dispatch(x0 = line, x1 = length) ->
// w0 = 1 when the line is one of the commands below and has been executed, 0 otherwise (the caller
// then treats the line as text). A line matches a name when it equals the name or starts with the
// name and a space; the handler gets x0 = argument (after the space), x1 = its length (0 when
// there is none) and returns w0 = 1 (handled) or 0 (not ours: e.g. /help with an argument is sent to
// the model as before). Clobbers x0-x17 and v0-v7/v16-v31 only, so the caller's x19-x28 survive.
// Commands that touch the conversation (/clear, /context) stay in chat.S.
//   /help      list the commands
//   /reboot    restart the board through the BCM2835 power manager watchdog (PM_RSTC full reset
//              after a 10-tick PM_WDOG timeout, both written with the 0x5A password).
//   /reboot N  the same, with partition number N (0..62) written into PM_RSTS first, the way
//              Linux "reboot N" does (bits spread over the even bits 0-10). The firmware can select
//              config.txt sections with [partition=N]; whether the Zero 2 W firmware honours it is
//              the experiment this command exists for (docs/hardware-bringup.md).
//   /bench     memory and ternary-kernel throughput (bench.S)
//   /model     list the card's models; /model NAME = /reboot <its partition> (multi-partition card)
// To add a command: add a name string, a handler (ends with ret) and one table entry.
.equ PM_BASE,     0x3F100000
.equ PM_RSTC,     0x1C
.equ PM_WDOG,     0x24
.equ PM_RSTS,     0x20
.equ PM_PASSWORD, 0x5A000000
.equ PM_RSTC_FULL, 0x20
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
cli_version:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_verp
    bl      uart_puts
    ldr     x0, =kernel_version
    bl      uart_puts
    adr     x0, m_vernl
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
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
// /clock: ARM clock, its maximum, core and SDRAM clocks, core voltage, SoC temperature and the
// firmware's throttle flags, read with the VideoCore mailbox property interface (channel 8; tags
// 0x30002 clock rate (ids 3 ARM, 4 core, 8 SDRAM), 0x30004 max clock rate, 0x30003 voltage (id 1
// core), 0x30006 temperature, 0x30046 get throttled). Throttle bits: 0 under-voltage now, 1 ARM frequency
// capped now, 2 throttled now, 3 soft temperature limit now; bits 16-19 the same "has occurred since
// boot". The buffer is cleaned and invalidated around the call (D-cache on). Gives up after about
// 10^7 polls instead of hanging.
.equ MBOX_BASE,   0x3F00B880
.equ MBOX_TSZ,    148             // mbox_tmpl bytes
cli_clock:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-16]!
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
// clk_mhz(w0 = Hz) prints MHz.
clk_mhz:
    ldr     w1, =1000000
    udiv    w0, w0, w1
    b       uart_put_dec
cli_bench:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-16]!
    bl      bench_run
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
// /model: list the models of the multi-partition card (scripts/prep-sd-multi.sh); /model NAME
// reboots into that model's partition through the /reboot path. Partition 0 is the default boot
// (partition 1 of the card). The table must match the card layout written by prep-sd-multi.sh.
cli_model:
    stp     x29, x30, [sp, #-16]!
    cbnz    x1, 1f
    adr     x0, m_models
    bl      uart_puts
    bl      model_name              // "active: NAME" when the loaded model is one of the four
    cbz     x0, 8f
    str     x0, [sp, #-16]!
    adr     x0, m_active
    bl      uart_puts
    ldr     x0, [sp], #16
    bl      uart_puts
    adr     x0, m_crlf_h
    bl      uart_puts
    b       8f
1:  adr     x2, model_tab
2:  ldr     x3, [x2]                // name, 0 ends the table
    cbz     x3, 7f
    mov     x4, #0
3:  ldrb    w5, [x3, x4]
    cbz     w5, 5f
    cmp     x4, x1
    b.hs    6f
    ldrb    w6, [x0, x4]
    cmp     w5, w6
    b.ne    6f
    add     x4, x4, #1
    b       3b
5:  cmp     x4, x1
    b.ne    6f
    ldr     x11, [x2, #8]
    b       cli_reboot_go
6:  add     x2, x2, #16
    b       2b
7:  adr     x0, m_nomodel_h
    bl      uart_puts
8:  ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
// model_name -> x0 = the name of the loaded model ("falcon", "bitnet", "trilm560", "trilm830"),
// recognised by vocab and n_heads in its header (mid_tab), or 0 for any other model (the tiny test
// models). Clobbers x1-x6.
.global model_name
model_name:
    ldr     x1, =model_state
    ldr     x1, [x1]                // S_BASE: header of the loaded model file
    cbz     x1, 8f
    ldr     w2, [x1, #48]           // H_VOCAB
    ldr     w3, [x1, #36]           // H_HEADS
    adr     x4, mid_tab
1:  ldr     x0, [x4, #8]
    cbz     x0, 9f
    ldp     w5, w6, [x4]
    add     x4, x4, #16
    cmp     w5, w2
    b.ne    1b
    cmp     w6, w3
    b.ne    1b
    ret
8:  mov     x0, #0
9:  ret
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
cli_reboot_go:                      // x11 = partition, frame pushed (also entered from cli_model)
    adr     x0, m_reboot
    bl      uart_puts
    mov     w0, w11
    bl      uart_put_dec
    adr     x0, m_reboot2
    bl      uart_puts
    // spread the 6 partition bits over PM_RSTS bits 0, 2, 4, 6, 8, 10 (Linux bcm2835_wdt)
    mov     w3, #0
    mov     w4, #0                  // bit index
4:  lsr     w6, w11, w4
    and     w6, w6, #1
    lsl     w7, w4, #1
    lsl     w6, w6, w7
    orr     w3, w3, w6
    add     w4, w4, #1
    cmp     w4, #6
    b.lo    4b
    ldr     x1, =PM_BASE
    ldr     w2, [x1, #PM_RSTS]
    ldr     w6, =0xFFFFFAAA         // PM_RSTS_CLR: keep the odd bits, clear the partition field
    and     w2, w2, w6
    and     w2, w2, #0x00FFFFFF     // password byte is written fresh
    orr     w2, w2, w3
    ldr     w6, =PM_PASSWORD
    orr     w2, w2, w6
    str     w2, [x1, #PM_RSTS]
    ldr     w2, =(PM_PASSWORD | 10)
    str     w2, [x1, #PM_WDOG]
    ldr     w2, =(PM_PASSWORD | PM_RSTC_FULL)
    str     w2, [x1, #PM_RSTC]
    dsb     sy
1:  wfi
    b       1b
7:  adr     x0, m_rebootuse
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
.section .rodata
.balign 8
cli_table:
    .quad   n_help, cli_help
    .quad   n_reboot, cli_reboot
    .quad   n_bench, cli_bench
    .quad   n_clock, cli_clock
    .quad   n_model, cli_model
    .quad   n_usb, cli_usb
    .quad   n_version, cli_version
    .quad   0, 0
n_help:     .asciz "/help"
n_version:  .asciz "/version"
m_verp:     .asciz "version: "
m_vernl:    .asciz "\r\n"
n_reboot:   .asciz "/reboot"
n_bench:    .asciz "/bench"
n_clock:    .asciz "/clock"
n_model:    .asciz "/model"
n_usb:      .asciz "/usb"
.balign 8
model_tab:  .quad   mn_falcon, 0
            .quad   mn_bitnet, 2
            .quad   mn_tri560, 3
            .quad   mn_tri830, 5        // 4th volume: diskutil makes it logical partition 5 (slot 4 = extended)
            .quad   0, 0
.balign 8
mid_tab:    .word   32768, 16           // vocab, n_heads -> name (model_name)
            .quad   mn_falcon
            .word   32002, 16
            .quad   mn_bitnet
            .word   50304, 20
            .quad   mn_tri560
            .word   50304, 24
            .quad   mn_tri830
            .quad   0, 0
m_active:   .asciz "active: "
m_crlf_h:   .asciz "\r\n"
mn_falcon:  .asciz "falcon"
mn_bitnet:  .asciz "bitnet"
mn_tri560:  .asciz "trilm560"
mn_tri830:  .asciz "trilm830"
m_models:   .asciz "models: falcon (partition 1, default), bitnet (2), trilm560 (3), trilm830 (5); /model NAME reboots into it\r\n"
m_nomodel_h: .asciz "unknown model; /model lists them\r\n"
m_help:     .ascii "Commands (a line that is not one of these is sent to the model):\r\n"
            .ascii "  /help      this list\r\n"
            .ascii "  /version   kernel version, git commit and build time\r\n"
            .ascii "  /context   print the whole current context as text\r\n"
            .ascii "  /clear     empty the context\r\n"
            .ascii "  /time      toggle prompt/reply timing after each reply\r\n"
            .ascii "  /system    show the system prompt; /system <text> sets it, /system off\r\n"
            .ascii "             removes it (both empty the context; instruct models only)\r\n"
            .ascii "  /temp X    sampling temperature 0..2 (0 = greedy, the default); /temp shows\r\n"
            .ascii "  /topk N    sample from the N most likely tokens (1..64, default 40)\r\n"
            .ascii "  /seed N    restart the random sequence (repeatable replies)\r\n"
            .ascii "  /bench     memory and ternary-kernel speed (MB/s)\r\n"
            .ascii "  /clock     ARM/core/SDRAM clocks, core voltage, temperature, throttle flags\r\n"
            .ascii "  /model     list the models on the card; /model NAME reboots into one\r\n"
            .ascii "  /usb       USB console state and counters\r\n"
            .asciz "  /reboot    restart the board; /reboot N passes partition N (0..62) to the firmware\r\n"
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
m_reboot:   .asciz "rebooting, partition "
m_reboot2:  .asciz "...\r\n"
m_rebootuse: .asciz "usage: /reboot [0..62]\r\n"

.section .bss
.balign 64
mbox_buf:   .skip 192              // mailbox property buffer (64-byte aligned, 3 cache lines)
