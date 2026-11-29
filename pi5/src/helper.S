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
.section .rodata
.balign 8
cli_table:
    .quad   n_help, cli_help
    .quad   n_reboot, cli_reboot
    .quad   n_bench, cli_bench
    .quad   0, 0
n_help:     .asciz "/help"
n_reboot:   .asciz "/reboot"
n_bench:    .asciz "/bench"
m_help:     .ascii "Commands (a line that is not one of these is sent to the model):\r\n"
            .ascii "  /help      this list\r\n"
            .ascii "  /context   print the whole current context as text\r\n"
            .ascii "  /clear     empty the context\r\n"
            .ascii "  /time      toggle prompt/reply timing after each reply\r\n"
            .ascii "  /system    show the system prompt; /system <text> sets it, /system off\r\n"
            .ascii "             removes it (both empty the context; instruct models only)\r\n"
            .ascii "  /temp X    sampling temperature 0..2 (0 = greedy, the default); /temp shows\r\n"
            .ascii "  /topk N    sample from the N most likely tokens (1..64, default 40)\r\n"
            .ascii "  /seed N    restart the random sequence (repeatable replies)\r\n"
            .ascii "  /model     list the models on the card; /model N or /model NAME switches (each\r\n"
            .ascii "             model keeps its own context, system prompt, sampler and KV cache)\r\n"
            .ascii "  /fim       code completion (FIM models): paste code with <CURSOR>, then a line /end\r\n"
            .ascii "  /fimmax N  longest completion in tokens (default 256)\r\n"
            .ascii "  /bench     memory and ternary-kernel speed (MB/s)\r\n"
            .asciz "  /reboot N  restart the board, into card partition N (model set) on the Pi 5\r\n"
m_reboot:   .asciz "rebooting, partition "
m_reboot2:  .asciz "...\r\n"
m_rebootuse: .asciz "usage: /reboot [0..62]\r\n"
