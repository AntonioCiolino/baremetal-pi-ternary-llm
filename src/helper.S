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
//   Pi 5 / QEMU virt (PLAT_PSCI): /reboot is PSCI SYSTEM_RESET (0x84000009); the partition number N
//   is checked and printed but has no effect (no PM_RSTS there). Hardware behaviour is unverified.
#include "platform.inc"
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
// /model: list the models of the multi-partition card (scripts/prep-sd-multi.sh); /model NAME
// reboots into that model's partition through the /reboot path. Partition 0 is the default boot
// (partition 1 of the card). The table must match the card layout written by prep-sd-multi.sh.
cli_model:
    stp     x29, x30, [sp, #-16]!
    cbnz    x1, 1f
    adr     x0, m_models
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
#ifdef PLAT_PSCI
    ldr     x0, =0x84000009         // PSCI SYSTEM_RESET
    PSCI_CALL
1:  wfi
    b       1b
#else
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
#endif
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
    .quad   n_model, cli_model
    .quad   0, 0
n_help:     .asciz "/help"
n_reboot:   .asciz "/reboot"
n_bench:    .asciz "/bench"
n_model:    .asciz "/model"
.balign 8
model_tab:  .quad   mn_falcon, 0
            .quad   mn_bitnet, 2
            .quad   mn_tri560, 3
            .quad   mn_tri830, 4
            .quad   0, 0
mn_falcon:  .asciz "falcon"
mn_bitnet:  .asciz "bitnet"
mn_tri560:  .asciz "trilm560"
mn_tri830:  .asciz "trilm830"
m_models:   .asciz "models: falcon (partition 1, default), bitnet (2), trilm560 (3), trilm830 (4); /model NAME reboots into it\r\n"
m_nomodel_h: .asciz "unknown model; /model lists them\r\n"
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
            .ascii "  /bench     memory and ternary-kernel speed (MB/s)\r\n"
            .ascii "  /model     list the models on the card; /model NAME reboots into one\r\n"
            .asciz "  /reboot    restart the board; /reboot N passes partition N (0..62) to the firmware\r\n"
m_reboot:   .asciz "rebooting, partition "
m_reboot2:  .asciz "...\r\n"
m_rebootuse: .asciz "usage: /reboot [0..62]\r\n"
