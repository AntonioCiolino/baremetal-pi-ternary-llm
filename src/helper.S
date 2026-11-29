// Console commands that need no chat state (helper.S). cli_dispatch(x0 = line, x1 = length) ->
// w0 = 1 when the line is one of the commands below and has been executed, 0 otherwise (the caller
// then treats the line as text). Matching is exact (the whole line, case sensitive). Clobbers
// x0-x7 only, so the caller's x19-x28 survive. Commands that touch the conversation (/clear,
// /context) stay in chat.S because they need the engine state and position.
//   /help    list the commands
//   /reboot  restart the board through the BCM2835 power manager watchdog (PM_RSTC full reset
//            after a 10-tick PM_WDOG timeout, both written with the 0x5A password). Under QEMU
//            raspi3b this resets the machine. Real-hardware behaviour is unverified.
// To add a command: add a name string, a handler (ends with ret) and one table entry.
.equ PM_BASE,     0x3F100000
.equ PM_RSTC,     0x1C
.equ PM_WDOG,     0x24
.equ PM_PASSWORD, 0x5A000000
.equ PM_RSTC_FULL, 0x20
.global cli_dispatch
.section .text
cli_dispatch:
    adr     x2, cli_table
1:  ldr     x3, [x2]                // name pointer, 0 ends the table
    cbz     x3, 8f
    mov     x4, #0
2:  ldrb    w5, [x3, x4]            // compare name and line, including the length
    cbz     w5, 4f                  // end of name: the line must end here too
    cmp     x4, x1
    b.hs    5f
    ldrb    w6, [x0, x4]
    cmp     w5, w6
    b.ne    5f
    add     x4, x4, #1
    b       2b
4:  cmp     x4, x1
    b.ne    5f
    ldr     x3, [x2, #8]
    stp     x29, x30, [sp, #-16]!
    blr     x3
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
5:  add     x2, x2, #16
    b       1b
8:  mov     w0, #0
    ret
cli_help:
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_help
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    ret
cli_reboot:
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_reboot
    bl      uart_puts
    ldr     x1, =PM_BASE
    ldr     w2, =(PM_PASSWORD | 10)
    str     w2, [x1, #PM_WDOG]
    ldr     w2, =(PM_PASSWORD | PM_RSTC_FULL)
    str     w2, [x1, #PM_RSTC]
    dsb     sy
1:  wfi
    b       1b
.section .rodata
.balign 8
cli_table:
    .quad   n_help, cli_help
    .quad   n_reboot, cli_reboot
    .quad   0, 0
n_help:     .asciz "/help"
n_reboot:   .asciz "/reboot"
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
            .asciz "  /reboot    restart the board\r\n"
m_reboot:   .asciz "rebooting...\r\n"
