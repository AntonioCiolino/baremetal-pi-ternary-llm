// DWC2 device-mode driver and console hooks for the USB CDC-ACM console (FEAT-002).
// Written from the register facts in docs/usb-gadget-findings.md; no code is copied from any
// project. Slave (PIO) mode, no DMA, no interrupt handlers: usb_service is polled from the
// console hooks (boot.S) and wfi in uart_getc wakes on GPU IRQ 9 (PSTATE.I stays masked).
// Every wait is bounded by a cntvct deadline or an iteration count. Core 0 only.
// QEMU raspi3b emulates the DWC2 in host mode only: usb_init then stays off, silently.
// -DUSB_OFF: stubs only (nothing is hooked, the image links and behaves as before).
.global usb_st, usb_on, usb_init, usb_connect, usb_service, usb_kick, cli_usb
.global usb_h_puts, usb_h_putc, usb_h_text, usb_h_poll
.equ USB_PERI,      0x3F000000
.equ USB_MBOX,      0x3F00B880
.equ USB_IRQEN1,    0x3F00B210      // ENABLE_IRQS_1, bit 9 = GPU IRQ 9 (DWC2)
// DWC2 register offsets and bit numbers. tools/usb_regcheck.py compares every DWC_ line
// with an independent table: keep one literal per line.
.equ DWC_BASE,              0x3F980000
.equ DWC_GOTGCTL,           0x000
.equ DWC_GAHBCFG,           0x008
.equ DWC_GUSBCFG,           0x00C
.equ DWC_GRSTCTL,           0x010
.equ DWC_GINTSTS,           0x014
.equ DWC_GINTMSK,           0x018
.equ DWC_GRXSTSP,           0x020
.equ DWC_GRXFSIZ,           0x024
.equ DWC_GNPTXFSIZ,         0x028
.equ DWC_GSNPSID,           0x040
.equ DWC_GHWCFG3,           0x04C
.equ DWC_GHWCFG4,           0x050
.equ DWC_DIEPTXF1,          0x104
.equ DWC_DIEPTXF2,          0x108
.equ DWC_DCFG,              0x800
.equ DWC_DCTL,              0x804
.equ DWC_DSTS,              0x808
.equ DWC_DIEPMSK,           0x810
.equ DWC_DOEPMSK,           0x814
.equ DWC_DAINT,             0x818
.equ DWC_DAINTMSK,          0x81C
.equ DWC_DIEPCTL0,          0x900
.equ DWC_DIEPINT0,          0x908
.equ DWC_DIEPTSIZ0,         0x910
.equ DWC_DOEPCTL0,          0xB00
.equ DWC_DOEPINT0,          0xB08
.equ DWC_DOEPTSIZ0,         0xB10
.equ DWC_PCGCTL,            0xE00
.equ DWC_FIFO0,             0x1000
.equ DWC_EPSTRIDE,          0x20
.equ DWC_GOTGCTL_BVALOEN,   6
.equ DWC_GOTGCTL_BVALOVAL,  7
.equ DWC_GAHBCFG_GLBLINTR,  0
.equ DWC_GUSBCFG_PHYIF16,   3
.equ DWC_GUSBCFG_ULPI_UTMI, 4
.equ DWC_GUSBCFG_PHYSEL,    6
.equ DWC_GUSBCFG_TRDT_SHIFT, 10
.equ DWC_GUSBCFG_FHMOD,     29
.equ DWC_GUSBCFG_FDMOD,     30
.equ DWC_GRSTCTL_CSFTRST,   0
.equ DWC_GRSTCTL_RXFFLSH,   4
.equ DWC_GRSTCTL_TXFFLSH,   5
.equ DWC_GRSTCTL_TXFNUM_SHIFT, 6
.equ DWC_GRSTCTL_AHBIDLE,   31
.equ DWC_GINT_CURMOD,       0
.equ DWC_GINT_RXFLVL,       4
.equ DWC_GINT_USBSUSP,      11
.equ DWC_GINT_USBRST,       12
.equ DWC_GINT_ENUMDONE,     13
.equ DWC_GINT_IEPINT,       18
.equ DWC_GINT_OEPINT,       19
.equ DWC_GINT_WKUP,         31
.equ DWC_DCTL_SFTDISCON,    1
.equ DWC_GHWCFG4_DEDFIFO,   25
.equ DWC_EPCTL_USBACT,      15
.equ DWC_EPCTL_EPTYPE_SHIFT, 18
.equ DWC_EPCTL_STALL,       21
.equ DWC_EPCTL_TXFNUM_SHIFT, 22
.equ DWC_EPCTL_CNAK,        26
.equ DWC_EPCTL_SNAK,        27
.equ DWC_EPCTL_SETD0PID,    28
.equ DWC_EPCTL_EPDIS,       30
.equ DWC_EPCTL_EPENA,       31
.equ DWC_TSIZ_PKTCNT_SHIFT, 19
.equ DWC_DOEPTSIZ_SUPCNT_SHIFT, 29
.equ DWC_RXSTS_BCNT_SHIFT,  4
.equ DWC_RXSTS_PKTSTS_SHIFT, 17
// Composite values (not checked by the table)
.equ K_EPEN_CNAK,   ((1 << DWC_EPCTL_EPENA) | (1 << DWC_EPCTL_CNAK))
.equ K_EP0_SETUP,   ((3 << DWC_DOEPTSIZ_SUPCNT_SHIFT) | (1 << DWC_TSIZ_PKTCNT_SHIFT) | 24)
.equ K_GINT_MASK,   ((1 << DWC_GINT_RXFLVL) | (1 << DWC_GINT_USBSUSP) | (1 << DWC_GINT_USBRST) | (1 << DWC_GINT_ENUMDONE) | (1 << DWC_GINT_IEPINT) | (1 << DWC_GINT_OEPINT) | (1 << DWC_GINT_WKUP))
.equ DWC_EP1_OFF,   DWC_EPSTRIDE
.equ DWC_EP2_OFF,   (2 * DWC_EPSTRIDE)
// usb_st: driver state block (bss)
.equ ST_STATE,      0           // 0 off, 1 default, 2 addressed, 3 configured, 4 suspended
.equ ST_BUSY,       1           // EP1 IN transfer in flight
.equ ST_ADDR,       2
.equ ST_SPEED,      3           // 1 high speed
.equ ST_BULKMPS,    4           // half word
.equ ST_EP0STATE,   6           // 0 idle, 1 data IN, 2 wait status OUT, 3 data OUT, 4 status IN sent
.equ ST_REASON,     7
.equ ST_EP0PTR,     8
.equ ST_EP0LEN,     16
.equ ST_OUTLEN,     20
.equ ST_OUTPTR,     24
.equ ST_ARMED,      32          // EP1 OUT armed
.equ ST_C_RESET,    36
.equ ST_C_SETUP,    40
.equ ST_C_IN,       44
.equ ST_C_OUT,      48
.equ ST_PWR,        52          // usb_i_power result of the boot call (0 ok, else the failing stage)
.equ ST_SETUPB,     56          // last SETUP packet (8 bytes)
.section .text
#ifdef USB_OFF
usb_init:
usb_connect:
usb_service:
usb_kick:
    ret
cli_usb:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-16]!
    adr     x0, m_usb_disabled
    bl      uart_puts
    ldp     x29, x30, [sp], #16
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
.section .rodata
m_usb_disabled: .asciz "usb: disabled in this build (-DUSB_OFF)\r\n"
.section .data
usb_on: .byte 0
#else
// ---- helpers -------------------------------------------------------------------------
// usb_wait(x0 = register address, w1 = mask, w2 = wanted value, w3 = timeout ms)
//   -> w0 = 1 when (reg & mask) == value before the deadline, else 0. Clobbers x0-x5.
usb_wait:
    mrs     x4, cntfrq_el0
    mov     x5, #1000
    udiv    x4, x4, x5
    mul     x4, x4, x3
    mrs     x5, cntvct_el0
    add     x4, x4, x5
1:  ldr     w5, [x0]
    and     w5, w5, w1
    cmp     w5, w2
    b.eq    2f
    mrs     x5, cntvct_el0
    cmp     x5, x4
    b.lo    1b
    mov     w0, #0
    ret
2:  mov     w0, #1
    ret
// usb_delay_ms(w0 = ms). Clobbers x0-x2.
usb_delay_ms:
    mrs     x1, cntfrq_el0
    mov     x2, #1000
    udiv    x1, x1, x2
    mul     x1, x1, x0
    mrs     x2, cntvct_el0
    add     x1, x1, x2
1:  mrs     x2, cntvct_el0
    cmp     x2, x1
    b.lo    1b
    ret
// ---- init ----------------------------------------------------------------------------
// Power the USB block through the VideoCore mailbox (tag 0x28001, device 3, ON|WAIT).
// -> w0 = 1 when the mailbox answered, 0 on timeout. Clobbers x0-x9.
usb_i_power:
    // Three tries; each waits up to 1 s for room and for the answer, then checks the firmware's
    // response code (0x80000000) and the returned power state (bit 0 on). -> w0 = 0 ok, else the
    // stage of the last try: 1 mailbox full, 2 no answer, 3 other mail only, 4 response code bad,
    // 5 power state still off. Clobbers x0-x9, x12.
    stp     x29, x30, [sp, #-16]!
    mov     w12, #3
0:  ldr     x7, =usb_mbox
    adr     x1, usb_mbox_tmpl
    ldp     x2, x3, [x1]
    stp     x2, x3, [x7]
    ldp     x2, x3, [x1, #16]
    stp     x2, x3, [x7, #16]
    dc      civac, x7
    dsb     sy
    ldr     x8, =USB_MBOX
    mov     w9, #1
    add     x0, x8, #0x38               // write mailbox status: bit 31 full
    ldr     w1, =0x80000000
    mov     w2, #0
    mov     w3, #1000
    bl      usb_wait
    cbz     w0, 8f
    orr     w6, w7, #8                  // buffer address | channel 8
    str     w6, [x8, #0x20]
    mov     w9, #2
    mov     w5, #16
2:  stp     x5, x6, [sp, #-16]!
    add     x0, x8, #0x18               // read mailbox status: bit 30 empty
    mov     w1, #(1 << 30)
    mov     w2, #0
    mov     w3, #1000
    bl      usb_wait
    ldp     x5, x6, [sp], #16
    cbz     w0, 8f
    mov     w9, #3
    ldr     w0, [x8]
    cmp     w0, w6
    b.eq    3f
    subs    w5, w5, #1
    b.ne    2b
    b       8f
3:  dsb     sy
    dc      civac, x7
    dsb     sy
    mov     w9, #4
    ldr     w0, [x7, #4]
    ldr     w1, =0x80000000
    cmp     w0, w1
    b.ne    8f
    mov     w9, #5
    ldr     w0, [x7, #24]               // state word of the answer
    tbz     w0, #0, 8f
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret
8:  subs    w12, w12, #1
    b.ne    0b
    mov     w0, w9
    ldp     x29, x30, [sp], #16
    ret
// GUSBCFG: UTMI+ 8 bit, TRDT 5, force device mode. x10 = base. Clobbers x0-x1.
usb_i_phy:
    ldr     w0, [x10, #DWC_GUSBCFG]
    ldr     w1, =((1 << DWC_GUSBCFG_PHYIF16) | (1 << DWC_GUSBCFG_ULPI_UTMI) | (1 << DWC_GUSBCFG_PHYSEL) | (1 << DWC_GUSBCFG_FHMOD) | (0xF << DWC_GUSBCFG_TRDT_SHIFT))
    bic     w0, w0, w1
    ldr     w1, =((1 << DWC_GUSBCFG_FDMOD) | (5 << DWC_GUSBCFG_TRDT_SHIFT))
    orr     w0, w0, w1
    str     w0, [x10, #DWC_GUSBCFG]
    ret
// Flush all TX FIFOs, then the RX FIFO. x10 = base. Clobbers x0-x5.
usb_i_flush:
    stp     x29, x30, [sp, #-16]!
    ldr     w0, =((0x10 << DWC_GRSTCTL_TXFNUM_SHIFT) | (1 << DWC_GRSTCTL_TXFFLSH))
    str     w0, [x10, #DWC_GRSTCTL]
    add     x0, x10, #DWC_GRSTCTL
    mov     w1, #(1 << DWC_GRSTCTL_TXFFLSH)
    mov     w2, #0
    mov     w3, #10
    bl      usb_wait
    mov     w0, #(1 << DWC_GRSTCTL_RXFFLSH)
    str     w0, [x10, #DWC_GRSTCTL]
    add     x0, x10, #DWC_GRSTCTL
    mov     w1, #(1 << DWC_GRSTCTL_RXFFLSH)
    mov     w2, #0
    mov     w3, #10
    bl      usb_wait
    ldp     x29, x30, [sp], #16
    ret
// usb_init: see the plan Design section. Silent skip (usb_on stays 0, reason in usb_st) when
// this is not a DWC2 device-mode core, as under QEMU raspi3b.
usb_init:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    ldr     x19, =usb_st
    mov     w0, #64
    strh    w0, [x19, #ST_BULKMPS]
    bl      usb_i_power             // USB power domain on (firmware); not fatal: the domain is
    strb    w0, [x19, #ST_PWR]          // often on already. Stage of a failure kept for /usb.
    cbz     w0, 1f
    mov     w1, w0
    adr     x0, m_usb_pwr
    bl      uart_puts
    ldrb    w0, [x19, #ST_PWR]
    bl      uart_put_dec
    adr     x0, m_crlf_u
    bl      uart_puts
1:
    ldr     x10, =DWC_BASE
    mov     w20, #2
    ldr     w0, [x10, #DWC_GSNPSID]
    lsr     w0, w0, #16
    mov     w1, #0x4F54
    cmp     w0, w1
    b.ne    90f                         // reason 2: not a Synopsys OTG core
    mov     w20, #3
    bl      usb_i_phy
    add     x0, x10, #DWC_GRSTCTL       // wait for AHB idle, soft reset, wait for completion
    ldr     w1, =(1 << DWC_GRSTCTL_AHBIDLE)
    mov     w2, w1
    mov     w3, #100
    bl      usb_wait
    cbz     w0, 90f
    ldr     w0, [x10, #DWC_GRSTCTL]
    orr     w0, w0, #(1 << DWC_GRSTCTL_CSFTRST)
    str     w0, [x10, #DWC_GRSTCTL]
    add     x0, x10, #DWC_GRSTCTL
    mov     w1, #(1 << DWC_GRSTCTL_CSFTRST)
    mov     w2, #0
    mov     w3, #100
    bl      usb_wait
    cbz     w0, 90f
    add     x0, x10, #DWC_GRSTCTL
    ldr     w1, =(1 << DWC_GRSTCTL_AHBIDLE)
    mov     w2, w1
    mov     w3, #100
    bl      usb_wait
    cbz     w0, 90f
    bl      usb_i_phy                   // the reset may have cleared the mode bits
    str     wzr, [x10, #DWC_PCGCTL]     // power/clock gate off
    mov     w0, #30
    bl      usb_delay_ms                // >= 25 ms for the mode switch
    mov     w20, #4
    ldr     w0, [x10, #DWC_GINTSTS]
    tbnz    w0, #DWC_GINT_CURMOD, 90f   // still host mode (QEMU): stay off
    mov     w20, #5
    ldr     w0, [x10, #DWC_GHWCFG4]
    tbz     w0, #DWC_GHWCFG4_DEDFIFO, 90f
    ldr     w0, [x10, #DWC_GHWCFG3]
    lsr     w0, w0, #16
    cmp     w0, #832
    b.lo    90f
    // FIFO layout (words): RX 512 at 0, EP0 32 at 512, EP1 256 at 544, EP2 32 at 800
    mov     w0, #512
    str     w0, [x10, #DWC_GRXFSIZ]
    ldr     w0, =((32 << 16) | 512)
    str     w0, [x10, #DWC_GNPTXFSIZ]
    ldr     w0, =((256 << 16) | 544)
    str     w0, [x10, #DWC_DIEPTXF1]
    ldr     w0, =((32 << 16) | 800)
    str     w0, [x10, #DWC_DIEPTXF2]
    bl      usb_i_flush
    // B-valid override (no VBUS sense on the board, decision D7). To remove: delete these 4 lines.
    ldr     w0, [x10, #DWC_GOTGCTL]
    orr     w0, w0, #((1 << DWC_GOTGCTL_BVALOEN) | (1 << DWC_GOTGCTL_BVALOVAL))
    str     w0, [x10, #DWC_GOTGCTL]
    str     wzr, [x10, #DWC_DCFG]       // high speed, address 0
    mov     w0, #(1 << DWC_DCTL_SFTDISCON)
    str     w0, [x10, #DWC_DCTL]        // stay invisible to the host until usb_connect
    str     wzr, [x10, #DWC_DIEPMSK]
    str     wzr, [x10, #DWC_DOEPMSK]
    str     wzr, [x10, #DWC_DAINTMSK]
    mvn     w0, wzr
    str     w0, [x10, #DWC_GINTSTS]
    ldr     w0, =K_GINT_MASK
    str     w0, [x10, #DWC_GINTMSK]
    mov     w0, #(1 << DWC_GAHBCFG_GLBLINTR)
    str     w0, [x10, #DWC_GAHBCFG]
    ldr     x0, =USB_IRQEN1
    mov     w1, #(1 << 9)
    str     w1, [x0]
    mov     w20, #0
    ldr     x0, =usb_on
    mov     w1, #1
    strb    w1, [x0]
    adr     x0, m_usb_ok
    bl      uart_puts
90: strb    w20, [x19, #ST_REASON]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
// usb_connect: clear SftDiscon so the host sees the device. No-op when USB is off.
usb_connect:
    ldr     x0, =usb_on
    ldrb    w0, [x0]
    cbz     w0, 1f
    ldr     x1, =DWC_BASE
    ldr     w0, [x1, #DWC_DCTL]
    bic     w0, w0, #(1 << DWC_DCTL_SFTDISCON)
    str     w0, [x1, #DWC_DCTL]
1:  ret
// ---- endpoint 0 and bulk helpers (x10 = base, x11 = usb_st; these preserve x10-x15) ----
// usb_i_ep_off(x0 = endpoint control register address). Clobbers x0-x2.
usb_i_ep_off:
    ldr     w1, [x0]
    tbz     w1, #DWC_EPCTL_EPENA, 1f
    ldr     w2, =((1 << DWC_EPCTL_EPDIS) | (1 << DWC_EPCTL_SNAK))
    str     w2, [x0]
    ret
1:  str     wzr, [x0]
    ret
// Arm EP0 OUT for 3 SETUP packets. Clobbers x0-x1.
usb_i_ep0_rearm:
    ldr     w0, =K_EP0_SETUP
    str     w0, [x10, #DWC_DOEPTSIZ0]
    ldr     w0, [x10, #DWC_DOEPCTL0]
    ldr     w1, =K_EPEN_CNAK
    orr     w0, w0, w1
    str     w0, [x10, #DWC_DOEPCTL0]
    ret
// usb_i_ep0_in(x0 = data pointer, w1 = length <= 64): one IN packet on EP0. Clobbers x0-x6.
usb_i_ep0_in:
    mov     w2, #(1 << DWC_TSIZ_PKTCNT_SHIFT)
    orr     w2, w2, w1
    str     w2, [x10, #DWC_DIEPTSIZ0]
    ldr     w2, [x10, #DWC_DIEPCTL0]
    ldr     w3, =K_EPEN_CNAK
    orr     w2, w2, w3
    str     w2, [x10, #DWC_DIEPCTL0]
    add     x4, x10, #DWC_FIFO0
    add     w5, w1, #3
    lsr     w5, w5, #2
1:  cbz     w5, 2f
    ldr     w6, [x0], #4
    str     w6, [x4]
    sub     w5, w5, #1
    b       1b
2:  ret
// Next chunk of the EP0 data stage. Clobbers x0-x6.
usb_i_ep0_next:
    stp     x29, x30, [sp, #-16]!
    ldr     w2, [x11, #ST_EP0LEN]
    mov     w1, #64
    cmp     w2, w1
    csel    w1, w2, w1, ls
    sub     w2, w2, w1
    str     w2, [x11, #ST_EP0LEN]
    ldr     x0, [x11, #ST_EP0PTR]
    add     x3, x0, x1
    str     x3, [x11, #ST_EP0PTR]
    bl      usb_i_ep0_in
    ldp     x29, x30, [sp], #16
    ret
// Zero-length IN status on EP0, state 4. Clobbers x0-x6.
usb_i_zlp:
    stp     x29, x30, [sp, #-16]!
    mov     w0, #4
    strb    w0, [x11, #ST_EP0STATE]
    mov     x0, #0
    mov     w1, #0
    bl      usb_i_ep0_in
    ldp     x29, x30, [sp], #16
    ret
// SET_CONFIGURATION: w1 = 0 or 1. Clobbers x0-x4.
usb_i_config:
    stp     x29, x30, [sp, #-16]!
    cbz     w1, 5f
    ldrh    w2, [x11, #ST_BULKMPS]
    ldr     w3, =((1 << DWC_EPCTL_USBACT) | (2 << DWC_EPCTL_EPTYPE_SHIFT) | (1 << DWC_EPCTL_TXFNUM_SHIFT) | (1 << DWC_EPCTL_SETD0PID) | (1 << DWC_EPCTL_SNAK))
    orr     w4, w2, w3
    str     w4, [x10, #(DWC_DIEPCTL0 + DWC_EP1_OFF)]
    ldr     w3, =((1 << DWC_EPCTL_USBACT) | (3 << DWC_EPCTL_EPTYPE_SHIFT) | (2 << DWC_EPCTL_TXFNUM_SHIFT) | (1 << DWC_EPCTL_SETD0PID) | (1 << DWC_EPCTL_SNAK))
    orr     w4, w3, #16
    str     w4, [x10, #(DWC_DIEPCTL0 + DWC_EP2_OFF)]
    ldr     w3, =((1 << DWC_EPCTL_USBACT) | (2 << DWC_EPCTL_EPTYPE_SHIFT) | (1 << DWC_EPCTL_SETD0PID) | (1 << DWC_EPCTL_SNAK))
    orr     w4, w2, w3
    str     w4, [x10, #(DWC_DOEPCTL0 + DWC_EP1_OFF)]
    strb    wzr, [x11, #ST_ARMED]
    strb    wzr, [x11, #ST_BUSY]
    mov     w0, #3
    strb    w0, [x11, #ST_STATE]
    ldp     x29, x30, [sp], #16
    ret
5:  add     x0, x10, #(DWC_DIEPCTL0 + DWC_EP1_OFF)
    bl      usb_i_ep_off
    add     x0, x10, #(DWC_DIEPCTL0 + DWC_EP2_OFF)
    bl      usb_i_ep_off
    add     x0, x10, #(DWC_DOEPCTL0 + DWC_EP1_OFF)
    bl      usb_i_ep_off
    mov     w0, #2
    strb    w0, [x11, #ST_STATE]
    ldp     x29, x30, [sp], #16
    ret
// A complete SETUP packet is in ST_SETUPB. Clobbers x0-x9.
usb_i_setup:
    stp     x29, x30, [sp, #-16]!
    ldr     w0, [x11, #ST_C_SETUP]
    add     w0, w0, #1
    str     w0, [x11, #ST_C_SETUP]
    bl      usb_i_ep0_rearm
    strb    wzr, [x11, #ST_EP0STATE]
    add     x0, x11, #ST_SETUPB
    bl      usb_ctrl_request            // x0 data pointer, x1 length, w2 action
    cmp     w2, #1                      // USB_A_DATA_IN
    b.eq    11f
    cmp     w2, #2                      // USB_A_STATUS
    b.eq    12f
    cmp     w2, #3                      // USB_A_OUT
    b.eq    13f
    cmp     w2, #4                      // USB_A_ADDR
    b.eq    14f
    cmp     w2, #5                      // USB_A_CONFIG
    b.eq    15f
    // stall
    ldr     w0, [x10, #DWC_DIEPCTL0]
    orr     w0, w0, #(1 << DWC_EPCTL_STALL)
    str     w0, [x10, #DWC_DIEPCTL0]
    ldr     w0, [x10, #DWC_DOEPCTL0]
    orr     w0, w0, #(1 << DWC_EPCTL_STALL)
    str     w0, [x10, #DWC_DOEPCTL0]
    b       19f
11: str     x0, [x11, #ST_EP0PTR]
    str     w1, [x11, #ST_EP0LEN]
    mov     w0, #1
    strb    w0, [x11, #ST_EP0STATE]
    bl      usb_i_ep0_next
    b       19f
12: bl      usb_i_zlp
    b       19f
13: str     x0, [x11, #ST_OUTPTR]
    str     w1, [x11, #ST_OUTLEN]
    mov     w0, #3
    strb    w0, [x11, #ST_EP0STATE]
    ldr     w0, =((3 << DWC_DOEPTSIZ_SUPCNT_SHIFT) | (1 << DWC_TSIZ_PKTCNT_SHIFT))
    orr     w0, w0, w1
    str     w0, [x10, #DWC_DOEPTSIZ0]
    ldr     w0, [x10, #DWC_DOEPCTL0]
    ldr     w2, =K_EPEN_CNAK
    orr     w0, w0, w2
    str     w0, [x10, #DWC_DOEPCTL0]
    b       19f
14: ldr     w0, [x10, #DWC_DCFG]
    bic     w0, w0, #0x7F0
    orr     w0, w0, w1, lsl #4
    str     w0, [x10, #DWC_DCFG]
    strb    w1, [x11, #ST_ADDR]
    ldrb    w0, [x11, #ST_STATE]
    cmp     w0, #3
    b.hs    16f
    mov     w0, #2
    strb    w0, [x11, #ST_STATE]
16: bl      usb_i_zlp
    b       19f
15: bl      usb_i_config
    bl      usb_i_zlp
19: ldp     x29, x30, [sp], #16
    ret
// Receive FIFO payload: w1 = endpoint, w2 = byte count. EP0 data goes to ST_OUTPTR, EP1 to
// the RX ring. Clobbers x0-x9, x12, x14, x15.
usb_i_rxdata:
    stp     x29, x30, [sp, #-16]!
    cbz     w2, 9f
    add     x9, x10, #DWC_FIFO0
    mov     w12, w2
    mov     w8, w1
1:  ldr     w14, [x9]
    mov     w15, #4
2:  and     w1, w14, #0xFF
    lsr     w14, w14, #8
    cbnz    w8, 4f
    ldr     w3, [x11, #ST_OUTLEN]
    cbz     w3, 5f
    ldr     x4, [x11, #ST_OUTPTR]
    strb    w1, [x4], #1
    str     x4, [x11, #ST_OUTPTR]
    sub     w3, w3, #1
    str     w3, [x11, #ST_OUTLEN]
    b       5f
4:  ldr     x0, =usb_rxring
    mov     w2, #1
    bl      usb_ring_put
    ldr     w0, [x11, #ST_C_OUT]
    add     w0, w0, #1
    str     w0, [x11, #ST_C_OUT]
5:  sub     w12, w12, #1
    cbz     w12, 9f
    subs    w15, w15, #1
    b.ne    2b
    b       1b
9:  ldp     x29, x30, [sp], #16
    ret
// Bus reset: everything restarts from scratch (also the unplug/replug recovery).
usb_i_reset:
    stp     x29, x30, [sp, #-16]!
    mov     w0, #(1 << DWC_GINT_USBRST)
    str     w0, [x10, #DWC_GINTSTS]
    ldr     w0, [x10, #DWC_DOEPCTL0]
    orr     w0, w0, #(1 << DWC_EPCTL_SNAK)
    str     w0, [x10, #DWC_DOEPCTL0]
    ldr     w0, [x10, #DWC_DCFG]
    bic     w0, w0, #0x7F0
    str     w0, [x10, #DWC_DCFG]
    bl      usb_i_flush
    ldr     w0, =((1 << 0) | (1 << 1) | (1 << 2) | (1 << 16) | (1 << 17))
    str     w0, [x10, #DWC_DAINTMSK]
    mov     w0, #1                      // XferCompl
    str     w0, [x10, #DWC_DIEPMSK]
    mov     w0, #((1 << 0) | (1 << 3))  // XferCompl, SetUp
    str     w0, [x10, #DWC_DOEPMSK]
    add     x0, x10, #(DWC_DIEPCTL0 + DWC_EP1_OFF)
    bl      usb_i_ep_off
    add     x0, x10, #(DWC_DIEPCTL0 + DWC_EP2_OFF)
    bl      usb_i_ep_off
    add     x0, x10, #(DWC_DOEPCTL0 + DWC_EP1_OFF)
    bl      usb_i_ep_off
    bl      usb_ctrl_reset
    ldr     x0, =usb_txstall
    strb    wzr, [x0]
    strb    wzr, [x11, #ST_ADDR]
    strb    wzr, [x11, #ST_BUSY]
    strb    wzr, [x11, #ST_ARMED]
    strb    wzr, [x11, #ST_EP0STATE]
    mov     w0, #1
    strb    w0, [x11, #ST_STATE]
    ldr     w0, [x11, #ST_C_RESET]
    add     w0, w0, #1
    str     w0, [x11, #ST_C_RESET]
    bl      usb_i_ep0_rearm
    ldp     x29, x30, [sp], #16
    ret
// Enumeration done: read the speed, patch the descriptors, TRDT 9 (as Circle does).
usb_i_enum:
    stp     x29, x30, [sp, #-16]!
    mov     w0, #(1 << DWC_GINT_ENUMDONE)
    str     w0, [x10, #DWC_GINTSTS]
    ldr     w0, [x10, #DWC_DSTS]
    ubfx    w0, w0, #1, #2
    cmp     w0, #0
    cset    w0, eq                      // 1 = high speed
    strb    w0, [x11, #ST_SPEED]
    mov     w1, #512
    mov     w2, #64
    cmp     w0, #0
    csel    w1, w1, w2, ne
    strh    w1, [x11, #ST_BULKMPS]
    bl      usb_desc_set_speed
    ldr     w0, [x10, #DWC_GUSBCFG]
    ldr     w1, =(0xF << DWC_GUSBCFG_TRDT_SHIFT)
    bic     w0, w0, w1
    ldr     w1, =(9 << DWC_GUSBCFG_TRDT_SHIFT)
    orr     w0, w0, w1
    str     w0, [x10, #DWC_GUSBCFG]
    ldp     x29, x30, [sp], #16
    ret
// Pop receive FIFO status entries (bounded).
usb_i_rx:
    stp     x29, x30, [sp, #-32]!
    mov     w0, #64
    str     w0, [sp, #16]
1:  ldr     w0, [x10, #DWC_GINTSTS]
    tbz     w0, #DWC_GINT_RXFLVL, 9f
    ldr     w0, [sp, #16]
    subs    w0, w0, #1
    str     w0, [sp, #16]
    b.eq    9f
    ldr     w0, [x10, #DWC_GRXSTSP]
    and     w1, w0, #0xF
    ubfx    w2, w0, #DWC_RXSTS_BCNT_SHIFT, #11
    ubfx    w3, w0, #DWC_RXSTS_PKTSTS_SHIFT, #4
    cmp     w3, #6                      // SETUP data
    b.eq    6f
    cmp     w3, #4                      // SETUP complete
    b.eq    4f
    cmp     w3, #2                      // OUT data
    b.ne    1b
    bl      usb_i_rxdata
    b       1b
6:  add     x9, x10, #DWC_FIFO0
    ldr     w4, [x9]
    ldr     w5, [x9]
    str     w4, [x11, #ST_SETUPB]
    str     w5, [x11, #(ST_SETUPB + 4)]
    b       1b
4:  bl      usb_i_setup
    b       1b
9:  ldp     x29, x30, [sp], #32
    ret
// OUT endpoint interrupts.
usb_i_oep:
    stp     x29, x30, [sp, #-16]!
    ldr     w12, [x10, #DWC_DAINT]
    tbz     w12, #16, 5f
    ldr     w1, [x10, #DWC_DOEPINT0]
    str     w1, [x10, #DWC_DOEPINT0]
    tbnz    w1, #3, 5f                  // SetUp: handled from the RX FIFO entry
    tbz     w1, #0, 5f
    ldrb    w2, [x11, #ST_EP0STATE]
    cmp     w2, #2
    b.ne    3f
    strb    wzr, [x11, #ST_EP0STATE]    // status OUT arrived
    bl      usb_i_ep0_rearm
    b       5f
3:  cmp     w2, #3
    b.ne    5f
    bl      usb_i_zlp                   // OUT data stage complete: status IN
5:  tbz     w12, #17, 9f
    ldr     w1, [x10, #(DWC_DOEPINT0 + DWC_EP1_OFF)]
    str     w1, [x10, #(DWC_DOEPINT0 + DWC_EP1_OFF)]
    tbz     w1, #0, 9f
    strb    wzr, [x11, #ST_ARMED]
9:  ldp     x29, x30, [sp], #16
    ret
// IN endpoint interrupts.
usb_i_iep:
    stp     x29, x30, [sp, #-16]!
    ldr     w12, [x10, #DWC_DAINT]
    tbz     w12, #0, 5f
    ldr     w1, [x10, #DWC_DIEPINT0]
    str     w1, [x10, #DWC_DIEPINT0]
    tbz     w1, #0, 5f
    ldrb    w2, [x11, #ST_EP0STATE]
    cmp     w2, #1
    b.eq    2f
    cmp     w2, #4
    b.ne    5f
    strb    wzr, [x11, #ST_EP0STATE]    // status IN done
    bl      usb_i_ep0_rearm
    b       5f
2:  ldr     w3, [x11, #ST_EP0LEN]
    cbz     w3, 3f
    bl      usb_i_ep0_next
    b       5f
3:  mov     w0, #2                      // data sent, wait for the status OUT
    strb    w0, [x11, #ST_EP0STATE]
5:  tbz     w12, #1, 6f
    ldr     w1, [x10, #(DWC_DIEPINT0 + DWC_EP1_OFF)]
    str     w1, [x10, #(DWC_DIEPINT0 + DWC_EP1_OFF)]
    tbz     w1, #0, 6f
    strb    wzr, [x11, #ST_BUSY]
    ldr     x0, =usb_txstall
    strb    wzr, [x0]
6:  tbz     w12, #2, 9f
    ldr     w1, [x10, #(DWC_DIEPINT0 + DWC_EP2_OFF)]
    str     w1, [x10, #(DWC_DIEPINT0 + DWC_EP2_OFF)]
9:  ldp     x29, x30, [sp], #16
    ret
// usb_service: handle every pending, unmasked USB cause (bounded). Preserves all registers.
usb_service:
    stp     x29, x30, [sp, #-144]!
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    stp     x4, x5, [sp, #48]
    stp     x6, x7, [sp, #64]
    stp     x8, x9, [sp, #80]
    stp     x10, x11, [sp, #96]
    stp     x12, x13, [sp, #112]
    stp     x14, x15, [sp, #128]
    ldr     x11, =usb_st
    ldr     x0, =usb_on
    ldrb    w0, [x0]
    cbz     w0, 9f
    ldr     x10, =DWC_BASE
    mov     w13, #16
1:  ldr     w0, [x10, #DWC_GINTSTS]
    ldr     w1, [x10, #DWC_GINTMSK]
    and     w0, w0, w1
    cbz     w0, 8f
    subs    w13, w13, #1
    b.eq    8f
    tbnz    w0, #DWC_GINT_USBRST, 21f
    tbnz    w0, #DWC_GINT_ENUMDONE, 22f
    tbnz    w0, #DWC_GINT_RXFLVL, 23f
    tbnz    w0, #DWC_GINT_OEPINT, 24f
    tbnz    w0, #DWC_GINT_IEPINT, 25f
    tbnz    w0, #DWC_GINT_USBSUSP, 26f
    tbnz    w0, #DWC_GINT_WKUP, 27f
    str     w0, [x10, #DWC_GINTSTS]
    b       1b
21: bl      usb_i_reset
    b       1b
22: bl      usb_i_enum
    b       1b
23: bl      usb_i_rx
    b       1b
24: bl      usb_i_oep
    b       1b
25: bl      usb_i_iep
    b       1b
26: mov     w0, #(1 << DWC_GINT_USBSUSP)
    str     w0, [x10, #DWC_GINTSTS]
    ldrb    w0, [x11, #ST_STATE]
    cbz     w0, 1b
    mov     w0, #4
    strb    w0, [x11, #ST_STATE]
    b       1b
27: ldr     w0, =(1 << DWC_GINT_WKUP)
    str     w0, [x10, #DWC_GINTSTS]
    ldrb    w0, [x11, #ST_STATE]
    cmp     w0, #4
    b.ne    1b
    mov     w0, #1                      // back to the state the host left us in
    ldr     x1, =usb_cfgval
    ldrb    w1, [x1]
    cbz     w1, 28f
    mov     w0, #3
    b       29f
28: ldrb    w1, [x11, #ST_ADDR]
    cbz     w1, 29f
    mov     w0, #2
29: strb    w0, [x11, #ST_STATE]
    b       1b
8:  bl      usb_kick
    bl      usb_rx_arm
9:  ldp     x0, x1, [sp, #16]
    ldp     x2, x3, [sp, #32]
    ldp     x4, x5, [sp, #48]
    ldp     x6, x7, [sp, #64]
    ldp     x8, x9, [sp, #80]
    ldp     x10, x11, [sp, #96]
    ldp     x12, x13, [sp, #112]
    ldp     x14, x15, [sp, #128]
    ldp     x29, x30, [sp], #144
    ret
// ---- bulk endpoints ------------------------------------------------------------------
// usb_kick: start one EP1 IN packet from the TX ring when allowed. Clobbers x0-x9.
usb_kick:
    ldr     x9, =usb_st
    ldrb    w0, [x9, #ST_STATE]
    cmp     w0, #3
    b.ne    9f
    ldr     x0, =usb_dtr
    ldrb    w0, [x0]
    cbz     w0, 9f
    ldrb    w0, [x9, #ST_BUSY]
    cbnz    w0, 9f
    ldr     x3, =usb_txring
    ldp     w4, w5, [x3]
    sub     w0, w4, w5
    cbz     w0, 9f
    ldrh    w1, [x9, #ST_BULKMPS]
    cmp     w0, w1
    csel    w7, w0, w1, ls              // n = min(count, MPS)
    ldr     x8, =DWC_BASE
    mov     w2, #1
    strb    w2, [x9, #ST_BUSY]
    mov     w2, #(1 << DWC_TSIZ_PKTCNT_SHIFT)
    orr     w2, w2, w7
    str     w2, [x8, #(DWC_DIEPTSIZ0 + DWC_EP1_OFF)]
    ldr     w2, [x8, #(DWC_DIEPCTL0 + DWC_EP1_OFF)]
    ldr     w1, =K_EPEN_CNAK
    orr     w2, w2, w1
    str     w2, [x8, #(DWC_DIEPCTL0 + DWC_EP1_OFF)]
    ldr     w2, [x9, #ST_C_IN]
    add     w2, w2, w7
    str     w2, [x9, #ST_C_IN]
    ldr     w4, [x3, #4]                // tail
    ldr     w5, [x3, #8]                // mask
    ldr     x6, [x3, #16]               // buffer
    add     x1, x8, #(DWC_FIFO0 + 0x1000)
10: cbz     w7, 20f
    mov     w2, #0
    mov     w0, #0
11: and     w9, w4, w5
    ldrb    w9, [x6, x9]
    lsl     w9, w9, w0
    orr     w2, w2, w9
    add     w4, w4, #1
    sub     w7, w7, #1
    add     w0, w0, #8
    cbz     w7, 12f
    cmp     w0, #32
    b.ne    11b
12: str     w2, [x1]
    b       10b
20: str     w4, [x3, #4]
9:  ret
// usb_rx_arm: arm EP1 OUT for one packet when the RX ring has >= 512 free bytes.
// Clobbers x0-x9.
usb_rx_arm:
    stp     x29, x30, [sp, #-16]!
    ldr     x9, =usb_st
    ldrb    w0, [x9, #ST_STATE]
    cmp     w0, #3
    b.ne    9f
    ldrb    w0, [x9, #ST_ARMED]
    cbnz    w0, 9f
    ldr     x0, =usb_rxring
    bl      usb_ring_free
    cmp     w0, #512
    b.lo    9f
    ldr     x8, =DWC_BASE
    ldrh    w1, [x9, #ST_BULKMPS]
    mov     w2, #(1 << DWC_TSIZ_PKTCNT_SHIFT)
    orr     w2, w2, w1
    str     w2, [x8, #(DWC_DOEPTSIZ0 + DWC_EP1_OFF)]
    ldr     w2, [x8, #(DWC_DOEPCTL0 + DWC_EP1_OFF)]
    ldr     w3, =K_EPEN_CNAK
    orr     w2, w2, w3
    str     w2, [x8, #(DWC_DOEPCTL0 + DWC_EP1_OFF)]
    mov     w0, #1
    strb    w0, [x9, #ST_ARMED]
9:  ldp     x29, x30, [sp], #16
    ret
// usb_txbyte(w0 = byte): append to the TX ring with the TX policy. No kick. Clobbers x0-x9.
// Overwrite-oldest while the host has not asserted DTR or TX is stalled; with DTR set and the
// ring full, service USB for at most 10 ms, then refuse the byte and set usb_txstall.
usb_txbyte:
    stp     x29, x30, [sp, #-32]!
    str     w0, [sp, #16]
    ldr     x9, =usb_st
    ldrb    w1, [x9, #ST_STATE]
    cmp     w1, #3
    b.ne    5f
    ldr     x1, =usb_dtr
    ldrb    w1, [x1]
    cbz     w1, 5f
    ldr     x1, =usb_txstall
    ldrb    w1, [x1]
    cbnz    w1, 5f
    ldr     x0, =usb_txring
    bl      usb_ring_free
    cbnz    w0, 6f
    mrs     x0, cntfrq_el0
    mov     x1, #100
    udiv    x0, x0, x1                  // 10 ms of ticks
    mrs     x1, cntvct_el0
    add     x1, x1, x0
    str     x1, [sp, #24]
2:  bl      usb_service
    bl      usb_kick
    ldr     x0, =usb_txring
    bl      usb_ring_free
    cbnz    w0, 6f
    mrs     x1, cntvct_el0
    ldr     x2, [sp, #24]
    cmp     x1, x2
    b.lo    2b
    ldr     x1, =usb_txstall
    mov     w2, #1
    strb    w2, [x1]
    b       6f
5:  mov     w2, #0
    b       7f
6:  mov     w2, #1
7:  ldr     x0, =usb_txring
    ldr     w1, [sp, #16]
    bl      usb_ring_put
    ldp     x29, x30, [sp], #32
    ret
// ---- console hooks (called from boot.S; all preserve every register but the result) ----
.macro HOOK_ENTER
    stp     x29, x30, [sp, #-144]!
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    stp     x4, x5, [sp, #48]
    stp     x6, x7, [sp, #64]
    stp     x8, x9, [sp, #80]
    stp     x10, x11, [sp, #96]
    stp     x12, x13, [sp, #112]
    stp     x14, x15, [sp, #128]
.endm
.macro HOOK_LEAVE
    ldp     x0, x1, [sp, #16]
    ldp     x2, x3, [sp, #32]
    ldp     x4, x5, [sp, #48]
    ldp     x6, x7, [sp, #64]
    ldp     x8, x9, [sp, #80]
    ldp     x10, x11, [sp, #96]
    ldp     x12, x13, [sp, #112]
    ldp     x14, x15, [sp, #128]
    ldp     x29, x30, [sp], #144
    ret
.endm
// usb_h_puts(x0 = NUL-terminated string)
usb_h_puts:
    HOOK_ENTER
    mrs     x1, mpidr_el1
    tst     x1, #3
    b.ne    9f
    mov     x10, x0
1:  ldrb    w0, [x10], #1
    cbz     w0, 2f
    bl      usb_txbyte
    b       1b
2:  bl      usb_kick
9:  HOOK_LEAVE
// usb_h_putc(w0 = byte)
usb_h_putc:
    HOOK_ENTER
    mrs     x1, mpidr_el1
    tst     x1, #3
    b.ne    9f
    bl      usb_txbyte
    bl      usb_kick
9:  HOOK_LEAVE
// usb_h_text(w0 = byte): '\n' becomes "\r\n" like the PL011 path
usb_h_text:
    HOOK_ENTER
    mrs     x1, mpidr_el1
    tst     x1, #3
    b.ne    9f
    mov     w10, w0
    cmp     w0, #'\n'
    b.ne    1f
    mov     w0, #'\r'
    bl      usb_txbyte
    mov     w0, w10
1:  bl      usb_txbyte
    bl      usb_kick
9:  HOOK_LEAVE
// usb_h_poll -> w0 = next byte from the RX ring (after servicing USB when it is empty), or -1
usb_h_poll:
    HOOK_ENTER
    mov     w10, #-1
    mrs     x1, mpidr_el1
    tst     x1, #3
    b.ne    9f
    ldr     x0, =usb_rxring
    bl      usb_ring_get
    cmn     w0, #1
    b.ne    1f
    bl      usb_service
    ldr     x0, =usb_rxring
    bl      usb_ring_get
1:  mov     w10, w0
    bl      usb_rx_arm
9:  mov     w0, w10
    str     x0, [sp, #16]
    HOOK_LEAVE
// ---- /usb ----------------------------------------------------------------------------
// usb_pr(x0 = label, w1 = value): label then 8 hex digits. Clobbers x0-x6.
usb_pr:
    stp     x29, x30, [sp, #-32]!
    str     x19, [sp, #16]
    mov     w19, w1
    bl      uart_puts
    mov     w0, w19
    bl      uart_put_hex32
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
.macro PR label, reg
    adr     x0, \label
    mov     w1, \reg
    bl      usb_pr
.endm
cli_usb:
    cbnz    x1, 9f
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    ldr     x19, =usb_st
    ldr     x20, =DWC_BASE
    ldr     x0, =usb_on
    ldrb    w0, [x0]
    cbnz    w0, 1f
    adr     x0, m_u_pwr
    bl      uart_puts
    ldrb    w0, [x19, #ST_PWR]
    bl      uart_put_dec
    adr     x0, m_crlf_u
    bl      uart_puts
    adr     x0, m_u_off
    bl      uart_puts
    ldrb    w0, [x19, #ST_REASON]
    cmp     w0, #6
    csel    w0, w0, wzr, ls
    adr     x1, usb_reason_tab
    ldr     x0, [x1, x0, lsl #3]
    bl      uart_puts
    b       8f
1:  adr     x0, m_u_on
    bl      uart_puts
    ldrb    w2, [x19, #ST_STATE]
    PR      m_u_state, w2
    ldr     x2, =usb_cfgval
    ldrb    w2, [x2]
    PR      m_u_cfg, w2
    ldrb    w2, [x19, #ST_ADDR]
    PR      m_u_addr, w2
    ldr     x2, =usb_dtr
    ldrb    w2, [x2]
    PR      m_u_dtr, w2
    ldr     x2, =usb_txstall
    ldrb    w2, [x2]
    PR      m_u_stall, w2
    ldrb    w2, [x19, #ST_SPEED]
    PR      m_u_hs, w2
    adr     x0, m_crlf_u
    bl      uart_puts
    ldr     w2, [x20, #DWC_GINTSTS]
    PR      m_u_gint, w2
    ldr     w2, [x20, #DWC_DSTS]
    PR      m_u_dsts, w2
    ldr     w2, [x20, #DWC_GOTGCTL]
    PR      m_u_otg, w2
    ldr     w2, [x20, #DWC_DCFG]
    PR      m_u_dcfg, w2
    ldr     w2, [x20, #DWC_DCTL]
    PR      m_u_dctl, w2
    adr     x0, m_crlf_u
    bl      uart_puts
    ldr     w2, [x19, #ST_C_RESET]
    PR      m_u_rst, w2
    ldr     w2, [x19, #ST_C_SETUP]
    PR      m_u_setup, w2
    ldr     w2, [x19, #ST_C_IN]
    PR      m_u_in, w2
    ldr     w2, [x19, #ST_C_OUT]
    PR      m_u_out, w2
    ldr     x2, =usb_txring
    ldr     w2, [x2, #12]
    PR      m_u_txlost, w2
    ldr     x2, =usb_rxring
    ldr     w2, [x2, #12]
    PR      m_u_rxlost, w2
    adr     x0, m_crlf_u
    bl      uart_puts
    ldr     w2, [x19, #ST_SETUPB]
    PR      m_u_last, w2
    ldr     w2, [x19, #(ST_SETUPB + 4)]
    PR      m_u_last2, w2
    adr     x0, m_crlf_u
    bl      uart_puts
8:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    mov     w0, #1
    ret
9:  mov     w0, #0
    ret
.section .rodata
.balign 8
usb_mbox_tmpl:  .word 32, 0, 0x00028001, 8, 0, 3, 3, 0     // set power state: device 3 (USB), ON|WAIT
.balign 8
usb_reason_tab: .quad r_0, r_1, r_2, r_3, r_4, r_5, r_6
r_0: .asciz "usb: ok\r\n"
r_1: .asciz "mailbox power-on did not answer (old code)\r\n"
r_2: .asciz "not a Synopsys DWC2 core\r\n"
r_3: .asciz "core reset timed out\r\n"
r_4: .asciz "core did not enter device mode (QEMU raspi3b is host only)\r\n"
r_5: .asciz "no dedicated TX FIFOs or FIFO RAM too small\r\n"
r_6: .asciz "usb_init did not run\r\n"
m_usb_ok:   .asciz "USB: device mode ok, waiting for host\r\n"
m_usb_pwr:  .asciz "USB: mailbox power-on failed (stage 1 full, 2 no answer, 3 other mail, 4 bad code, 5 still off), going on: "
m_u_off:    .asciz "usb: off, reason: "
m_u_on:     .asciz "usb: on  "
m_u_state:  .asciz "state=0x"
m_u_cfg:    .asciz " cfg=0x"
m_u_addr:   .asciz " addr=0x"
m_u_dtr:    .asciz " dtr=0x"
m_u_stall:  .asciz " stall=0x"
m_u_hs:     .asciz " hs=0x"
m_u_gint:   .asciz "gintsts=0x"
m_u_dsts:   .asciz " dsts=0x"
m_u_otg:    .asciz " gotgctl=0x"
m_u_dcfg:   .asciz " dcfg=0x"
m_u_dctl:   .asciz " dctl=0x"
m_u_rst:    .asciz "resets=0x"
m_u_setup:  .asciz " setups=0x"
m_u_in:     .asciz " in=0x"
m_u_out:    .asciz " out=0x"
m_u_txlost: .asciz " txlost=0x"
m_u_rxlost: .asciz " rxlost=0x"
m_u_last:   .asciz "last setup=0x"
m_u_last2:  .asciz " 0x"
m_crlf_u:   .asciz "\r\n"
m_u_pwr:    .asciz "usb: power-on stage "
.section .data
usb_on:     .byte 0
.section .bss
.balign 64
usb_mbox:   .skip 64
.balign 8
usb_st:     .skip 64
#endif
