// USB CDC-ACM console, hardware independent half (FEAT-001): descriptors, the control
// request decision function and the TX/RX ring buffers. No register access here, so
// everything is covered by the QEMU self-test (usbtests.S) and tools/usb_desc_check.py.
// The DWC2 driver (FEAT-002) calls usb_ctrl_request for every SETUP packet and acts on
// the returned action code.
//
// Descriptor layout is written from the USB 2.0 and CDC 1.2 specifications, see
// docs/usb-gadget-findings.md. VID:PID 1209:0001 is the pid.codes test PID (development).
//
// -DUSB_MUTATE=1 makes wTotalLength 74, =2 makes the union slave interface 2. The
// self-test and the host checker must then fail.

#ifndef USB_MUTATE
#define USB_MUTATE 0
#endif
#if USB_MUTATE == 1
#define CFG_TOTAL 74
#else
#define CFG_TOTAL 75
#endif
#if USB_MUTATE == 2
#define UNION_SLAVE 2
#else
#define UNION_SLAVE 1
#endif

// usb_ctrl_request action codes (w2)
.equ USB_A_STALL,   0           // STALL EP0
.equ USB_A_DATA_IN, 1           // send x1 bytes from x0 in the data stage, then status OUT
.equ USB_A_STATUS,  2           // no data stage: ZLP IN status
.equ USB_A_OUT,     3           // OUT data stage of x1 bytes into x0, then ZLP IN status
.equ USB_A_ADDR,    4           // set device address x1, then ZLP IN status
.equ USB_A_CONFIG,  5           // configuration x1 (0 or 1) selected, then ZLP IN status

.global usb_dev_desc, usb_cfg_ram, usb_osc_ram, usb_qual_desc, usb_str0, usb_str1
.global usb_str2, usb_str3, usb_str_tab, usb_desc_set_speed
.global usb_ctrl_request, usb_ctrl_reset, usb_dtr, usb_txstall, usb_cfgval, usb_linecoding
.global usb_txring, usb_rxring, usb_ring_put, usb_ring_get, usb_ring_free, usb_ring_count
.global usb_ring_reset

.section .rodata
.balign 4
usb_dev_desc:
    .byte 18, 1                 // bLength, DEVICE
    .hword 0x0200               // bcdUSB
    .byte 0xEF, 0x02, 0x01      // class miscellaneous, subclass common, protocol IAD
    .byte 64                    // bMaxPacketSize0
    .hword 0x1209, 0x0001       // idVendor, idProduct
    .hword 0x0100               // bcdDevice
    .byte 1, 2, 3               // iManufacturer, iProduct, iSerialNumber
    .byte 1                     // bNumConfigurations
usb_dev_desc_end:

usb_qual_desc:
    .byte 10, 6                 // bLength, DEVICE_QUALIFIER
    .hword 0x0200
    .byte 0xEF, 0x02, 0x01
    .byte 64                    // bMaxPacketSize0
    .byte 1                     // bNumConfigurations
    .byte 0                     // bReserved

// String descriptors (UTF-16LE). USTR emits bLength, type 3, then each ASCII code as a
// 16-bit character. The text is given in a comment next to each use.
.macro USTR label, codes:vararg
\label:
    .byte (\label\()_end - \label), 3
    .irp ch, \codes
    .byte \ch, 0
    .endr
\label\()_end:
.endm
.balign 2
usb_str0:
    .byte 4, 3
    .hword 0x0409               // English (US)
// "baremetal-pi-ternary-llm"
USTR usb_str1, 98,97,114,101,109,101,116,97,108,45,112,105,45,116,101,114,110,97,114,121,45,108,108,109
// "Pi Zero 2 W ternary LLM console"
USTR usb_str2, 80,105,32,90,101,114,111,32,50,32,87,32,116,101,114,110,97,114,121,32,76,76,77,32,99,111,110,115,111,108,101
// "ZERO2W01"
USTR usb_str3, 90,69,82,79,50,87,48,49
.balign 8
usb_str_tab: .quad usb_str0, usb_str1, usb_str2, usb_str3
usb_zero2:   .hword 0           // GET_STATUS reply and GET_INTERFACE reply

// Configuration 1, 75 bytes: IAD, control interface 0 (CDC header, call management,
// ACM, union, notification EP 0x82), data interface 1 (bulk OUT 0x01, bulk IN 0x81).
// The copy in .data is the one the driver sends: wMaxPacketSize of both bulk endpoints
// is patched by usb_desc_set_speed (512 high speed, 64 full speed). usb_osc_ram is the
// other-speed configuration (type 7) with the opposite bulk size.
.macro CFGDESC type, bulkmps
    .byte 9, \type
    .hword CFG_TOTAL
    .byte 2, 1, 0, 0xC0, 50     // 2 interfaces, config 1, no string, self powered, 100 mA
    // Interface association: interfaces 0..1, class communications / ACM
    .byte 8, 0x0B, 0, 2, 0x02, 0x02, 0x00, 0
    // Interface 0: communications, ACM, one endpoint
    .byte 9, 4, 0, 0, 1, 0x02, 0x02, 0x00, 0
    .byte 5, 0x24, 0x00         // CDC header
    .hword 0x0110
    .byte 5, 0x24, 0x01, 0x00, 1    // call management: none, data interface 1
    .byte 4, 0x24, 0x02, 0x02       // ACM: line coding and control line state
    .byte 5, 0x24, 0x06, 0, UNION_SLAVE // union: master 0, slave
    .byte 7, 5, 0x82, 0x03          // EP2 IN, interrupt
    .hword 16
    .byte 16
    // Interface 1: CDC data, two bulk endpoints
    .byte 9, 4, 1, 0, 2, 0x0A, 0x00, 0x00, 0
    .byte 7, 5, 0x01, 0x02          // EP1 OUT, bulk
    .hword \bulkmps
    .byte 0
    .byte 7, 5, 0x81, 0x02          // EP1 IN, bulk
    .hword \bulkmps
    .byte 0
.endm

.section .data
.balign 4
usb_cfg_ram:
    CFGDESC 2, 512
usb_osc_ram:
    CFGDESC 7, 64

// Line coding (dwDTERate LE32, bCharFormat, bParityType, bDataBits): 115200 8N1.
usb_linecoding: .byte 0x00, 0xC2, 0x01, 0x00, 0, 0, 8
usb_dtr:        .byte 0
usb_txstall:    .byte 0         // set by the driver, cleared on DTR rising edge or IN done
usb_cfgval:     .byte 0

// Ring: head (free running), tail, mask, bytes lost to overwrite/drops, buffer pointer.
.balign 8
usb_txring: .word 0, 0, 16383, 0
            .quad usb_txbuf
usb_rxring: .word 0, 0, 2047, 0
            .quad usb_rxbuf

.section .bss
.balign 16
usb_txbuf: .skip 16384
usb_rxbuf: .skip 2048

.section .text
// usb_desc_set_speed(w0 = 1 high speed, 0 full speed). Patches wMaxPacketSize of the bulk
// endpoints (offsets 65 and 72) in the active configuration and the opposite size in the
// other-speed configuration. Clobbers x1-x6.
usb_desc_set_speed:
    ldr     x1, =usb_cfg_ram
    ldr     x2, =usb_osc_ram
    mov     w3, #512
    mov     w4, #64
    cmp     w0, #0
    csel    w5, w3, w4, ne          // active size
    csel    w6, w4, w3, ne          // other-speed size
    strh    w5, [x1, #65]
    strh    w5, [x1, #72]
    strh    w6, [x2, #65]
    strh    w6, [x2, #72]
    ret

// usb_ctrl_reset(): bus reset state: configuration 0, DTR 0, default line coding.
// Clobbers x0-x2.
usb_ctrl_reset:
    ldr     x0, =usb_cfgval
    strb    wzr, [x0]
    ldr     x0, =usb_dtr
    strb    wzr, [x0]
    ldr     x0, =usb_linecoding
    mov     w1, #0xC200
    movk    w1, #1, lsl #16
    str     w1, [x0]
    strb    wzr, [x0, #4]
    strb    wzr, [x0, #5]
    mov     w1, #8
    strb    w1, [x0, #6]
    ret

// Branch to .Lstall unless w6 holds a valid endpoint address (0x00, 0x80, 0x01, 0x81, 0x82).
.macro EPCHECK
    cmp     w6, #0x00
    b.eq    98f
    cmp     w6, #0x80
    b.eq    98f
    cmp     w6, #0x01
    b.eq    98f
    cmp     w6, #0x81
    b.eq    98f
    cmp     w6, #0x82
    b.ne    .Lstall
98:
.endm

// usb_ctrl_request(x0 = pointer to the 8-byte SETUP packet)
//   -> x0 = data pointer (or 0), x1 = length (clipped to wLength), w2 = action
// Decides what to do with a control request. Side effects limited to the protocol state
// kept here: usb_cfgval (SET_CONFIGURATION), usb_dtr and usb_txstall (SET_CONTROL_LINE_STATE).
// Clobbers x3-x9.
usb_ctrl_request:
    ldrb    w3, [x0]                // bmRequestType
    ldrb    w4, [x0, #1]            // bRequest
    ldrh    w5, [x0, #2]            // wValue
    ldrh    w6, [x0, #4]            // wIndex
    ldrh    w7, [x0, #6]            // wLength
    cmp     w3, #0x80
    b.eq    10f
    cmp     w3, #0x81
    b.eq    20f
    cmp     w3, #0x82
    b.eq    30f
    cmp     w3, #0x00
    b.eq    40f
    cmp     w3, #0x01
    b.eq    50f
    cmp     w3, #0x02
    b.eq    60f
    cmp     w3, #0x21
    b.eq    70f
    cmp     w3, #0xA1
    b.eq    80f
    b       .Lstall

// Standard, device to host, recipient device
10: cmp     w4, #6                  // GET_DESCRIPTOR
    b.eq    11f
    cmp     w4, #8                  // GET_CONFIGURATION
    b.eq    12f
    cbnz    w4, .Lstall             // GET_STATUS (0)
    cbnz    w5, .Lstall
    ldr     x0, =usb_zero2
    mov     x1, #2
    b       .Ldata
12: cbnz    w5, .Lstall
    ldr     x0, =usb_cfgval
    mov     x1, #1
    b       .Ldata
11: lsr     w8, w5, #8              // descriptor type
    and     w9, w5, #0xFF           // index
    cmp     w8, #1
    b.eq    13f
    cmp     w8, #2
    b.eq    14f
    cmp     w8, #3
    b.eq    15f
    cmp     w8, #6
    b.eq    16f
    cmp     w8, #7
    b.eq    17f
    b       .Lstall
13: cbnz    w9, .Lstall
    ldr     x0, =usb_dev_desc
    mov     x1, #18
    b       .Ldata
14: cbnz    w9, .Lstall
    ldr     x0, =usb_cfg_ram
    mov     x1, #75
    b       .Ldata
15: cmp     w9, #3
    b.hi    .Lstall
    ldr     x1, =usb_str_tab
    ldr     x0, [x1, x9, lsl #3]
    ldrb    w1, [x0]                // bLength
    b       .Ldata
16: cbnz    w9, .Lstall
    ldr     x0, =usb_qual_desc
    mov     x1, #10
    b       .Ldata
17: cbnz    w9, .Lstall
    ldr     x0, =usb_osc_ram
    mov     x1, #75
    b       .Ldata

// Standard, device to host, recipient interface: GET_STATUS (0), GET_INTERFACE (10)
20: cmp     w6, #1
    b.hi    .Lstall
    cmp     w4, #10
    b.eq    21f
    cbnz    w4, .Lstall
    cbnz    w5, .Lstall
    ldr     x0, =usb_zero2
    mov     x1, #2
    b       .Ldata
21: cbnz    w5, .Lstall
    ldr     x0, =usb_zero2          // alternate setting 0
    mov     x1, #1
    b       .Ldata

// Standard, device to host, recipient endpoint: GET_STATUS (halt bit always 0)
30: cbnz    w4, .Lstall
    cbnz    w5, .Lstall
    EPCHECK
    ldr     x0, =usb_zero2
    mov     x1, #2
    b       .Ldata

// Standard, host to device, recipient device: SET_ADDRESS (5), SET_CONFIGURATION (9)
40: cmp     w4, #5
    b.eq    41f
    cmp     w4, #9
    b.ne    .Lstall
    cmp     w5, #1
    b.hi    .Lstall
    ldr     x1, =usb_cfgval
    strb    w5, [x1]
    mov     x0, #0
    mov     x1, x5
    mov     w2, #USB_A_CONFIG
    ret
41: cmp     w5, #127
    b.hi    .Lstall
    mov     x0, #0
    mov     x1, x5
    mov     w2, #USB_A_ADDR
    ret

// Standard, host to device, recipient interface: SET_INTERFACE (11), alternate 0 only
50: cmp     w4, #11
    b.ne    .Lstall
    cbnz    w5, .Lstall
    cmp     w6, #1
    b.hi    .Lstall
    b       .Lstatus

// Standard, host to device, recipient endpoint: CLEAR_FEATURE(ENDPOINT_HALT) (1)
60: cmp     w4, #1
    b.ne    .Lstall
    cbnz    w5, .Lstall
    EPCHECK
    b       .Lstatus

// Class, host to device, recipient interface (index 0): 0x20 SET_LINE_CODING, 0x22
// SET_CONTROL_LINE_STATE, 0x23 SEND_BREAK
70: cbnz    w6, .Lstall
    cmp     w4, #0x20
    b.eq    71f
    cmp     w4, #0x22
    b.eq    72f
    cmp     w4, #0x23
    b.eq    .Lstatus
    b       .Lstall
71: cmp     w7, #7
    b.ne    .Lstall
    ldr     x0, =usb_linecoding
    mov     x1, #7
    mov     w2, #USB_A_OUT
    ret
72: ldr     x8, =usb_dtr
    ldrb    w9, [x8]
    and     w5, w5, #1              // DTR is wValue bit 0 (RTS, bit 1, is ignored)
    strb    w5, [x8]
    cbz     w5, .Lstatus
    cbnz    w9, .Lstatus            // already asserted: no edge
    ldr     x8, =usb_txstall        // DTR rising edge ends a TX stall
    strb    wzr, [x8]
    b       .Lstatus

// Class, device to host, recipient interface (index 0): 0x21 GET_LINE_CODING
80: cbnz    w6, .Lstall
    cmp     w4, #0x21
    b.ne    .Lstall
    ldr     x0, =usb_linecoding
    mov     x1, #7
    b       .Ldata

// Data stage with x0 = pointer, x1 = natural length: clip to wLength (w7); no data
// stage when the host asked for zero bytes.
.Ldata:
    cmp     x1, x7
    csel    x1, x1, x7, ls
    cbz     x1, .Lstatus
    mov     w2, #USB_A_DATA_IN
    ret
.Lstatus:
    mov     x0, #0
    mov     x1, #0
    mov     w2, #USB_A_STATUS
    ret
.Lstall:
    mov     x0, #0
    mov     x1, #0
    mov     w2, #USB_A_STALL
    ret

// Rings. x0 = ring structure (head w, tail w, mask w, lost w, buffer pointer x).
// head and tail are free running 32-bit counters, count = head - tail.
// usb_ring_put(x0 = ring, w1 = byte, w2 = mode) -> w0 = 1 stored, 0 refused.
//   mode 0: overwrite the oldest byte when full (the lost counter counts them),
//   mode 1: refuse when full (the lost counter counts refused bytes).
usb_ring_put:
    ldp     w3, w4, [x0]            // head, tail
    ldr     w5, [x0, #8]            // mask
    sub     w6, w3, w4              // count
    cmp     w6, w5
    b.ls    2f                      // count <= mask: room
    ldr     w7, [x0, #12]
    add     w7, w7, #1
    str     w7, [x0, #12]
    cbnz    w2, 1f
    add     w4, w4, #1              // drop the oldest
    str     w4, [x0, #4]
    b       2f
1:  mov     w0, #0
    ret
2:  ldr     x7, [x0, #16]
    and     w6, w3, w5
    strb    w1, [x7, x6]
    add     w3, w3, #1
    str     w3, [x0]
    mov     w0, #1
    ret

// usb_ring_get(x0 = ring) -> w0 = byte, or -1 when empty.
usb_ring_get:
    ldp     w3, w4, [x0]
    cmp     w3, w4
    b.ne    1f
    mov     w0, #-1
    ret
1:  ldr     w5, [x0, #8]
    ldr     x7, [x0, #16]
    and     w6, w4, w5
    ldrb    w6, [x7, x6]
    add     w4, w4, #1
    str     w4, [x0, #4]
    mov     w0, w6
    ret

// usb_ring_count(x0 = ring) -> w0 = bytes stored. usb_ring_free -> w0 = bytes free.
usb_ring_count:
    ldp     w3, w4, [x0]
    sub     w0, w3, w4
    ret
usb_ring_free:
    ldp     w3, w4, [x0]
    ldr     w5, [x0, #8]
    sub     w3, w3, w4
    sub     w0, w5, w3
    add     w0, w0, #1
    ret

// usb_ring_reset(x0 = ring): empty it and clear the lost counter.
usb_ring_reset:
    str     xzr, [x0]
    str     wzr, [x0, #12]
    ret
