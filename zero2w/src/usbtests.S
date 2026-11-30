// Self-test cases for the hardware independent USB code in usbdesc.S: descriptor bytes,
// usb_ctrl_request decisions, line coding and DTR handling, ring buffers.
// usb_tests() -> x0 = number of failed cases. Each case goes through check() in main.S,
// which prints "PASS name" or "FAIL name ...". tools/usb_desc_check.py validates the same
// descriptors from the built image with an independent parser.

.global usb_tests
.equ USB_A_STALL,   0
.equ USB_A_DATA_IN, 1
.equ USB_A_STATUS,  2
.equ USB_A_OUT,     3
.equ USB_A_ADDR,    4
.equ USB_A_CONFIG,  5

// Compare w0 (got) with an immediate; x19 counts failures.
.macro CHK name, want
    mov     w1, #\want
    .pushsection .rodata
9:  .asciz "\name"
    .popsection
    adr     x2, 9b
    adr     x3, usbt_kind
    bl      check
    add     x19, x19, x0
.endm
// w0 = byte / halfword at symbol + offset
.macro LDB sym, off
    ldr     x9, =\sym
    ldrb    w0, [x9, #\off]
.endm
.macro LDH sym, off
    ldr     x9, =\sym
    ldrh    w0, [x9, #\off]
.endm
// Build a SETUP packet and run usb_ctrl_request: x20 = data pointer, x21 = length, w22 = action.
.macro REQ bm, req, wv, wi, wl
    ldr     x9, =((\bm) | ((\req) << 8) | ((\wv) << 16) | ((\wi) << 32) | ((\wl) << 48))
    str     x9, [sp, #48]
    add     x0, sp, #48
    bl      usb_ctrl_request
    mov     x20, x0
    mov     x21, x1
    mov     w22, w2
.endm
// Check action and length of the last REQ.
.macro RES an, act, ln, len
    mov     w0, w22
    CHK     \an, \act
    mov     w0, w21
    CHK     \ln, \len
.endm
// Check the last REQ returned the pointer sym.
.macro PTR name, sym
    ldr     x9, =\sym
    cmp     x20, x9
    cset    w0, eq
    CHK     \name, 1
.endm

.section .text
usb_tests:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, #0
    bl      usb_ctrl_reset
    mov     w0, #1
    bl      usb_desc_set_speed

    LDB     usb_dev_desc, 0
    CHK     usb_dev_blength, 18
    LDB     usb_dev_desc, 1
    CHK     usb_dev_type, 1
    LDH     usb_dev_desc, 2
    CHK     usb_dev_bcdusb, 512
    LDB     usb_dev_desc, 4
    CHK     usb_dev_class, 239
    LDB     usb_dev_desc, 5
    CHK     usb_dev_subclass, 2
    LDB     usb_dev_desc, 6
    CHK     usb_dev_protocol, 1
    LDB     usb_dev_desc, 7
    CHK     usb_dev_ep0_mps, 64
    LDH     usb_dev_desc, 8
    CHK     usb_dev_vid, 4617
    LDH     usb_dev_desc, 10
    CHK     usb_dev_pid, 1
    LDH     usb_dev_desc, 12
    CHK     usb_dev_bcddevice, 256
    LDB     usb_dev_desc, 14
    CHK     usb_dev_imanuf, 1
    LDB     usb_dev_desc, 15
    CHK     usb_dev_iprod, 2
    LDB     usb_dev_desc, 16
    CHK     usb_dev_iserial, 3
    LDB     usb_dev_desc, 17
    CHK     usb_dev_numcfg, 1
    LDB     usb_cfg_ram, 0
    CHK     usb_cfg_blength, 9
    LDB     usb_cfg_ram, 1
    CHK     usb_cfg_type, 2
    LDH     usb_cfg_ram, 2
    CHK     usb_cfg_total, 75
    LDB     usb_cfg_ram, 4
    CHK     usb_cfg_numif, 2
    LDB     usb_cfg_ram, 5
    CHK     usb_cfg_value, 1
    LDB     usb_cfg_ram, 7
    CHK     usb_cfg_attr, 192
    LDB     usb_cfg_ram, 8
    CHK     usb_cfg_maxpower, 50
    LDB     usb_cfg_ram, 9
    CHK     usb_iad_len, 8
    LDB     usb_cfg_ram, 10
    CHK     usb_iad_type, 11
    LDB     usb_cfg_ram, 11
    CHK     usb_iad_first, 0
    LDB     usb_cfg_ram, 12
    CHK     usb_iad_count, 2
    LDB     usb_cfg_ram, 13
    CHK     usb_iad_class, 2
    LDB     usb_cfg_ram, 14
    CHK     usb_iad_sub, 2
    LDB     usb_cfg_ram, 17
    CHK     usb_if0_len, 9
    LDB     usb_cfg_ram, 18
    CHK     usb_if0_type, 4
    LDB     usb_cfg_ram, 19
    CHK     usb_if0_num, 0
    LDB     usb_cfg_ram, 21
    CHK     usb_if0_numep, 1
    LDB     usb_cfg_ram, 22
    CHK     usb_if0_class, 2
    LDB     usb_cfg_ram, 23
    CHK     usb_if0_sub, 2
    LDB     usb_cfg_ram, 26
    CHK     usb_hdr_len, 5
    LDB     usb_cfg_ram, 27
    CHK     usb_hdr_type, 36
    LDB     usb_cfg_ram, 28
    CHK     usb_hdr_sub, 0
    LDH     usb_cfg_ram, 29
    CHK     usb_hdr_bcdcdc, 272
    LDB     usb_cfg_ram, 31
    CHK     usb_call_len, 5
    LDB     usb_cfg_ram, 33
    CHK     usb_call_sub, 1
    LDB     usb_cfg_ram, 35
    CHK     usb_call_dataif, 1
    LDB     usb_cfg_ram, 36
    CHK     usb_acm_len, 4
    LDB     usb_cfg_ram, 38
    CHK     usb_acm_sub, 2
    LDB     usb_cfg_ram, 39
    CHK     usb_acm_caps, 2
    LDB     usb_cfg_ram, 40
    CHK     usb_union_len, 5
    LDB     usb_cfg_ram, 42
    CHK     usb_union_sub, 6
    LDB     usb_cfg_ram, 43
    CHK     usb_union_master, 0
    LDB     usb_cfg_ram, 44
    CHK     usb_union_slave, 1
    LDB     usb_cfg_ram, 45
    CHK     usb_ep_notify_len, 7
    LDB     usb_cfg_ram, 46
    CHK     usb_ep_notify_type, 5
    LDB     usb_cfg_ram, 47
    CHK     usb_ep_notify_addr, 130
    LDB     usb_cfg_ram, 48
    CHK     usb_ep_notify_attr, 3
    LDH     usb_cfg_ram, 49
    CHK     usb_ep_notify_mps, 16
    LDB     usb_cfg_ram, 51
    CHK     usb_ep_notify_interval, 16
    LDB     usb_cfg_ram, 52
    CHK     usb_if1_len, 9
    LDB     usb_cfg_ram, 53
    CHK     usb_if1_type, 4
    LDB     usb_cfg_ram, 54
    CHK     usb_if1_num, 1
    LDB     usb_cfg_ram, 56
    CHK     usb_if1_numep, 2
    LDB     usb_cfg_ram, 57
    CHK     usb_if1_class, 10
    LDB     usb_cfg_ram, 61
    CHK     usb_ep_out_len, 7
    LDB     usb_cfg_ram, 62
    CHK     usb_ep_out_type, 5
    LDB     usb_cfg_ram, 63
    CHK     usb_ep_out_addr, 1
    LDB     usb_cfg_ram, 64
    CHK     usb_ep_out_attr, 2
    LDH     usb_cfg_ram, 65
    CHK     usb_ep_out_mps_hs, 512
    LDB     usb_cfg_ram, 68
    CHK     usb_ep_in_len, 7
    LDB     usb_cfg_ram, 69
    CHK     usb_ep_in_type, 5
    LDB     usb_cfg_ram, 70
    CHK     usb_ep_in_addr, 129
    LDB     usb_cfg_ram, 71
    CHK     usb_ep_in_attr, 2
    LDH     usb_cfg_ram, 72
    CHK     usb_ep_in_mps_hs, 512
    LDB     usb_osc_ram, 1
    CHK     usb_osc_type, 7
    LDH     usb_osc_ram, 2
    CHK     usb_osc_total, 75
    LDB     usb_osc_ram, 44
    CHK     usb_osc_union_slave, 1
    LDH     usb_osc_ram, 65
    CHK     usb_osc_out_mps, 64
    LDH     usb_osc_ram, 72
    CHK     usb_osc_in_mps, 64
    LDB     usb_qual_desc, 0
    CHK     usb_qual_len, 10
    LDB     usb_qual_desc, 1
    CHK     usb_qual_type, 6
    LDH     usb_qual_desc, 2
    CHK     usb_qual_bcdusb, 512
    LDB     usb_qual_desc, 7
    CHK     usb_qual_mps0, 64
    LDB     usb_qual_desc, 8
    CHK     usb_qual_numcfg, 1
    LDB     usb_str0, 0
    CHK     usb_s0_len, 4
    LDB     usb_str0, 1
    CHK     usb_s0_type, 3
    LDB     usb_str1, 0
    CHK     usb_s1_len, 50
    LDB     usb_str1, 1
    CHK     usb_s1_type, 3
    LDB     usb_str1, 2
    CHK     usb_s1_first, 98
    LDB     usb_str1, 3
    CHK     usb_s1_first_hi, 0
    LDB     usb_str2, 0
    CHK     usb_s2_len, 64
    LDB     usb_str2, 1
    CHK     usb_s2_type, 3
    LDB     usb_str2, 2
    CHK     usb_s2_first, 80
    LDB     usb_str2, 3
    CHK     usb_s2_first_hi, 0
    LDB     usb_str3, 0
    CHK     usb_s3_len, 18
    LDB     usb_str3, 1
    CHK     usb_s3_type, 3
    LDB     usb_str3, 2
    CHK     usb_s3_first, 90
    LDB     usb_str3, 3
    CHK     usb_s3_first_hi, 0
    LDH     usb_str0, 2
    CHK     usb_s0_lang, 1033
    LDB     usb_str3, 16
    CHK     usb_s3_last, 49
    // Walk the configuration: the sub-descriptor lengths must add up to 75 in 11 pieces,
    // each starting on a descriptor boundary.
    ldr     x9, =usb_cfg_ram
    mov     w10, #0                 // sum
    mov     w11, #0                 // count
1:  cmp     w10, #75
    b.hs    2f
    cmp     w11, #20
    b.hs    2f
    ldrb    w12, [x9, x10]
    cbz     w12, 2f
    add     w10, w10, w12
    add     w11, w11, #1
    b       1b
2:  mov     w0, w10
    CHK     usb_cfg_walk_sum, 75
    mov     w0, w11
    CHK     usb_cfg_walk_count, 11

    // GET_DESCRIPTOR
    REQ     0x80, 6, 0x0100, 0, 64
    RES     usb_gd_dev_act, USB_A_DATA_IN, usb_gd_dev_len, 18
    PTR     usb_gd_dev_ptr, usb_dev_desc
    REQ     0x80, 6, 0x0100, 0, 8
    RES     usb_gd_dev8_act, USB_A_DATA_IN, usb_gd_dev8_len, 8
    REQ     0x80, 6, 0x0200, 0, 255
    RES     usb_gd_cfg_act, USB_A_DATA_IN, usb_gd_cfg_len, 75
    PTR     usb_gd_cfg_ptr, usb_cfg_ram
    REQ     0x80, 6, 0x0200, 0, 9
    RES     usb_gd_cfg9_act, USB_A_DATA_IN, usb_gd_cfg9_len, 9
    REQ     0x80, 6, 0x0200, 0, 0
    RES     usb_gd_cfg0_act, USB_A_STATUS, usb_gd_cfg0_len, 0
    REQ     0x80, 6, 0x0201, 0, 255
    RES     usb_gd_cfg_idx1_act, USB_A_STALL, usb_gd_cfg_idx1_len, 0
    REQ     0x80, 6, 0x0300, 0x0409, 255
    RES     usb_gd_str0_act, USB_A_DATA_IN, usb_gd_str0_len, 4
    REQ     0x80, 6, 0x0301, 0x0409, 255
    RES     usb_gd_str1_act, USB_A_DATA_IN, usb_gd_str1_len, 50
    PTR     usb_gd_str1_ptr, usb_str1
    REQ     0x80, 6, 0x0302, 0x0409, 255
    RES     usb_gd_str2_act, USB_A_DATA_IN, usb_gd_str2_len, 64
    REQ     0x80, 6, 0x0303, 0x0409, 255
    RES     usb_gd_str3_act, USB_A_DATA_IN, usb_gd_str3_len, 18
    REQ     0x80, 6, 0x0303, 0x0409, 10
    RES     usb_gd_str3c_act, USB_A_DATA_IN, usb_gd_str3c_len, 10
    REQ     0x80, 6, 0x0304, 0x0409, 255
    RES     usb_gd_str4_act, USB_A_STALL, usb_gd_str4_len, 0
    REQ     0x80, 6, 0x0600, 0, 255
    RES     usb_gd_qual_act, USB_A_DATA_IN, usb_gd_qual_len, 10
    PTR     usb_gd_qual_ptr, usb_qual_desc
    REQ     0x80, 6, 0x0700, 0, 255
    RES     usb_gd_osc_act, USB_A_DATA_IN, usb_gd_osc_len, 75
    PTR     usb_gd_osc_ptr, usb_osc_ram
    REQ     0x80, 6, 0x2200, 0, 255
    RES     usb_gd_unknown_act, USB_A_STALL, usb_gd_unknown_len, 0
    // Unknown request types and requests
    REQ     0x40, 1, 0, 0, 0
    RES     usb_vendor_act, USB_A_STALL, usb_vendor_len, 0
    REQ     0x80, 99, 0, 0, 8
    RES     usb_unknown_act, USB_A_STALL, usb_unknown_len, 0
    REQ     0x00, 3, 1, 0, 0
    RES     usb_set_feature_act, USB_A_STALL, usb_set_feature_len, 0
    // SET_ADDRESS, SET_CONFIGURATION, GET_CONFIGURATION
    REQ     0x00, 5, 5, 0, 0
    RES     usb_set_addr_act, USB_A_ADDR, usb_set_addr_val, 5
    REQ     0x00, 5, 200, 0, 0
    RES     usb_set_addr_bad_act, USB_A_STALL, usb_set_addr_bad_len, 0
    REQ     0x00, 9, 1, 0, 0
    RES     usb_set_cfg1_act, USB_A_CONFIG, usb_set_cfg1_val, 1
    REQ     0x80, 8, 0, 0, 1
    RES     usb_get_cfg_act, USB_A_DATA_IN, usb_get_cfg_len, 1
    ldrb    w0, [x20]
    CHK     usb_get_cfg_val1, 1
    REQ     0x00, 9, 2, 0, 0
    RES     usb_set_cfg2_act, USB_A_STALL, usb_set_cfg2_len, 0
    REQ     0x00, 9, 0, 0, 0
    RES     usb_set_cfg0_act, USB_A_CONFIG, usb_set_cfg0_val, 0
    REQ     0x80, 8, 0, 0, 1
    ldrb    w0, [x20]
    CHK     usb_get_cfg_val0, 0
    // GET_STATUS, GET/SET_INTERFACE, CLEAR_FEATURE(ENDPOINT_HALT)
    REQ     0x80, 0, 0, 0, 2
    RES     usb_status_dev_act, USB_A_DATA_IN, usb_status_dev_len, 2
    ldrh    w0, [x20]
    CHK     usb_status_dev_val, 0
    REQ     0x81, 0, 0, 1, 2
    RES     usb_status_if_act, USB_A_DATA_IN, usb_status_if_len, 2
    REQ     0x81, 0, 0, 2, 2
    RES     usb_status_if_bad_act, USB_A_STALL, usb_status_if_bad_len, 0
    REQ     0x82, 0, 0, 0x81, 2
    RES     usb_status_ep_act, USB_A_DATA_IN, usb_status_ep_len, 2
    REQ     0x82, 0, 0, 0x83, 2
    RES     usb_status_ep_bad_act, USB_A_STALL, usb_status_ep_bad_len, 0
    REQ     0x81, 10, 0, 1, 1
    RES     usb_get_if_act, USB_A_DATA_IN, usb_get_if_len, 1
    ldrb    w0, [x20]
    CHK     usb_get_if_val, 0
    REQ     0x01, 11, 0, 1, 0
    RES     usb_set_if_act, USB_A_STATUS, usb_set_if_len, 0
    REQ     0x01, 11, 1, 1, 0
    RES     usb_set_if_alt1_act, USB_A_STALL, usb_set_if_alt1_len, 0
    REQ     0x02, 1, 0, 0x81, 0
    RES     usb_clear_halt_act, USB_A_STATUS, usb_clear_halt_len, 0
    REQ     0x02, 1, 1, 0x81, 0
    RES     usb_clear_halt_bad_act, USB_A_STALL, usb_clear_halt_bad_len, 0
    // Line coding: default 115200 8N1, SET_LINE_CODING hands out the buffer, GET returns it
    REQ     0xA1, 0x21, 0, 0, 7
    RES     usb_glc_act, USB_A_DATA_IN, usb_glc_len, 7
    PTR     usb_glc_ptr, usb_linecoding
    ldr     w0, [x20]
    ldr     w9, =115200
    cmp     w0, w9
    cset    w0, eq
    CHK     usb_glc_rate, 1
    ldrb    w0, [x20, #4]
    CHK     usb_glc_stop, 0
    ldrb    w0, [x20, #5]
    CHK     usb_glc_parity, 0
    ldrb    w0, [x20, #6]
    CHK     usb_glc_bits, 8
    REQ     0xA1, 0x21, 0, 0, 4
    RES     usb_glc_clip_act, USB_A_DATA_IN, usb_glc_clip_len, 4
    REQ     0x21, 0x20, 0, 0, 7
    RES     usb_slc_act, USB_A_OUT, usb_slc_len, 7
    PTR     usb_slc_ptr, usb_linecoding
    REQ     0x21, 0x20, 0, 0, 6
    RES     usb_slc_short_act, USB_A_STALL, usb_slc_short_len, 0
    // simulate the data stage: 9600, 2 stop bits, even parity, 7 data bits
    ldr     x20, =usb_linecoding
    mov     w9, #9600
    str     w9, [x20]
    mov     w9, #2
    strb    w9, [x20, #4]
    mov     w9, #2
    strb    w9, [x20, #5]
    mov     w9, #7
    strb    w9, [x20, #6]
    REQ     0xA1, 0x21, 0, 0, 7
    ldr     w0, [x20]
    CHK     usb_lc_roundtrip_rate, 9600
    ldrb    w0, [x20, #4]
    CHK     usb_lc_roundtrip_stop, 2
    ldrb    w0, [x20, #5]
    CHK     usb_lc_roundtrip_parity, 2
    ldrb    w0, [x20, #6]
    CHK     usb_lc_roundtrip_bits, 7
    REQ     0xA1, 0x21, 0, 1, 7
    RES     usb_glc_badif_act, USB_A_STALL, usb_glc_badif_len, 0
    // DTR: wValue bit 0 only; rising edge clears usb_txstall, falling edge keeps it
    ldr     x9, =usb_txstall
    mov     w10, #1
    strb    w10, [x9]
    REQ     0x21, 0x22, 2, 0, 0         // RTS only
    RES     usb_dtr_rts_act, USB_A_STATUS, usb_dtr_rts_len, 0
    LDB     usb_dtr, 0
    CHK     usb_dtr_rts_only, 0
    LDB     usb_txstall, 0
    CHK     usb_txstall_kept_no_dtr, 1
    REQ     0x21, 0x22, 3, 0, 0         // DTR and RTS
    LDB     usb_dtr, 0
    CHK     usb_dtr_set, 1
    LDB     usb_txstall, 0
    CHK     usb_txstall_cleared_on_dtr, 0
    ldr     x9, =usb_txstall
    mov     w10, #1
    strb    w10, [x9]
    REQ     0x21, 0x22, 1, 0, 0         // DTR again: no edge, stall stays
    LDB     usb_txstall, 0
    CHK     usb_txstall_no_edge, 1
    REQ     0x21, 0x22, 0, 0, 0         // drop
    LDB     usb_dtr, 0
    CHK     usb_dtr_clear, 0
    LDB     usb_txstall, 0
    CHK     usb_txstall_kept_on_drop, 1
    REQ     0x21, 0x22, 1, 5, 0
    RES     usb_dtr_badif_act, USB_A_STALL, usb_dtr_badif_len, 0
    REQ     0x21, 0x23, 0, 0, 0
    RES     usb_send_break_act, USB_A_STATUS, usb_send_break_len, 0
    REQ     0x21, 0x77, 0, 0, 0
    RES     usb_class_unknown_act, USB_A_STALL, usb_class_unknown_len, 0
    // usb_ctrl_reset restores the defaults
    ldr     x9, =usb_txstall
    strb    wzr, [x9]
    bl      usb_ctrl_reset
    ldr     x9, =usb_linecoding
    ldr     w0, [x9]
    ldr     w10, =115200
    cmp     w0, w10
    cset    w0, eq
    CHK     usb_reset_linecoding, 1
    LDB     usb_dtr, 0
    CHK     usb_reset_dtr, 0
    LDB     usb_cfgval, 0
    CHK     usb_reset_cfgval, 0
    // Speed patching: full speed gives 64 and other-speed 512, high speed restores
    mov     w0, #0
    bl      usb_desc_set_speed
    LDH     usb_cfg_ram, 65
    CHK     usb_fs_out_mps, 64
    LDH     usb_cfg_ram, 72
    CHK     usb_fs_in_mps, 64
    LDH     usb_osc_ram, 65
    CHK     usb_fs_osc_out_mps, 512
    LDB     usb_osc_ram, 1
    CHK     usb_fs_osc_type, 7
    mov     w0, #1
    bl      usb_desc_set_speed
    LDH     usb_cfg_ram, 65
    CHK     usb_hs_out_mps, 512
    LDH     usb_osc_ram, 72
    CHK     usb_hs_osc_in_mps, 64

    // Rings (8 byte test ring)
    ldr     x0, =usbt_ring
    bl      usb_ring_reset
    ldr     x0, =usbt_ring
    bl      usb_ring_free
    CHK     usb_ring_free_empty, 8
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_get_empty, -1
    mov     w21, #1
1:  ldr     x0, =usbt_ring
    mov     w1, w21
    mov     w2, #0
    bl      usb_ring_put
    add     w21, w21, #1
    cmp     w21, #4
    b.lo    1b
    ldr     x0, =usbt_ring
    bl      usb_ring_count
    CHK     usb_ring_count3, 3
    ldr     x0, =usbt_ring
    bl      usb_ring_free
    CHK     usb_ring_free5, 5
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_get_first, 1
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_get_second, 2
    // 3 is left; add 10..16 so the ring is full and the indices have wrapped
    mov     w21, #10
1:  ldr     x0, =usbt_ring
    mov     w1, w21
    mov     w2, #0
    bl      usb_ring_put
    add     w21, w21, #1
    cmp     w21, #17
    b.lo    1b
    ldr     x0, =usbt_ring
    bl      usb_ring_free
    CHK     usb_ring_free_full, 0
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_wrap_3, 3
    mov     w21, #10                // expect 10..16 in order
    mov     w22, #0                 // mismatches
1:  ldr     x0, =usbt_ring
    bl      usb_ring_get
    cmp     w0, w21
    cinc    w22, w22, ne
    add     w21, w21, #1
    cmp     w21, #17
    b.lo    1b
    mov     w0, w22
    CHK     usb_ring_wrap_order, 0
    // overwrite-oldest: 10 bytes into 8 keep 3..10, lost counter 2
    ldr     x0, =usbt_ring
    bl      usb_ring_reset
    mov     w21, #1
1:  ldr     x0, =usbt_ring
    mov     w1, w21
    mov     w2, #0
    bl      usb_ring_put
    add     w21, w21, #1
    cmp     w21, #11
    b.lo    1b
    ldr     x0, =usbt_ring
    bl      usb_ring_count
    CHK     usb_ring_over_count, 8
    ldr     x9, =usbt_ring
    ldr     w0, [x9, #12]
    CHK     usb_ring_over_lost, 2
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_over_oldest, 3
    mov     w21, #4
    mov     w22, #0
1:  ldr     x0, =usbt_ring
    bl      usb_ring_get
    cmp     w0, w21
    cinc    w22, w22, ne
    add     w21, w21, #1
    cmp     w21, #11
    b.lo    1b
    mov     w0, w22
    CHK     usb_ring_over_order, 0
    // refuse mode: the ninth byte is refused, contents unchanged
    ldr     x0, =usbt_ring
    bl      usb_ring_reset
    mov     w21, #1
1:  ldr     x0, =usbt_ring
    mov     w1, w21
    mov     w2, #1
    bl      usb_ring_put
    add     w21, w21, #1
    cmp     w21, #9
    b.lo    1b
    ldr     x0, =usbt_ring
    mov     w1, #99
    mov     w2, #1
    bl      usb_ring_put
    CHK     usb_ring_refuse_ret, 0
    ldr     x0, =usbt_ring
    bl      usb_ring_count
    CHK     usb_ring_refuse_count, 8
    ldr     x9, =usbt_ring
    ldr     w0, [x9, #12]
    CHK     usb_ring_refuse_lost, 1
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_refuse_first, 1
    // 32-bit counter wrap: head and tail start 2 below 2^32
    ldr     x0, =usbt_ring
    bl      usb_ring_reset
    ldr     x9, =usbt_ring
    mov     w10, #-2
    stp     w10, w10, [x9]
    mov     w21, #21
1:  ldr     x0, =usbt_ring
    mov     w1, w21
    mov     w2, #0
    bl      usb_ring_put
    add     w21, w21, #1
    cmp     w21, #26
    b.lo    1b
    ldr     x0, =usbt_ring
    bl      usb_ring_count
    CHK     usb_ring_ctrwrap_count, 5
    ldr     x0, =usbt_ring
    bl      usb_ring_get
    CHK     usb_ring_ctrwrap_first, 21
    ldr     x0, =usbt_ring
    bl      usb_ring_free
    CHK     usb_ring_ctrwrap_free, 4
    // The real rings and the hook seam only run while the driver is off (QEMU, or no USB core):
    // on the board usb_init has already started it, the TX ring holds the boot output, and the
    // seam would overwrite the live driver state (usb_on, usb_st, usb_dtr).
#ifndef USB_OFF
    ldr     x9, =usb_on
    ldrb    w9, [x9]
    cbnz    w9, 99f
#endif
    // The real rings are empty and sized 16384 and 2048
    ldr     x0, =usb_txring
    bl      usb_ring_free
    ldr     w9, =16384
    cmp     w0, w9
    cset    w0, eq
    CHK     usb_txring_size, 1
    ldr     x0, =usb_rxring
    bl      usb_ring_free
    CHK     usb_rxring_size, 2048
#ifndef USB_OFF
    // Console hook wiring in boot.S: with usb_on forced to 1 (configured, DTR set, EP1 busy so
    // usb_kick touches no register) uart_putc, uart_putc_text and uart_puts must each feed the
    // TX ring. usb_on is 0 in QEMU, so only this seam covers the hooks.
    ldr     x9, =usb_st
    mov     w0, #3
    strb    w0, [x9, #0]
    mov     w0, #1
    strb    w0, [x9, #1]
    ldr     x9, =usb_dtr
    strb    w0, [x9]
    ldr     x9, =usb_txstall
    strb    wzr, [x9]
    ldr     x9, =usb_on
    strb    w0, [x9]
    mov     w0, #'U'
    bl      uart_putc
    mov     w0, #'S'
    bl      uart_putc_text
    mov     w0, #10
    bl      uart_putc_text
    adr     x0, usbt_hookstr
    bl      uart_puts
    ldr     x9, =usb_on
    strb    wzr, [x9]
    ldr     x0, =usb_txring
    bl      usb_ring_count
    CHK     usb_hook_ring_count, 7
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_putc_U, 85
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_text_S, 83
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_text_cr, 13
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_text_lf, 10
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_puts_B, 66
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_puts_cr, 13
    ldr     x0, =usb_txring
    bl      usb_ring_get
    CHK     usb_hook_puts_lf, 10
    // usb_on = 0: nothing may reach the ring
    mov     w0, #10
    bl      uart_putc
    ldr     x0, =usb_txring
    bl      usb_ring_count
    CHK     usb_hook_off_no_feed, 0
    ldr     x9, =usb_dtr
    strb    wzr, [x9]
    ldr     x9, =usb_st
    strb    wzr, [x9, #0]
    strb    wzr, [x9, #1]
#endif
99: mov     x0, x19
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #80
    ret

.section .rodata
usbt_hookstr: .asciz "B\r\n"
.section .data
.balign 8
usbt_ring: .word 0, 0, 7, 0
           .quad usbt_buf
.section .bss
usbt_buf:  .skip 8
.section .rodata
usbt_kind: .asciz ""
