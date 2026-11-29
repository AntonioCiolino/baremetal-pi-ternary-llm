// Negative tests for the memory protections, built only with -DFAULT_TEST=<n> (see
// tests/run-faulttests.sh). main calls fault_test, which does one forbidden access. The
// exception handler then prints "EXCEPTION esr=... far=... elr=..." and the script checks
// the syndrome and fault address. If the access does not fault, fault_test returns and
// main runs the normal self-test, so the script sees no EXCEPTION line and fails.
#ifdef FAULT_TEST
#include "model.inc"
.global fault_test
.section .rodata
.balign 8
ro_word: .quad 0
.section .data
.balign 8
data_code: ret                      // one instruction in a read-write page
.section .text
fault_test:
#if FAULT_TEST == 1                 // write to .text: permission fault
    ldr     x0, =fault_test
    str     xzr, [x0]
#elif FAULT_TEST == 2               // write to .rodata: permission fault
    ldr     x0, =ro_word
    str     xzr, [x0]
#elif FAULT_TEST == 3               // execute from .data: instruction abort
    ldr     x0, =data_code
    blr     x0
#elif FAULT_TEST == 4               // execute from the RAM block past the guard arena
    ldr     x0, =(RAM_END - 0x1000000)  // heap, above MODEL_BASE + MODEL_MAX
    ldr     w1, =0xD65F03C0         // ret
    str     w1, [x0]
    blr     x0
#elif FAULT_TEST == 5               // run off the bottom of the stack
1:  str     xzr, [sp, #-16]!
    b       1b
#elif FAULT_TEST == 6               // null pointer read
    ldr     x0, =RAM_BASE           // page 0 of RAM is unmapped
    ldr     x1, [x0]
#elif FAULT_TEST == 7               // read from the unmapped gap below the peripherals
    ldr     x0, =RAM_END
    ldr     x1, [x0]
#elif FAULT_TEST == 8               // write to the model region: permission fault
    ldr     x0, =MODEL_BASE
    str     xzr, [x0]
#elif FAULT_TEST == 9 || FAULT_TEST == 10
    // Secondary-core cases (see fault_test_secondary). Core 0 releases the faulting core
    // and waits, so no other output interleaves with the exception report.
    ldr     x0, =ft_go
    mov     w1, #1
    str     w1, [x0]
    dc      civac, x0
    dsb     sy
    sev
1:  wfe
    b       1b
#else
#error unknown FAULT_TEST
#endif
    ret
#if FAULT_TEST == 9 || FAULT_TEST == 10
// x0 = core id, called by secondary_entry once the MMU is on. Core 1 runs off the bottom of
// its stack (FAULT_TEST 9), core 3 reads address 0 (FAULT_TEST 10); the other cores idle.
.global fault_test_secondary
fault_test_secondary:
    ldr     x2, =ft_go
2:  ldar    w1, [x2]
    cbnz    w1, 3f
    wfe
    b       2b
3:
#if FAULT_TEST == 9
    cmp     x0, #1
    b.ne    4f
5:  str     xzr, [sp, #-16]!
    b       5b
#else
    cmp     x0, #3
    b.ne    4f
    ldr     x0, =RAM_BASE
    ldr     x1, [x0]
#endif
4:  ret
.section .bss
.balign 8
ft_go: .skip 8
#endif
#endif
