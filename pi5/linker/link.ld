ENTRY(_start)
SECTIONS
{
    /* RAM_BASE comes from the Makefile (--defsym): 0 on the Zero 2 W and the Pi 5, 0x40000000 on QEMU virt. */
    . = RAM_BASE + 0x80000;
    /* Kernel image sections are page aligned so mmu.S can give each its own permissions:
       .text read-only executable, .rodata read-only, .data read-write, never executable.
       All three must fit in the first 2MB block (mmu_init maps it with 4KB pages). */
    __text_start = .;
    .text   : { KEEP(*(.text.boot)) *(.text*) }
    . = ALIGN(4096);
    __text_end = .;
    .rodata : { *(.rodata*) }
    . = ALIGN(4096);
    __rodata_end = .;
    .data   : { *(.data*) }
    . = ALIGN(4096);
    __data_end = .;
    ASSERT(__data_end <= RAM_BASE + 0x200000, "text/rodata/data must fit in the first 2MB block")
    /* Model weights, read-only. 2MB aligned so mmu_init can map them with 2MB blocks.
       64-byte start and zero-filled 64-byte end so that vector loads of whole 64-byte
       groups never read past the section into unrelated data. */
    .model  : ALIGN(0x200000)
    {
        __model_start = .;
        FILL(0)
        *(.model*)
        . = ALIGN(64);
        __model_end = .;
    }
    /* .bss, the page tables and the stack share one 2MB block, mapped with 4KB pages.
       An unmapped page sits between .bss (and the page tables) and the stack, so a stack
       overflow faults instead of overwriting translation tables. NOLOAD in effect: .bss
       is last in the loaded image. */
    . = ALIGN(0x200000);
    __bss_start = .;
    .bss    : { *(.bss*) *(COMMON) }
    . = ALIGN(4096);
    __bss_end = .;
    __stack_guard = .;
    . += 0x1000;
    __stack_base = .;
    . += 0x10000;
    __stack_top = .;
    /* Cores 1-3: [guard 4KB unmapped][64KB stack] each, at a fixed stride above core 0's
       stack, so core N's stack top is __stack_top + N * __stack_stride. */
    __stack_stride = 0x11000;
    . += 3 * 0x11000;
    __stack_end = .;
    ASSERT(__stack_end <= __bss_start + 0x200000, ".bss and four stacks must fit in one 2MB block")
    /* Guard arena: 2MB aligned, NOLOAD so it does not grow kernel8.img. mmu_init maps it
       with 4KB pages and leaves the last page invalid, so running off the end faults. */
    .guard (NOLOAD) : ALIGN(0x200000)
    {
        __guard_start = .;
        . += 0x200000;
        __guard_end = .;
    }
}
