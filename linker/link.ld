ENTRY(_start)
SECTIONS
{
    . = 0x80000;
    .text   : { KEEP(*(.text.boot)) *(.text*) }
    .rodata : { *(.rodata*) }
    .data   : { *(.data*) }

    /* Model weights. 64-byte start and zero-filled 64-byte end so that vector loads of
       whole 64-byte groups never read past the section into unrelated data. */
    .model  : ALIGN(64)
    {
        __model_start = .;
        FILL(0)
        *(.model*)
        . = ALIGN(64);
        __model_end = .;
    }

    . = ALIGN(64);
    __bss_start = .;
    .bss    : { *(.bss*) *(COMMON) }
    . = ALIGN(64);
    __bss_end = .;
    . = ALIGN(64);
    . += 0x10000;
    __stack_top = .;

    /* Guard arena: 2MB aligned, NOLOAD so it does not grow kernel8.img. mmu_init maps it
       with 4KB pages and leaves the last page invalid, so running off the end faults. */
    .guard (NOLOAD) : ALIGN(0x200000)
    {
        __guard_start = .;
        . += 0x200000;
        __guard_end = .;
    }
}
