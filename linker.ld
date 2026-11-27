/* Linker script for the RustOS userspace shell.
 *
 * The kernel maps the program at SH_CODE_BASE (0x800000) with
 * user-accessible pages, so the link-time addresses must be the
 * addresses the program actually runs at: a static PIE-less ELF
 * whose segments the kernel loads verbatim at their vaddr.
 * ENTRY is _start: the kernel's iretq frame jumps there in ring 3.
 */
ENTRY(_start)

SECTIONS {
    . = 0x800000;

    .text : {
        /* _start FIRST: rustc puts it in its own input section
         * (.text._start, confirmed by hello's linker map), and the
         * default `*(.text .text.*)` order is link order — other
         * code (core helpers) can precede it, which moves the entry
         * point off the code base (Batch 9: hello's entry drifted
         * to 0x40012c after the libc changed; sh only landed on
         * 0x800000 by luck). The kernel reads e_entry, so it still
         * boots, but the entry address should be the deterministic
         * code base, not codegen luck. */
        *(.text._start)
        *(.text .text.*)
    }

    .rodata : {
        *(.rodata .rodata.*)
    }

    .data : {
        *(.data .data.*)
    }

    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    }
}
