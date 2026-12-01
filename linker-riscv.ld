/* Linker script for the RustOS userspace shell, RISC-V
 * (Phase 3 of the RISC-V port).
 *
 * The riscv64 kernel maps the program at SH_CODE_BASE
 * (0x84000000, in RAM — the x86 base 0x800000 is device space on
 * QEMU `virt`, not RAM) with user-accessible pages, so the
 * link-time addresses must be the addresses the program actually
 * runs at: a static PIE-less ELF whose segments the kernel loads
 * verbatim at their vaddr. ENTRY is _start: the kernel's `sret`
 * frame jumps there in U-mode. `*(.text._start)` is pinned first
 * for the same entry-determinism reason as the x86 script (Batch
 * 9: the entry drifted off the code base once before).
 */
ENTRY(_start)

SECTIONS {
    . = 0x84000000;

    .text : {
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
