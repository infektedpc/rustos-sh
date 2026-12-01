//! Freestanding entry point for the RustOS userspace shell.
//!
//! The kernel enters this program in ring 3 through an `iretq`
//! frame (see `rustos_kernel::userspace`): `RIP` is `_start`, `CS`
//!/`SS` are the user segments, and `RSP` points at the [`StartInfo`]
//! the kernel placed on the initial user stack — the heap region
//! the program's allocator needs. `_start` reads it from `[rsp]`
//! and hands it to [`rustos_libc::start`], which installs the heap
//! and runs [`rustos_sh::main`].
//!
//! On riscv64 (Phase 3 of the RISC-V port) the entry is the same
//! shape, one arch over: the kernel enters in U-mode through an
//! `sret` frame, `sp` points at the [`StartInfo`], and the riscv
//! `_start` below reads it from `[sp]`.
//!
//! Entry stack alignment: the kernel sets the initial user `RSP`
//! to the sh slot's stack top minus 24 (0xbfffe8), i.e. 8 mod 16 —
//! the System V entry alignment — with the 16-byte [`StartInfo`]
//! at `[rsp]` and 8 bytes of slack above it.
//!
//! `_start` MUST be naked (see below): a plain Rust function is
//! NOT a correct `_start` here, however right the alignment looks.
//! The compiler emits the prologue before any user code runs, so
//! an `asm!("mov {}, rsp")` in a normal function reads the
//! POST-prologue `rsp` — 0x28 lower in the debug build — and the
//! `StartInfo` read lands 40 bytes below the real one. That is
//! exactly what happened to hello on the 2026-11-22 live boot: the
//! read took `heap_base` as whatever garbage sat at `[rsp - 0x28]`
//! (0 that boot) and `heap_size` as the compiler's own spill of
//! the post-prologue `rsp` into the next slot (0x7ffc0), so
//! `Heap::new(0, 0x7ffc0)` wrote the free-list header at address
//! 0 and the program died on its first run with `#PF` error 0x6
//! at 0x400fc6. The naked `_start` reads `[rsp]` with no prologue
//! in the way, and `jmp`s (not `call`s) into
//! [`rustos_libc::start`], so `start` sees the entry `rsp` — 8
//! mod 16 — exactly as a normal callee entry would.

#![no_std]
#![no_main]

use core::panic::PanicInfo;
use rustos_libc::{default_backend, Syscalls};

/// Program entry point, entered in ring 3 by the kernel's `iretq`.
/// `RSP` points at the [`StartInfo`] the kernel placed on the
/// initial user stack (heap base + size).
///
/// Naked, by necessity (see the module docs): any prologue would
/// move `rsp` before the `StartInfo` read. The four instructions
/// hand [`rustos_libc::start`] its arguments in registers —
/// `StartInfo` is two eightbytes, so `rdi` = heap base, `rsi` =
/// heap size — plus `main` in `rdx`, and jump (not call) so
/// `start` is entered with the entry `rsp` exactly as a callee
/// entry expects it (8 mod 16). `start` never returns (it exits
/// through the `exit` syscall when `main` returns), so no return
/// address is needed.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
#[no_mangle]
pub unsafe extern "C" fn _start() -> ! {
    core::arch::naked_asm!(
        "mov rdi, [rsp]",
        "mov rsi, [rsp + 8]",
        "lea rdx, [rip + {main}]",
        "jmp {start}",
        main = sym rustos_sh::main,
        start = sym rustos_libc::start,
    );
}

/// Program entry point, entered in U-mode by the kernel's `sret`
/// frame (Phase 3 of the RISC-V port). Same shape as the x86
/// `_start`, one arch over: `sp` points at the [`StartInfo`],
/// `a0` = heap base, `a1` = heap size, `a2` = `main`, and `tail`
/// jumps to [`rustos_libc::start`] — which on riscv64 defaults to
/// the `EcallBackend`. The kernel sets the initial user `sp` to
/// the sh slot's stack top minus 16 (0x823ffff0), i.e. 16-aligned
/// with the 16-byte [`StartInfo`] at `[sp]`.
///
/// # Safety
///
/// The kernel — and only the kernel — may call this: it must be
/// entered in U-mode with `sp` pointing at a valid [`StartInfo`].
/// Any other entry reads garbage as the heap region and corrupts
/// memory. The function never returns.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
#[no_mangle]
pub unsafe extern "C" fn _start() -> ! {
    core::arch::naked_asm!(
        "ld a0, 0(sp)",
        "ld a1, 8(sp)",
        "la a2, {main}",
        "tail {start}",
        main = sym rustos_sh::main,
        start = sym rustos_libc::start,
    );
}

/// Panic in userspace: there is no kernel `println!` to reach, so
/// exit(1) through the syscall backend. If the exit itself ever
/// returned (it cannot — the kernel terminates the task), yield
/// forever rather than returning into nowhere.
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    let mut backend = default_backend();
    let mut sys = Syscalls::new(&mut backend);
    sys.exit(1);
}
