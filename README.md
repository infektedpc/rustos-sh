# rustos-sh — RustOS userspace shell

A real interactive shell that runs in ring 3 under the RustOS kernel:
it prints a `rustos> ` prompt, reads lines from the keyboard via the
`read` syscall (fd 0) — polling and yielding while nothing is waiting
— echoes each character as typed with backspace line editing, and runs
builtins (`help`, `echo`, `uptime`, `exit`). It loops until `exit`,
then exits 0 and the kernel keeps running (worker + uptime continue).

## Layout

- `src/lib.rs` — the shell logic (`run`, `read_line`,
  `split_command`, `run_command`): host-testable through a
  `MockBackend` (plus a scripted backend for the `-EAGAIN` path), no
  real syscall is ever executed on the host.
- `src/bin/sh.rs` — the freestanding entry point: `_start` reads
  the `StartInfo` (heap region) the kernel placed on the initial user
  stack and calls `rustos_libc::start`; panic handler exits(1).
  `_start` is naked, by necessity — see the module docs (the Batch 8
  lesson: a plain Rust `_start` prologue shifts `rsp` below the
  `StartInfo`).
- `linker.ld` — links the program at `0x800000` (the sh slot's code
  base — see `rustos-kernel/src/userspace.rs`), the address the
  kernel maps it at. `ENTRY(_start)`.

## Build

```sh
cargo build        # x86_64-unknown-none (see .cargo/config.toml)
```

The ELF lands at `target/x86_64-unknown-none/debug/sh`. The kernel
embeds it (see `rustos-kernel/build.rs`) and loads it alongside hello
with the `rustos-process` ELF parser; `rustos-build build` builds this
repo before the kernel so the ELF is always there.

Host tests:

```sh
cargo test --target x86_64-unknown-linux-gnu
```

## Syscalls

The program uses `DefaultBackend` — the `syscall` instruction since
Batch 11 wired the kernel's MSR entry. `Int80Backend` (`int 0x80`)
is the fallback behind libc's `int80-backend` feature; the kernel
serves both paths through the same dispatcher.

New in Batch 9: `uptime` (syscall 1000, RustOS-private — Linux has no
uptime syscall) returns milliseconds since boot; the shell's `uptime`
builtin prints it.

## Input

`read(fd 0)` is non-blocking and returns serial input first, then
PS/2 key-ring characters (see the kernel's `read_stdin`). While any
userspace task is alive, the kernel's idle loop stops draining and
echoing input itself, so the shell is the only consumer and each
keystroke is echoed exactly once, by the shell. Backspace (0x08) and
DEL (0x7f) erase; CR and LF both end a line.

## Boot output to expect

```
userspace: sh loaded: entry=0x800000 user_rsp=0xbfffe8 segments=4 heap=0x1100000+0x10000
task: pid 3 name=sh state=Ready (user) entry=0x800000 user_rsp=0xbfffe8
userspace: sh task pid 3 created
RustOS kernel ready. Timer + keyboard interrupts live; type something.
rustos> help
rustos shell — builtins:
  help          show this help
  echo <text>   print text
  uptime        milliseconds since boot
  exit          exit the shell (code 0)
rustos> echo hi
hi
rustos> exit
syscall: pid 3 exited with code 0
```

Hello (pid 2) still runs alongside it and exits after ~40 s; the
shell keeps going, and the kernel keeps running after the shell exits
too (the idle loop resumes echoing input once no user task is left).
