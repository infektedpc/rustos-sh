//! `rustos-sh` — the RustOS userspace shell (Batch 9).
//!
//! A real interactive shell running in ring 3 as a scheduled task:
//! it prints a prompt (`rustos> `), reads lines from the keyboard
//! via the `read` syscall (fd 0), echoes each character as typed
//! with backspace line editing, and runs builtins (`help`, `echo`,
//! `uptime`, `msg`, `exit`, plus `ls`, `cat`, `uname`, `clear`
//! from `rustos-coreutils` over the ramdisk root fs — Batch 14).
//! It loops until `exit`, then exits 0 — the
//! kernel keeps running (worker + uptime continue, as in Batch 8).
//!
//! Phase 9 (RISC-V): the `fault` builtin — the per-task page
//! table proof. It reads hello's slot from sh: under the shared
//! table that read succeeded (hello's pages were mapped readable
//! for every task); under per-task tables it faults (load page
//! fault, cause 13), the kernel kills only sh, and init restarts
//! it — the prompt comes back, hello and the kernel untouched.
//!
//! Batch 12: the shell is the IPC receiver. While it polls for a
//! keystroke it drains its mailbox (`msg_try_recv`) and prints each
//! arriving message as `ipc: <msg>` on its own line, then re-prints
//! the prompt and the line typed so far; the `msg <pid> <text>`
//! builtin sends a message to another task's mailbox, so the
//! exchange can be driven interactively from the keyboard.
//!
//! The program logic lives here, in the library, so host tests can
//! drive it through a [`MockBackend`]: no real syscall is ever
//! executed on the host. The freestanding entry point (`_start`,
//! panic handler, heap region) lives in `src/bin/sh.rs`.
//!
//! The kernel hands the program its heap region on the initial user
//! stack (see `rustos_kernel::userspace`): `_start` reads the
//! [`StartInfo`] from `[rsp]` and calls
//! [`rustos_libc::start`], which installs the heap and runs
//! [`main`]. The program uses [`default_backend()`] — the `syscall`
//! instruction since Batch 11 wired the kernel's MSR entry
//! ([`Int80Backend`], the `int 0x80` trap, is the fallback behind
//! the `int80-backend` feature).
//!
//! ## Input
//!
//! `read(fd 0)` is non-blocking: it returns the bytes already
//! waiting (serial COM1 first, then the PS/2 key ring — see the
//! kernel's `read_stdin`), or `-EAGAIN` when nothing is waiting.
//! The shell therefore polls: one byte at a time, `yield`ing
//! whenever a read comes back empty, so other tasks run while it
//! waits for a keystroke. The shell itself echoes what it reads —
//! the kernel's idle loop stops draining/echoing input while any
//! userspace task is alive (see `Scheduler::has_live_user_task`),
//! so a keystroke is echoed exactly once, by the shell.
//!
//! Line editing: printable ASCII is stored and echoed; backspace
//! (0x08, and DEL 0x7f as terminals send it) erases the last
//! character and echoes `"\x08 \x08"`; CR and LF both end the line
//! (a terminal sends CR for Enter; the PS/2 decoder sends LF).
//! Anything else is ignored. There is no Ctrl-C / Ctrl-D: `exit`
//! is the way out.

#![cfg_attr(not(test), no_std)]

use rustos_libc::{default_backend, uprint, uprintln, Syscalls};
pub use rustos_libc::{FD_STDIN, FD_STDOUT, SYS_READ, SYS_UPTIME, SYS_YIELD};

/// The prompt, printed (no newline) before each line.
pub const PROMPT: &str = "rustos> ";
/// Longest input line, in bytes. Further printable characters are
/// ignored (not stored, not echoed) once the line is full.
pub const MAX_LINE: usize = 256;

/// Hello's slot — the address the `fault` builtin reads (Phase 9:
/// the per-task page-table proof). riscv64: hello lives at
/// 0x83000000; x86_64: hello lives at 0x400000.
#[cfg(target_arch = "riscv64")]
pub const HELLO_SLOT_ADDR: usize = 0x8300_0000;
/// Hello's slot — the address the `fault` builtin reads (Phase 9:
/// the per-task page-table proof). riscv64: hello lives at
/// 0x83000000; x86_64: hello lives at 0x400000.
#[cfg(not(target_arch = "riscv64"))]
pub const HELLO_SLOT_ADDR: usize = 0x400000;

/// Split a line into its first word and the rest: `"echo a  b"`
/// gives `("echo", "a  b")` — the rest keeps its inner spacing (so
/// `echo` reproduces it) but loses the leading whitespace. Empty
/// input gives `("", "")`.
pub fn split_command(line: &str) -> (&str, &str) {
    let line = line.trim_start();
    let end = line
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(line.len());
    (&line[..end], line[end..].trim_start())
}

/// Drain this task's mailbox with `msg_try_recv`, printing each
/// message as `ipc: <msg>` on its own line, then re-print the
/// prompt and the line typed so far (the message print moved the
/// cursor to a fresh line, so the editing context is restored).
/// `line` is the partial line already typed. Returns true when
/// anything was printed.
///
/// Called from [`read_line`]'s poll loop, on every empty read —
/// the shell's mailbox is checked as often as the keyboard is.
/// A return longer than the buffer can never come from the real
/// kernel (it only copies what fits, and a too-small buffer is
/// `-EINVAL`, not a short read); the guard stops the drain
/// instead of slicing past the buffer if a backend ever reports
/// one anyway.
fn drain_ipc(sys: &mut Syscalls, line: &[u8]) -> bool {
    let mut buf = [0u8; rustos_ipc::MAX_MSG_LEN];
    let mut printed = false;
    loop {
        match sys.msg_try_recv(&mut buf) {
            Ok(n) if n <= buf.len() => {
                if !printed && !line.is_empty() {
                    // The partial line is already echoed on this
                    // row: move to a fresh one before printing.
                    let _ = sys.write(FD_STDOUT, b"\n");
                }
                let msg = core::str::from_utf8(&buf[..n]).unwrap_or("<non-utf8>");
                uprintln!(sys, "ipc: {}", msg);
                printed = true;
            }
            _ => break,
        }
    }
    if printed {
        uprint!(
            sys,
            "{}{}",
            PROMPT,
            core::str::from_utf8(line).unwrap_or("")
        );
    }
    printed
}

/// Read one line from stdin into `line`, echoing as it goes.
/// Returns the line length (without the terminator).
///
/// Polls one byte at a time and yields on every empty read, so the
/// shell never spins the CPU while waiting for a keystroke and
/// never blocks the other tasks. A read error other than `-EAGAIN`
/// is treated the same way (yield and retry): the real kernel only
/// ever returns `-EAGAIN` here, and a transient error must not kill
/// the session.
fn read_line(sys: &mut Syscalls, line: &mut [u8; MAX_LINE]) -> usize {
    let mut len = 0usize;
    let mut one = [0u8; 1];
    loop {
        match sys.read(FD_STDIN, &mut one) {
            Ok(1) => {
                let b = one[0];
                match b {
                    b'\r' | b'\n' => {
                        // Enter: echo CRLF (what a serial terminal
                        // expects) and hand the line back.
                        let _ = sys.write(FD_STDOUT, b"\r\n");
                        return len;
                    }
                    0x08 | 0x7f => {
                        // Backspace / DEL: erase the last character
                        // and rub it out on screen.
                        if len > 0 {
                            len -= 1;
                            let _ = sys.write(FD_STDOUT, b"\x08 \x08");
                        }
                    }
                    0x20..=0x7e => {
                        if len < MAX_LINE {
                            line[len] = b;
                            len += 1;
                            let _ = sys.write(FD_STDOUT, &[b]);
                        }
                        // Line full: ignore the character entirely
                        // (not stored, not echoed).
                    }
                    _ => {} // Control bytes, ESC sequences: ignore.
                }
            }
            // Nothing waiting (or a 0-byte read): drain any IPC
            // messages first (they print on their own lines and
            // the prompt + partial line are re-printed), then
            // give the CPU up and try again.
            _ => {
                drain_ipc(sys, &line[..len]);
                let _ = sys.yield_now();
            }
        }
    }
}

/// Run one command line. Returns `false` when the shell should exit
/// (`exit`), `true` otherwise. `rest` is the unparsed remainder
/// after the command word (see [`split_command`]).
fn run_command(sys: &mut Syscalls, cmd: &str, rest: &str) -> bool {
    match cmd {
        "" => true, // Empty line: just re-prompt.
        "help" => {
            uprintln!(sys, "rustos shell — builtins:");
            uprintln!(sys, "  help          show this help");
            uprintln!(sys, "  echo <text>   print text");
            uprintln!(sys, "  uptime        milliseconds since boot");
            uprintln!(sys, "  msg <pid> <text>  send a message to another task");
            uprintln!(sys, "  ls [path]     list a directory (default /)");
            uprintln!(sys, "  cat <path>    print a file");
            uprintln!(sys, "  write <path> <text>  write text to a file (disk partition)");
            uprintln!(sys, "  uname         print system name");
            uprintln!(sys, "  ping [ip]     ping an address (default 10.0.2.2, the QEMU gateway)");
            uprintln!(sys, "  fault         read hello's slot (per-task page-table proof: faults, kills only this shell)");
            uprintln!(sys, "  clear         clear the screen");
            uprintln!(sys, "  exit          exit the shell (code 0)");
            true
        }
        "echo" => {
            uprintln!(sys, "{}", rest);
            true
        }
        "ls" => {
            // Batch 14: `ls [path]` over the ramdisk root fs. The
            // first word of the rest is the path; no argument
            // lists `/`. Extra words are ignored.
            let (path, _) = split_command(rest);
            let path = if path.is_empty() { None } else { Some(path) };
            rustos_coreutils::ls(sys, path);
            true
        }
        "cat" => {
            // Batch 14: `cat <path>` streams the file to stdout.
            let (path, _) = split_command(rest);
            let path = if path.is_empty() { None } else { Some(path) };
            rustos_coreutils::cat(sys, path);
            true
        }
        "uname" => {
            rustos_coreutils::uname(sys);
            true
        }
        "write" => {
            // Batch 15: `write <path> <text>` — the first word of
            // the rest is the path, the remainder is the text
            // verbatim, spaces included (like `msg`'s text).
            let (path, text) = split_command(rest);
            let path = if path.is_empty() { None } else { Some(path) };
            rustos_coreutils::write(sys, path, text);
            true
        }
        "clear" => {
            rustos_coreutils::clear(sys);
            true
        }
        "ping" => {
            // Phase 7: `ping [ip]` — the first word of the rest
            // is the target; no argument pings the gateway.
            // Extra words are ignored.
            let (target, _) = split_command(rest);
            let target = if target.is_empty() { None } else { Some(target) };
            rustos_coreutils::ping(sys, target);
            true
        }
        "msg" => {
            // `msg <pid> <text>`: send <text> to <pid>'s mailbox
            // (Batch 12). The rest after the pid word is the
            // message verbatim, spaces included. A bad pid or no
            // text is the usage line; a failed send (unknown pid,
            // full mailbox, over-long text) prints the errno.
            let (pid_s, text) = split_command(rest);
            match pid_s.parse::<u32>() {
                Ok(pid) if !text.is_empty() => match sys.msg_send(pid, text.as_bytes()) {
                    Ok(n) => uprintln!(sys, "msg: sent {} bytes to pid {}", n, pid),
                    Err(e) => uprintln!(sys, "msg: {}", e),
                },
                _ => uprintln!(sys, "usage: msg <pid> <text>"),
            }
            true
        }
        "uptime" => {
            match sys.uptime() {
                Ok(ms) => uprintln!(sys, "uptime: {} ms", ms),
                Err(e) => uprintln!(sys, "uptime: {}", e),
            }
            true
        }
        "fault" => {
            // Phase 9: the isolation proof — read hello's slot
            // from sh. Under per-task tables (riscv64) the address
            // is unmapped in this task's root, so the load faults
            // (cause 13), the kernel kills only this shell, and
            // init restarts it — the prompt comes back, hello and
            // the kernel untouched. Under the shared table (x86)
            // the read succeeds and prints the byte: no isolation
            // there, by design. The read is volatile (never
            // optimised away) and skipped in test builds — a host
            // test process has no mapping at that address, and a
            // SIGSEGV in the test binary would prove nothing.
            uprintln!(
                sys,
                "fault: reading {:#x} (hello's slot)...",
                HELLO_SLOT_ADDR
            );
            #[cfg(not(test))]
            {
                let byte = unsafe { core::ptr::read_volatile(HELLO_SLOT_ADDR as *const u8) };
                uprintln!(
                    sys,
                    "fault: read {:#x} — no fault (shared table, no isolation)",
                    byte
                );
            }
            #[cfg(test)]
            uprintln!(sys, "fault: (test build — no read)");
            true
        }
        "exit" => false,
        other => {
            uprintln!(sys, "unknown command: {} (type `help`)", other);
            true
        }
    }
}

/// The program: prompt, read a line, run it, repeat — until `exit`.
///
/// Returns the exit code [`rustos_libc::start`] passes to the
/// `exit` syscall (always 0: the shell only ever leaves via the
/// `exit` builtin).
pub fn run(sys: &mut Syscalls) -> i32 {
    let mut line = [0u8; MAX_LINE];
    loop {
        uprint!(sys, "{}", PROMPT);
        let len = read_line(sys, &mut line);
        let text = core::str::from_utf8(&line[..len]).unwrap_or("");
        let (cmd, rest) = split_command(text);
        if !run_command(sys, cmd, rest) {
            return 0;
        }
    }
}

/// The program's `main`, as [`rustos_libc::start`] calls it: build
/// the syscall layer on the default backend ([`default_backend()`]) and run.
pub fn main() -> i32 {
    let mut backend = default_backend();
    let mut sys = Syscalls::new(&mut backend);
    run(&mut sys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use rustos_libc::{
        MockBackend, SyscallBackend, FD_STDERR, SYS_MSG_RECV, SYS_MSG_SEND, SYS_MSG_TRY_RECV,
        SYS_WRITE,
    };

    /// Drive `run` through a mock with a whole typed session queued
    /// on stdin, then hand the mock back for assertions. Writes
    /// report their full length (`default_return` 4096), so the
    /// mock captures the whole session output; reads deliver the
    /// queued bytes one at a time (the shell reads a 1-byte buffer).
    /// The session must end with `exit` — the shell loops forever
    /// otherwise.
    fn run_session(input: &[u8]) -> (MockBackend, i32) {
        let mut mock = MockBackend::new();
        mock.default_return = 4096;
        mock.push_input(input);
        let code = {
            let mut sys = Syscalls::new(&mut mock);
            run(&mut sys)
        };
        (mock, code)
    }

    #[test]
    fn session_help_echo_unknown_and_exit() {
        let (mock, code) = run_session(b"help\recho hello world\recho\rbogus\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        // One prompt per line, in order.
        assert_eq!(out.matches(PROMPT).count(), 5, "output: {out}");
        // Help lists every builtin.
        assert!(out.contains("rustos shell — builtins:"), "output: {out}");
        assert!(out.contains("echo <text>"), "output: {out}");
        assert!(out.contains("uptime"), "output: {out}");
        // Batch 14: the coreutils builtins are listed too.
        assert!(out.contains("ls [path]"), "output: {out}");
        assert!(out.contains("cat <path>"), "output: {out}");
        assert!(out.contains("uname"), "output: {out}");
        assert!(out.contains("ping [ip]"), "output: {out}");
        assert!(out.contains("clear"), "output: {out}");
        // echo reproduces its arguments (inner spacing kept):
        // the typed line echoes, then the command prints it.
        assert!(out.contains("hello world\r\nhello world\n"), "output: {out}");
        // echo with no arguments prints an empty line: the typed
        // "echo", Enter, then a bare newline before the prompt.
        assert!(out.contains("echo\r\n\nrustos> "), "output: {out}");
        // Unknown commands are reported, not fatal.
        assert!(
            out.contains("unknown command: bogus (type `help`)"),
            "output: {out}"
        );
        // Input was always ready, so the shell never needed to yield.
        assert_eq!(mock.calls_for(SYS_YIELD).len(), 0);
    }

    #[test]
    fn session_ping_dispatches_to_coreutils() {
        // The mock answers every syscall with `default_return`
        // (4096), so the ping "RTT" is 4096 ms — the point here
        // is the dispatch and the output shape, not the network:
        // `ping` with no argument pings the gateway, `ping <ip>`
        // pings that address, and both print the reply line.
        use rustos_libc::SYS_PING;
        let (mock, code) = run_session(b"ping\rping 10.0.2.2\rping 8.8.8.8\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("reply from 10.0.2.2: time=4096 ms"), "output: {out}");
        assert!(out.contains("reply from 8.8.8.8: time=4096 ms"), "output: {out}");
        let calls = mock.calls_for(SYS_PING);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].a0, 0x0a000202);
        assert_eq!(calls[1].a0, 0x0a000202);
        assert_eq!(calls[2].a0, 0x08080808);
    }

    #[test]
    fn session_fault_prints_intent_and_keeps_running() {
        // Phase 9: `fault` announces the read it is about to do
        // (hello's slot) and, in a test build, skips the read
        // itself — a host test process has no mapping there, and
        // a SIGSEGV would prove nothing. The shell stays alive
        // after it (on the box the read faults and init restarts
        // the shell instead — the test only pins the dispatch and
        // the announcement, not the fault).
        let (mock, code) = run_session(b"fault\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(
            out.contains("fault: reading 0x83000000 (hello's slot)...")
                || out.contains("fault: reading 0x400000 (hello's slot)..."),
            "output: {out}"
        );
        assert!(out.contains("fault: (test build — no read)"), "output: {out}");
        assert!(out.contains("fault"), "output: {out}");
    }

    #[test]
    fn session_ping_bad_address_prints_usage() {
        let (mock, code) = run_session(b"ping 10.0.2.256\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("usage: ping [ip]"), "output: {out}");
    }

    /// Like [`run_session`], but the caller scripts the file
    /// syscalls first (Batch 14): `open_fds` / `file_reads` on the
    /// mock model the kernel's ramdisk answers for `ls` / `cat`.
    fn run_session_with_files(
        input: &[u8],
        setup: impl FnOnce(&mut MockBackend),
    ) -> (MockBackend, i32) {
        let mut mock = MockBackend::new();
        mock.default_return = 4096;
        mock.push_input(input);
        setup(&mut mock);
        let code = {
            let mut sys = Syscalls::new(&mut mock);
            run(&mut sys)
        };
        (mock, code)
    }

    #[test]
    fn session_ls_lists_the_root_sorted() {
        // Batch 14: `ls` opens `/` with O_DIRECTORY, reads one
        // line per entry, and prints them sorted.
        let (mock, code) = run_session_with_files(b"ls\rexit\r", |m| {
            m.push_open_fd(3);
            m.push_file_read(b"hello.txt\n");
            m.push_file_read(b"etc/\n");
            m.push_file_read(b"README.txt\n");
        });
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert_eq!(out.matches(PROMPT).count(), 2, "output: {out}");
        assert!(
            out.contains("README.txt\netc/\nhello.txt\n"),
            "output: {out}"
        );
        assert_eq!(mock.open_paths, vec![b"/".to_vec()]);
    }

    #[test]
    fn session_ls_missing_and_file() {
        // Batch 14: a missing path reports it; a file prints just
        // its basename (Unix behaviour).
        let (mock, code) = run_session_with_files(b"ls /nope\rls /hello.txt\rexit\r", |m| {
            m.push_open_fd(-2);
            m.push_open_fd(-20);
        });
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(
            out.contains("ls: /nope: No such file or directory"),
            "output: {out}"
        );
        assert!(out.contains("\r\nhello.txt\n"), "output: {out}");
    }

    #[test]
    fn session_cat_prints_a_file() {
        // Batch 14: `cat` streams the file to stdout verbatim.
        let (mock, code) = run_session_with_files(b"cat /hello.txt\rexit\r", |m| {
            m.push_open_fd(3);
            m.push_file_read(b"Hello from RustOS!\n");
        });
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("\r\nHello from RustOS!\n"), "output: {out}");
        assert_eq!(mock.open_paths, vec![b"/hello.txt".to_vec()]);
    }

    #[test]
    fn session_cat_missing_and_usage() {
        // Batch 14: no argument is the usage line; a missing file
        // reports it.
        let (mock, code) = run_session_with_files(b"cat\rcat /nope\rexit\r", |m| {
            m.push_open_fd(-2);
        });
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("usage: cat <path>"), "output: {out}");
        assert!(
            out.contains("cat: /nope: No such file or directory"),
            "output: {out}"
        );
    }

    #[test]
    fn session_uname_and_clear() {
        // Batch 14: `uname` prints the static line; `clear` writes
        // the erase-display sequence.
        let (mock, code) = run_session(b"uname\rclear\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("RustOS 0.1.0 x86_64 rustos\n"), "output: {out}");
        assert!(out.contains("\x1b[2J\x1b[H"), "output: {out}");
    }

    #[test]
    fn session_write_dispatches_with_path_and_verbatim_text() {
        // Batch 15: `write <path> <text>` splits like `msg` — the
        // first word is the path, the rest is the text verbatim
        // (spaces included) — opens O_WRONLY|O_CREAT|O_TRUNC and
        // closes the fd. The session mock returns 4096 for the
        // file write, so coreutils (correctly) reports a short
        // write in the output; the byte-exact write is covered by
        // rustos-coreutils' own tests, where the return is
        // controllable. This test checks the shell's dispatch.
        let (mock, code) = run_session_with_files(
            b"write /note.txt hello rustos world\rwrite\rwrite /x\rexit\r",
            |m| {
                m.push_open_fd(3);
            },
        );
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(!out.contains("unknown command"), "output: {out}");
        assert_eq!(mock.open_paths, vec![b"/note.txt".to_vec()]);
        assert_eq!(mock.calls_for(rustos_libc::SYS_OPEN).len(), 1);
        assert_eq!(
            mock.calls_for(rustos_libc::SYS_OPEN)[0].a1,
            (rustos_libc::O_WRONLY | rustos_libc::O_CREAT | rustos_libc::O_TRUNC) as u64
        );
        assert_eq!(mock.calls_for(rustos_libc::SYS_CLOSE).len(), 1);
        assert_eq!(mock.calls_for(rustos_libc::SYS_CLOSE)[0].a0, 3);
        // No path, or no text, is the usage line (twice).
        assert_eq!(
            out.matches("usage: write <path> <text>").count(),
            2,
            "output: {out}"
        );
        // Help lists the new builtin.
        let (mock, _) = run_session(b"help\rexit\r");
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("write <path> <text>"), "output: {out}");
    }

    #[test]
    fn backspace_and_del_erase_the_last_character() {
        // "helpx", DEL, "lo" -> "helplo"; "ab", BS, "c" -> "ac".
        let (mock, code) = run_session(b"echo helpx\x7flo\recho ab\x08c\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        // The command output proves the edit: "helplo" and "ac"
        // (the raw keystrokes stay in the stream — the typed
        // "helpx" echoes before DEL erases it on screen — so the
        // output lines, not the absence of "helpx", are the check).
        assert!(out.contains("\r\nhelplo\n"), "output: {out}");
        assert!(out.contains("\r\nac\n"), "output: {out}");
        // The rub-out sequence went out once per erased character.
        assert_eq!(out.matches("\x08 \x08").count(), 2, "output: {out}");
    }

    #[test]
    fn empty_line_just_reprompts() {
        let (mock, code) = run_session(b"\r\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert_eq!(out.matches(PROMPT).count(), 3, "output: {out}");
        assert!(!out.contains("unknown command"), "output: {out}");
    }

    #[test]
    fn line_too_long_ignores_the_overflow() {
        // "echo " + 300 x's: the line holds 256 bytes, so 251 x's
        // are stored (and echoed as typed); the rest are ignored.
        let mut input = Vec::from(b"echo ".as_slice());
        input.extend(core::iter::repeat(b'x').take(300));
        input.extend_from_slice(b"\rexit\r");
        let (mock, code) = run_session(&input);
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        // 251 x's echoed as typed + 251 x's printed by echo + the
        // one x in the echoed "exit".
        assert_eq!(out.matches('x').count(), 251 + 251 + 1, "output: {out}");
    }

    #[test]
    fn uptime_prints_the_kernel_milliseconds() {
        // default_return 4096 doubles as the uptime value here.
        let (mock, code) = run_session(b"uptime\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("uptime: 4096 ms"), "output: {out}");
    }

    #[test]
    fn split_command_keeps_the_rest_intact() {
        assert_eq!(split_command("echo hi"), ("echo", "hi"));
        assert_eq!(split_command("  echo   a  b "), ("echo", "a  b "));
        assert_eq!(split_command("exit"), ("exit", ""));
        assert_eq!(split_command(""), ("", ""));
        assert_eq!(split_command("   "), ("", ""));
        assert_eq!(split_command("help"), ("help", ""));
    }

    /// One read step in the scripted backend below.
    #[derive(Clone, Debug)]
    enum ReadStep {
        /// The read comes back `-EAGAIN`: the shell must yield and
        /// retry, not spin and not die.
        Again,
        /// Deliver these bytes, one per read call.
        Text(Vec<u8>),
    }

    /// A backend whose reads follow a script, for the EAGAIN path
    /// the plain mock cannot express (it cannot refill stdin
    /// mid-run). Writes are captured; `SYS_UPTIME` returns
    /// `uptime_ms`; `SYS_YIELD` is counted; `SYS_MSG_SEND`
    /// records the (dst pid, payload) and reports the byte count;
    /// `SYS_MSG_RECV` / `SYS_MSG_TRY_RECV` deliver from
    /// `ipc_inbox` (whole message only — a too-small buffer is
    /// `-EINVAL` and the message stays queued) or `-EAGAIN` when
    /// it is empty; everything else returns `default_return`.
    struct ScriptedBackend {
        reads: VecDeque<ReadStep>,
        pub output: Vec<u8>,
        pub yields: usize,
        pub uptime_ms: u64,
        default_return: i64,
        /// `(dst pid, payload)` passed to `SYS_MSG_SEND`.
        pub ipc_sent: Vec<(u32, Vec<u8>)>,
        /// Messages waiting in this task's mailbox, for
        /// `SYS_MSG_RECV` / `SYS_MSG_TRY_RECV`.
        pub ipc_inbox: VecDeque<Vec<u8>>,
    }

    impl ScriptedBackend {
        fn new(steps: Vec<ReadStep>) -> Self {
            Self {
                reads: steps.into(),
                output: Vec::new(),
                yields: 0,
                uptime_ms: 0,
                default_return: 4096,
                ipc_sent: Vec::new(),
                ipc_inbox: VecDeque::new(),
            }
        }

        /// Queue one message for the next `SYS_MSG_RECV` /
        /// `SYS_MSG_TRY_RECV` calls to deliver.
        fn push_ipc(&mut self, msg: &[u8]) {
            self.ipc_inbox.push_back(msg.to_vec());
        }
    }

    impl SyscallBackend for ScriptedBackend {
        fn syscall(&mut self, number: u64, a0: u64, a1: u64, a2: u64) -> i64 {
            match number {
                SYS_WRITE if a0 == FD_STDOUT || a0 == FD_STDERR => {
                    let n = (a2 as usize).min(4096);
                    let bytes = unsafe { core::slice::from_raw_parts(a1 as *const u8, n) };
                    self.output.extend_from_slice(bytes);
                    n as i64
                }
                SYS_READ => match self.reads.pop_front() {
                    Some(ReadStep::Again) => -11,
                    Some(ReadStep::Text(mut bytes)) => {
                        let n = (a2 as usize).min(bytes.len());
                        let buf = unsafe { core::slice::from_raw_parts_mut(a1 as *mut u8, n) };
                        buf.copy_from_slice(&bytes[..n]);
                        bytes.drain(..n);
                        if !bytes.is_empty() {
                            self.reads.push_front(ReadStep::Text(bytes));
                        }
                        n as i64
                    }
                    None => -11,
                },
                SYS_UPTIME => self.uptime_ms as i64,
                SYS_YIELD => {
                    self.yields += 1;
                    0
                }
                SYS_MSG_SEND => {
                    let n = (a2 as usize).min(1024);
                    let bytes = unsafe { core::slice::from_raw_parts(a1 as *const u8, n) };
                    self.ipc_sent.push((a0 as u32, bytes.to_vec()));
                    a2 as i64
                }
                SYS_MSG_RECV | SYS_MSG_TRY_RECV => {
                    // Whole-message delivery, like the kernel:
                    // a too-small buffer is -EINVAL and the
                    // message stays queued; an empty inbox is
                    // -EAGAIN.
                    match self.ipc_inbox.front() {
                        None => -11,
                        Some(msg) if msg.len() > a1 as usize => -22,
                        Some(msg) => {
                            let msg = msg.clone();
                            self.ipc_inbox.pop_front();
                            let buf =
                                unsafe { core::slice::from_raw_parts_mut(a0 as *mut u8, msg.len()) };
                            buf.copy_from_slice(&msg);
                            msg.len() as i64
                        }
                    }
                }
                _ => self.default_return,
            }
        }
    }

    #[test]
    fn eagain_yields_and_retries_instead_of_spinning() {
        // Nothing waiting, then "exit\r" arrives a step later: the
        // shell yields exactly once on the empty read and then
        // processes the line. The empty read also drains the IPC
        // mailbox (Batch 12) — with nothing queued, nothing
        // prints and the session is unchanged.
        let mut backend = ScriptedBackend::new(vec![
            ReadStep::Again,
            ReadStep::Text(b"exit\r".to_vec()),
        ]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        assert_eq!(backend.yields, 1);
        let out = String::from_utf8_lossy(&backend.output);
        assert_eq!(out.matches(PROMPT).count(), 1, "output: {out}");
        assert!(!out.contains("ipc:"), "output: {out}");
    }

    #[test]
    fn ipc_message_prints_while_waiting_and_reprints_the_line() {
        // Batch 12: the shell types "ec", then an empty read
        // drains a queued IPC message — it prints on its own
        // line and the prompt + the partial line are re-printed —
        // then "ho\r" completes "echo" and the session exits.
        let mut backend = ScriptedBackend::new(vec![
            ReadStep::Text(b"ec".to_vec()),
            ReadStep::Again,
            ReadStep::Text(b"ho\r".to_vec()),
            ReadStep::Text(b"exit\r".to_vec()),
        ]);
        backend.push_ipc(b"hello from pid 2");
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(
            out.contains("rustos> ec\nipc: hello from pid 2\nrustos> echo"),
            "output: {out}"
        );
        // The message was delivered exactly once.
        assert_eq!(out.matches("ipc: hello from pid 2").count(), 1, "output: {out}");
    }

    #[test]
    fn ipc_drain_delivers_every_queued_message() {
        // Two messages queued: both print, in order, before the
        // shell yields and the session exits.
        let mut backend = ScriptedBackend::new(vec![
            ReadStep::Again,
            ReadStep::Text(b"exit\r".to_vec()),
        ]);
        backend.push_ipc(b"one");
        backend.push_ipc(b"two");
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(out.contains("ipc: one\nipc: two\n"), "output: {out}");
        // Nothing typed yet, so no leading blank line and the
        // prompt is re-printed once after the drain.
        assert!(out.contains("rustos> ipc: one"), "output: {out}");
    }

    #[test]
    fn msg_builtin_sends_to_a_pid() {
        // `msg 2 hello there`: the text after the pid word is the
        // message verbatim, spaces included; the send is recorded
        // and the byte count is reported.
        let mut backend = ScriptedBackend::new(vec![ReadStep::Text(
            b"msg 2 hello there\rexit\r".to_vec(),
        )]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        assert_eq!(backend.ipc_sent, vec![(2, b"hello there".to_vec())]);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(out.contains("msg: sent 11 bytes to pid 2"), "output: {out}");
    }

    #[test]
    fn msg_builtin_usage_on_bad_args() {
        // No pid, a non-numeric pid, and no text are all the
        // usage line — and no send is recorded for any of them.
        let mut backend = ScriptedBackend::new(vec![ReadStep::Text(
            b"msg\rmsg abc hi\rmsg 2\rexit\r".to_vec(),
        )]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        assert!(backend.ipc_sent.is_empty());
        let out = String::from_utf8_lossy(&backend.output);
        assert_eq!(out.matches("usage: msg <pid> <text>").count(), 3, "output: {out}");
    }

    #[test]
    fn constants_are_sane() {
        assert_eq!(PROMPT, "rustos> ");
        assert_eq!(MAX_LINE, 256);
    }

    /// The kernel/`_start` handshake (see `src/bin/sh.rs` and
    /// `rustos_kernel::userspace`): the kernel writes a 16-byte
    /// [`StartInfo`] at the initial user `rsp` (the sh slot's
    /// `USER_STACK_TOP - 24` = 0xbfffe8, 8 mod 16) and `_start`
    /// reads it from `[rsp]`. This pins the layout both sides must
    /// agree on — heap base at offset 0, heap size at offset 8 —
    /// and the write/read round-trip through a fake stack.
    ///
    /// The layout is what broke hello on the 2026-11-22 live boot:
    /// `_start` was then a plain Rust function whose prologue moved
    /// `rsp` 0x28 first, so it read 40 bytes below the real
    /// `StartInfo`. `_start` is naked here (as in hello now), so
    /// the read happens at the true entry `rsp`; this test keeps
    /// the layout half of the agreement pinned.
    #[test]
    fn start_info_layout_is_the_kernel_handshake() {
        use core::mem::{offset_of, size_of};
        use rustos_libc::StartInfo;

        assert_eq!(size_of::<StartInfo>(), 16);
        assert_eq!(offset_of!(StartInfo, heap_base), 0);
        assert_eq!(offset_of!(StartInfo, heap_size), 8);
        // The sh slot's initial rsp: 8 mod 16, with the 16-byte
        // StartInfo below the stack top and 8 bytes of slack
        // above it.
        let rsp: u64 = 0xC00000 - 24;
        assert_eq!(rsp, 0xbfff_e8);
        assert_eq!(rsp % 16, 8);
        assert_eq!(rsp + 16, 0xbfff_f8);
        assert!(rsp + 16 <= 0xC00000);
        // Write it the way the kernel does (`ptr::write` at
        // [rsp]) and read it back the way `_start` does
        // (`[rsp]`, `[rsp + 8]`).
        let mut stack = [0u8; 32];
        let at = stack.as_mut_ptr();
        unsafe {
            core::ptr::write(
                at as *mut StartInfo,
                StartInfo::new(0x110_0000 as *mut u8, 0x10000),
            );
            let base = core::ptr::read(at as *const u64);
            let size = core::ptr::read(at.add(8) as *const u64);
            assert_eq!(base, 0x110_0000);
            assert_eq!(size, 0x10000);
        }
    }
}
