//! `rustos-sh` — the RustOS userspace shell (Batch 9).
//!
//! A real interactive shell running in ring 3 as a scheduled task:
//! it prints a prompt (`rustos> `), reads lines from the keyboard
//! via the `read` syscall (fd 0), echoes each character as typed
//! with backspace line editing, and runs builtins (`help`, `echo`,
//! `uptime`, `exit`). It loops until `exit`, then exits 0 — the
//! kernel keeps running (worker + uptime continue, as in Batch 8).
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
            // Nothing waiting (or a 0-byte read): give the CPU up
            // and try again.
            _ => {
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
            uprintln!(sys, "  exit          exit the shell (code 0)");
            true
        }
        "echo" => {
            uprintln!(sys, "{}", rest);
            true
        }
        "uptime" => {
            match sys.uptime() {
                Ok(ms) => uprintln!(sys, "uptime: {} ms", ms),
                Err(e) => uprintln!(sys, "uptime: {}", e),
            }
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
    use rustos_libc::{MockBackend, SyscallBackend, FD_STDERR, SYS_WRITE};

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
    /// `uptime_ms`; `SYS_YIELD` is counted; everything else returns
    /// `default_return`.
    struct ScriptedBackend {
        reads: VecDeque<ReadStep>,
        pub output: Vec<u8>,
        pub yields: usize,
        pub uptime_ms: u64,
        default_return: i64,
    }

    impl ScriptedBackend {
        fn new(steps: Vec<ReadStep>) -> Self {
            Self {
                reads: steps.into(),
                output: Vec::new(),
                yields: 0,
                uptime_ms: 0,
                default_return: 4096,
            }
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
                _ => self.default_return,
            }
        }
    }

    #[test]
    fn eagain_yields_and_retries_instead_of_spinning() {
        // Nothing waiting, then "exit\r" arrives a step later: the
        // shell yields exactly once on the empty read and then
        // processes the line.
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
