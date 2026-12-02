//! `rustos-sh` — the RustOS userspace shell (Batch 9).
//!
//! A real interactive shell running in ring 3 as a scheduled task:
//! it prints a prompt (`rustos> `), reads lines from the keyboard
//! via the `read` syscall (fd 0), echoes each character as typed
//! with backspace line editing, and runs builtins (`help`, `echo`,
//! `uptime`, `msg`, `exit`, plus `ls`, `cat`, `uname`, `clear`,
//! `write`, `ping`, `input` from `rustos-coreutils` over the
//! ramdisk root fs — Batch 14). Desktop Phase 1: the line reader
//! also polls `input_poll` (syscall 1005) and translates virtio
//! keyboard events through a US-layout [`Keymap`], so the shell
//! works from a virtio keyboard as well as from serial.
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
//! Desktop Phase 1: the poll loop is dual-source. When the UART
//! read comes back empty, the shell also polls `input_poll`
//! (syscall 1005) for one queued virtio-input event and feeds it
//! through the US-layout [`Keymap`] — so the shell is usable
//! from a virtio keyboard too. Poll order is UART first, then
//! input: the serial shell is the proven path, and keeping it
//! first means existing behaviour is unchanged whenever serial
//! input is waiting. A poll error is ignored (`-ENOSYS` on x86,
//! where there is no virtio-input device — the serial shell
//! still works); only the line discipline below sees the byte.
//!
//! Line editing: printable ASCII is stored and echoed; backspace
//! (0x08, and DEL 0x7f as terminals send it) erases the last
//! character and echoes `"\x08 \x08"`; CR and LF both end the line
//! (a terminal sends CR for Enter; the PS/2 decoder sends LF).
//! Tab inserts a literal tab (the command splitter treats it as
//! whitespace, so `echo<TAB>hi` still runs `echo hi`).
//! Anything else is ignored. There is no Ctrl-C / Ctrl-D: `exit`
//! is the way out.
//!
//! The keymap (see [`Keymap`]): US layout — letters, digits,
//! space, Enter, Backspace (DEL 0x7f), Tab, Shift (both sides,
//! tracked press/release; shifted letters and shifted digit /
//! punctuation rows), Caps Lock (toggles case for letters,
//! XORed with Shift), and the keypad digits / operators
//! (no NumLock tracking — keypad keys always give digits).
//! Arrows, F-keys, Ctrl / Alt / Meta, Esc, and mouse events
//! are read as events but produce no byte. Caps Lock's LED is
//! NOT driven: the driver has `send_status`, but nothing calls
//! it in this phase — the lock state lives only in the shell.

#![cfg_attr(not(test), no_std)]

use rustos_libc::{default_backend, uprint, uprintln, InputEvent, Syscalls};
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

/// evdev event types and key codes (Linux
/// `input-event-codes.h`) — the values
/// `rustos_storage::virtio_input` exposes, repeated here so the
/// shell does not depend on the kernel-side driver crate. Only
/// the codes the keymap uses (or names in tests) are listed.
pub mod evdev {
    /// evdev event types (`EV_*`).
    pub mod ev {
        /// Synchronization (a report boundary).
        pub const SYN: u16 = 0x00;
        /// Key or button press/release.
        pub const KEY: u16 = 0x01;
        /// Relative axis motion.
        pub const REL: u16 = 0x02;
        /// Absolute axis position.
        pub const ABS: u16 = 0x03;
    }

    /// `EV_KEY` codes for ordinary keys (`KEY_*`).
    pub mod key {
        pub const ESC: u16 = 1;
        pub const N1: u16 = 2;
        pub const N2: u16 = 3;
        pub const N3: u16 = 4;
        pub const N4: u16 = 5;
        pub const N5: u16 = 6;
        pub const N6: u16 = 7;
        pub const N7: u16 = 8;
        pub const N8: u16 = 9;
        pub const N9: u16 = 10;
        pub const N0: u16 = 11;
        pub const MINUS: u16 = 12;
        pub const EQUAL: u16 = 13;
        pub const BACKSPACE: u16 = 14;
        pub const TAB: u16 = 15;
        pub const Q: u16 = 16;
        pub const W: u16 = 17;
        pub const E: u16 = 18;
        pub const R: u16 = 19;
        pub const T: u16 = 20;
        pub const Y: u16 = 21;
        pub const U: u16 = 22;
        pub const I: u16 = 23;
        pub const O: u16 = 24;
        pub const P: u16 = 25;
        pub const LEFTBRACE: u16 = 26;
        pub const RIGHTBRACE: u16 = 27;
        pub const ENTER: u16 = 28;
        pub const LEFTCTRL: u16 = 29;
        pub const A: u16 = 30;
        pub const S: u16 = 31;
        pub const D: u16 = 32;
        pub const F: u16 = 33;
        pub const G: u16 = 34;
        pub const H: u16 = 35;
        pub const J: u16 = 36;
        pub const K: u16 = 37;
        pub const L: u16 = 38;
        pub const SEMICOLON: u16 = 39;
        pub const APOSTROPHE: u16 = 40;
        pub const GRAVE: u16 = 41;
        pub const LEFTSHIFT: u16 = 42;
        pub const BACKSLASH: u16 = 43;
        pub const Z: u16 = 44;
        pub const X: u16 = 45;
        pub const C: u16 = 46;
        pub const V: u16 = 47;
        pub const B: u16 = 48;
        pub const N: u16 = 49;
        pub const M: u16 = 50;
        pub const COMMA: u16 = 51;
        pub const DOT: u16 = 52;
        pub const SLASH: u16 = 53;
        pub const RIGHTSHIFT: u16 = 54;
        pub const KPASTERISK: u16 = 55;
        pub const LEFTALT: u16 = 56;
        pub const SPACE: u16 = 57;
        pub const CAPSLOCK: u16 = 58;
        pub const F1: u16 = 59;
        pub const KPMINUS: u16 = 74;
        pub const KP7: u16 = 71;
        pub const KP8: u16 = 72;
        pub const KP9: u16 = 73;
        pub const KP4: u16 = 75;
        pub const KP5: u16 = 76;
        pub const KP6: u16 = 77;
        pub const KPPLUS: u16 = 78;
        pub const KP1: u16 = 79;
        pub const KP2: u16 = 80;
        pub const KP3: u16 = 81;
        pub const KP0: u16 = 82;
        pub const KPDOT: u16 = 83;
        pub const KPENTER: u16 = 96;
        pub const KPSLASH: u16 = 98;
        pub const UP: u16 = 103;
        pub const LEFT: u16 = 105;
        pub const RIGHT: u16 = 106;
        pub const DOWN: u16 = 108;
    }

    /// `EV_KEY` codes for buttons (`BTN_*`, 0x100 and up) — the
    /// keymap never maps these, so a mouse click can never leak
    /// a byte into the line.
    pub mod btn {
        /// First button code; keys are below this.
        pub const MISC: u16 = 0x100;
        pub const LEFT: u16 = 0x110;
    }
}

/// US-layout translation of virtio-input keyboard events to
/// bytes (Desktop Phase 1). Pure — host-tested with events
/// built by hand.
///
/// State: left/right Shift (tracked separately, so holding both
/// and releasing one still leaves Shift on) and Caps Lock
/// (toggled on press, never on release). The LED is NOT driven
/// (see the module docs) — the state lives only here.
///
/// Mapping: letters (Caps Lock XOR Shift decides case), digits
/// and punctuation with their shifted rows (`1`/`!`, `-`/`_`,
/// `;`/`:` …), Space, Enter (newline — the line discipline
/// ends the line on CR or LF), Backspace (DEL 0x7f, what the
/// line discipline already expects), Tab (0x09), and the
/// keypad digits / operators (digits regardless of Shift — no
/// NumLock tracking). Autorepeat (value 2) translates like a
/// press. Everything else — arrows, F-keys, Ctrl / Alt / Meta,
/// Esc, mouse events, non-`EV_KEY` types, button codes at or
/// above `BTN_MISC`, unknown codes — produces no byte (the
/// event is consumed, not an error).
#[derive(Debug, Clone, Copy, Default)]
pub struct Keymap {
    shift_left: bool,
    shift_right: bool,
    caps_lock: bool,
}

impl Keymap {
    /// A fresh keymap: no Shift held, Caps Lock off.
    pub fn new() -> Self {
        Self::default()
    }

    /// True while either Shift key is held.
    pub fn shift(&self) -> bool {
        self.shift_left || self.shift_right
    }

    /// True while Caps Lock is toggled on.
    pub fn caps_lock(&self) -> bool {
        self.caps_lock
    }

    /// Translate one [`InputEvent`] to a byte, or `None` when
    /// the event produces no byte. The event's `kind` tag is
    /// deliberately ignored: a button code is unmapped whatever
    /// device sent it, so a mouse can never type, and a
    /// keyboard event is translated whatever tag the kernel
    /// gave it — only the evdev type/code/value decide.
    pub fn translate(&mut self, ev: &InputEvent) -> Option<u8> {
        use evdev::{ev, key};
        if ev.ev_type != ev::KEY {
            return None;
        }
        match ev.value {
            // Release: only the Shift keys change state.
            0 => {
                match ev.code {
                    key::LEFTSHIFT => self.shift_left = false,
                    key::RIGHTSHIFT => self.shift_right = false,
                    _ => {}
                }
                None
            }
            // Press (1) or autorepeat (2): modifiers change
            // state, everything else maps to a byte.
            1 | 2 => match ev.code {
                key::LEFTSHIFT => {
                    self.shift_left = true;
                    None
                }
                key::RIGHTSHIFT => {
                    self.shift_right = true;
                    None
                }
                key::CAPSLOCK => {
                    self.caps_lock = !self.caps_lock;
                    None
                }
                code => self.map_key(code),
            },
            // Any other value is not a press or a release.
            _ => None,
        }
    }

    /// One key code to its byte, given the current Shift /
    /// Caps Lock state. `None` for keys with no byte.
    fn map_key(&self, code: u16) -> Option<u8> {
        use evdev::key;
        let shift = self.shift();
        // Letters: Caps Lock inverts case, Shift inverts it back.
        let letter = |lower: u8| -> u8 {
            if shift ^ self.caps_lock {
                lower - b'a' + b'A'
            } else {
                lower
            }
        };
        Some(match code {
            key::Q => letter(b'q'),
            key::W => letter(b'w'),
            key::E => letter(b'e'),
            key::R => letter(b'r'),
            key::T => letter(b't'),
            key::Y => letter(b'y'),
            key::U => letter(b'u'),
            key::I => letter(b'i'),
            key::O => letter(b'o'),
            key::P => letter(b'p'),
            key::A => letter(b'a'),
            key::S => letter(b's'),
            key::D => letter(b'd'),
            key::F => letter(b'f'),
            key::G => letter(b'g'),
            key::H => letter(b'h'),
            key::J => letter(b'j'),
            key::K => letter(b'k'),
            key::L => letter(b'l'),
            key::Z => letter(b'z'),
            key::X => letter(b'x'),
            key::C => letter(b'c'),
            key::V => letter(b'v'),
            key::B => letter(b'b'),
            key::N => letter(b'n'),
            key::M => letter(b'm'),
            // Digit row, with the shifted symbols.
            key::N1 => if shift { b'!' } else { b'1' },
            key::N2 => if shift { b'@' } else { b'2' },
            key::N3 => if shift { b'#' } else { b'3' },
            key::N4 => if shift { b'$' } else { b'4' },
            key::N5 => if shift { b'%' } else { b'5' },
            key::N6 => if shift { b'^' } else { b'6' },
            key::N7 => if shift { b'&' } else { b'7' },
            key::N8 => if shift { b'*' } else { b'8' },
            key::N9 => if shift { b'(' } else { b'9' },
            key::N0 => if shift { b')' } else { b'0' },
            // Punctuation, with the shifted rows.
            key::MINUS => if shift { b'_' } else { b'-' },
            key::EQUAL => if shift { b'+' } else { b'=' },
            key::LEFTBRACE => if shift { b'{' } else { b'[' },
            key::RIGHTBRACE => if shift { b'}' } else { b']' },
            key::SEMICOLON => if shift { b':' } else { b';' },
            key::APOSTROPHE => if shift { b'"' } else { b'\'' },
            key::GRAVE => if shift { b'~' } else { b'`' },
            key::BACKSLASH => if shift { b'|' } else { b'\\' },
            key::COMMA => if shift { b'<' } else { b',' },
            key::DOT => if shift { b'>' } else { b'.' },
            key::SLASH => if shift { b'?' } else { b'/' },
            // Control keys.
            key::ENTER | key::KPENTER => b'\n',
            key::BACKSPACE => 0x7f,
            key::TAB => b'\t',
            key::SPACE => b' ',
            // Keypad digits and operators: digits whatever the
            // Shift state (no NumLock tracking — see the module
            // docs).
            key::KP7 => b'7',
            key::KP8 => b'8',
            key::KP9 => b'9',
            key::KP4 => b'4',
            key::KP5 => b'5',
            key::KP6 => b'6',
            key::KP1 => b'1',
            key::KP2 => b'2',
            key::KP3 => b'3',
            key::KP0 => b'0',
            key::KPDOT => b'.',
            key::KPMINUS => b'-',
            key::KPPLUS => b'+',
            key::KPSLASH => b'/',
            key::KPASTERISK => b'*',
            _ => return None,
        })
    }
}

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

/// Feed one byte into the line being edited, with the shell's
/// line discipline: CR / LF ends the line (echoing CRLF, what a
/// serial terminal expects); Backspace / DEL erases the last
/// character and rubs it out on screen; Tab and printable ASCII
/// are stored and echoed (a full line ignores the character
/// entirely); anything else is ignored. Returns `Some(len)` to
/// keep reading, `None` when the line is complete. Shared by
/// the UART path and the virtio-keyboard path, so both sources
/// get the same discipline.
fn feed_byte(sys: &mut Syscalls, line: &mut [u8; MAX_LINE], mut len: usize, b: u8) -> Option<usize> {
    match b {
        b'\r' | b'\n' => {
            let _ = sys.write(FD_STDOUT, b"\r\n");
            None
        }
        0x08 | 0x7f => {
            if len > 0 {
                len -= 1;
                let _ = sys.write(FD_STDOUT, b"\x08 \x08");
            }
            Some(len)
        }
        0x09 | 0x20..=0x7e => {
            if len < MAX_LINE {
                line[len] = b;
                len += 1;
                let _ = sys.write(FD_STDOUT, &[b]);
            }
            // Line full: ignore the character entirely (not
            // stored, not echoed).
            Some(len)
        }
        _ => Some(len), // Control bytes, ESC sequences: ignore.
    }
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
///
/// Dual source (Desktop Phase 1): the UART read comes first; when
/// it comes back empty, one queued virtio-input event is polled
/// (`input_poll`) and, when the [`Keymap`] turns it into a byte,
/// that byte goes through the same [`feed_byte`] discipline.
/// `keymap` lives in [`run`] so Shift / Caps Lock state survives
/// across lines. A poll error (`-ENOSYS` on x86, where there is
/// no virtio-input device) is ignored — the serial shell still
/// works.
fn read_line(sys: &mut Syscalls, line: &mut [u8; MAX_LINE], keymap: &mut Keymap) -> usize {
    let mut len = 0usize;
    let mut one = [0u8; 1];
    loop {
        match sys.read(FD_STDIN, &mut one) {
            Ok(1) => {
                match feed_byte(sys, line, len, one[0]) {
                    Some(n) => len = n,
                    None => return len,
                }
            }
            // Nothing waiting (or a 0-byte read): try the
            // virtio keyboard, drain any IPC messages (they
            // print on their own lines and the prompt + partial
            // line are re-printed), then give the CPU up and
            // try again.
            _ => {
                if let Ok(Some(ev)) = sys.input_poll() {
                    if let Some(b) = keymap.translate(&ev) {
                        match feed_byte(sys, line, len, b) {
                            Some(n) => len = n,
                            None => return len,
                        }
                    }
                }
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
            uprintln!(sys, "  input [count] print input events (default 10, up to 64, 2 s window)");
            uprintln!(sys, "  rect <x> <y> <w> <h> <color>  submit a solid-color surface to the compositor");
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
        "input" => {
            // Desktop Phase 1: `input [count]` — the first
            // word of the rest is the count; no argument
            // prints the default 10. Extra words are ignored.
            let (count, _) = split_command(rest);
            let count = if count.is_empty() { None } else { Some(count) };
            rustos_coreutils::input(sys, count);
            true
        }
        "rect" => {
            // Desktop Phase 2: `rect <x> <y> <w> <h> <color>` —
            // submit a solid-colour surface to the compositor
            // (see `rustos-coreutils::rect`). The rest is split
            // into words; the builtin itself checks the count.
            let mut words = [""; 5];
            let mut n = 0usize;
            let mut rest = rest;
            while n < 5 {
                let (word, tail) = split_command(rest);
                if word.is_empty() {
                    break;
                }
                words[n] = word;
                n += 1;
                rest = tail;
            }
            rustos_coreutils::rect(sys, &words[..n]);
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
    // The keymap lives here, not in `read_line`, so Shift /
    // Caps Lock state survives across lines (a Shift held over
    // Enter still applies to the next line's first key).
    let mut keymap = Keymap::new();
    loop {
        uprint!(sys, "{}", PROMPT);
        let len = read_line(sys, &mut line, &mut keymap);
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
        MockBackend, SyscallBackend, FD_STDERR, SYS_INPUT_POLL, SYS_MSG_RECV, SYS_MSG_SEND,
        SYS_MSG_TRY_RECV, SYS_WRITE,
    };
    use rustos_libc::{INPUT_KIND_KEYBOARD, INPUT_KIND_MOUSE};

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
        // Desktop Phase 1: the input diagnostic is listed too.
        assert!(out.contains("input [count]"), "output: {out}");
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
    fn session_rect_dispatches_to_coreutils() {
        // Desktop Phase 2: `rect 100 100 200 150 red` submits a
        // surface (the mock answers every syscall with
        // `default_return` 4096, so the printed id is 4096) and
        // `rect` with bad args prints the usage line — the point
        // is the dispatch and the output shape, not the display.
        use rustos_libc::SYS_SURFACE_SUBMIT;
        let (mock, code) =
            run_session(b"rect 100 100 200 150 red\rrect 1 2 3\rrect 1 1 1 1 pink\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(
            out.contains("rect: surface 4096 (200x150 at 100,100)"),
            "output: {out}"
        );
        assert!(out.contains("usage: rect <x> <y> <w> <h> <color>"), "output: {out}");
        assert!(out.contains("rect: unknown color 'pink'"), "output: {out}");
        let calls = mock.calls_for(SYS_SURFACE_SUBMIT);
        assert_eq!(calls.len(), 1, "only the good rect traps");
        assert_eq!(calls[0].a0, 0, "id 0 allocates");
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
    /// it is empty; `SYS_INPUT_POLL` delivers from `input_events`
    /// (one event per call, its 12 bytes into the caller's
    /// buffer) or `-EAGAIN` when it is empty — or `input_poll_error`
    /// when set (e.g. `-ENOSYS`, the x86 answer with no input
    /// device); everything else returns `default_return`.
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
        /// Input events waiting for `SYS_INPUT_POLL`, in order.
        pub input_events: VecDeque<InputEvent>,
        /// When set, every `SYS_INPUT_POLL` returns this errno.
        pub input_poll_error: Option<i64>,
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
                input_events: VecDeque::new(),
                input_poll_error: None,
            }
        }

        /// Queue one message for the next `SYS_MSG_RECV` /
        /// `SYS_MSG_TRY_RECV` calls to deliver.
        fn push_ipc(&mut self, msg: &[u8]) {
            self.ipc_inbox.push_back(msg.to_vec());
        }

        /// Queue one input event for the next `SYS_INPUT_POLL`
        /// call to deliver.
        fn push_input_event(&mut self, ev: InputEvent) {
            self.input_events.push_back(ev);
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
                SYS_INPUT_POLL => {
                    // input_poll(buf, len): the buffer is a0,
                    // the length a1 — NOT the read(fd, buf, len)
                    // shape, where the buffer is a1.
                    if let Some(e) = self.input_poll_error {
                        return e;
                    }
                    match self.input_events.pop_front() {
                        Some(ev) => {
                            let bytes = ev.to_bytes();
                            let n = (a1 as usize).min(bytes.len());
                            let buf = unsafe {
                                core::slice::from_raw_parts_mut(a0 as *mut u8, n)
                            };
                            buf.copy_from_slice(&bytes[..n]);
                            1
                        }
                        None => -11,
                    }
                }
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

    /// One key press event (keyboard kind, `EV_KEY`, value 1).
    fn key_press(code: u16) -> InputEvent {
        InputEvent::new(INPUT_KIND_KEYBOARD, evdev::ev::KEY, code, 1)
    }

    /// One key release event (keyboard kind, `EV_KEY`, value 0).
    fn key_release(code: u16) -> InputEvent {
        InputEvent::new(INPUT_KIND_KEYBOARD, evdev::ev::KEY, code, 0)
    }

    /// Press one key through `map` and return the byte (if any).
    fn type_key(map: &mut Keymap, code: u16) -> Option<u8> {
        map.translate(&key_press(code))
    }

    #[test]
    fn keymap_letters_digits_space_enter_backspace_tab() {
        // Desktop Phase 1: the plain US layout, no modifiers.
        let mut map = Keymap::new();
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'h'));
        assert_eq!(type_key(&mut map, evdev::key::I), Some(b'i'));
        assert_eq!(type_key(&mut map, evdev::key::N1), Some(b'1'));
        assert_eq!(type_key(&mut map, evdev::key::N0), Some(b'0'));
        assert_eq!(type_key(&mut map, evdev::key::SPACE), Some(b' '));
        assert_eq!(type_key(&mut map, evdev::key::ENTER), Some(b'\n'));
        assert_eq!(type_key(&mut map, evdev::key::KPENTER), Some(b'\n'));
        // Backspace is DEL 0x7f — what the line discipline
        // already expects for erase.
        assert_eq!(type_key(&mut map, evdev::key::BACKSPACE), Some(0x7f));
        assert_eq!(type_key(&mut map, evdev::key::TAB), Some(b'\t'));
        // Releases produce no byte.
        assert_eq!(map.translate(&key_release(evdev::key::H)), None);
        assert_eq!(map.translate(&key_release(evdev::key::ENTER)), None);
    }

    #[test]
    fn keymap_shift_letters_and_digit_row() {
        // Shift held: letters uppercase, digit row shifted.
        let mut map = Keymap::new();
        assert_eq!(map.translate(&key_press(evdev::key::LEFTSHIFT)), None);
        assert!(map.shift());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'H'));
        assert_eq!(type_key(&mut map, evdev::key::N1), Some(b'!'));
        assert_eq!(type_key(&mut map, evdev::key::N2), Some(b'@'));
        assert_eq!(type_key(&mut map, evdev::key::MINUS), Some(b'_'));
        assert_eq!(type_key(&mut map, evdev::key::SEMICOLON), Some(b':'));
        // Release left Shift: Shift off again.
        assert_eq!(map.translate(&key_release(evdev::key::LEFTSHIFT)), None);
        assert!(!map.shift());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'h'));
        // Right Shift works the same, and the two sides are
        // tracked separately: releasing one while the other is
        // held leaves Shift on.
        assert_eq!(map.translate(&key_press(evdev::key::LEFTSHIFT)), None);
        assert_eq!(map.translate(&key_press(evdev::key::RIGHTSHIFT)), None);
        assert_eq!(map.translate(&key_release(evdev::key::LEFTSHIFT)), None);
        assert!(map.shift());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'H'));
        assert_eq!(map.translate(&key_release(evdev::key::RIGHTSHIFT)), None);
        assert!(!map.shift());
    }

    #[test]
    fn keymap_caps_lock_xors_with_shift() {
        // Caps Lock on: letters uppercase, digits unaffected.
        let mut map = Keymap::new();
        assert_eq!(map.translate(&key_press(evdev::key::CAPSLOCK)), None);
        assert!(map.caps_lock());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'H'));
        assert_eq!(type_key(&mut map, evdev::key::N1), Some(b'1'));
        // Shift + Caps Lock: back to lowercase for letters.
        assert_eq!(map.translate(&key_press(evdev::key::LEFTSHIFT)), None);
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'h'));
        assert_eq!(map.translate(&key_release(evdev::key::LEFTSHIFT)), None);
        // Caps Lock release does not toggle; a second press
        // turns it off.
        assert_eq!(map.translate(&key_release(evdev::key::CAPSLOCK)), None);
        assert!(map.caps_lock());
        assert_eq!(map.translate(&key_press(evdev::key::CAPSLOCK)), None);
        assert!(!map.caps_lock());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'h'));
    }

    #[test]
    fn keymap_shifted_punctuation_rows() {
        let mut map = Keymap::new();
        assert_eq!(map.translate(&key_press(evdev::key::LEFTSHIFT)), None);
        assert_eq!(type_key(&mut map, evdev::key::EQUAL), Some(b'+'));
        assert_eq!(type_key(&mut map, evdev::key::LEFTBRACE), Some(b'{'));
        assert_eq!(type_key(&mut map, evdev::key::RIGHTBRACE), Some(b'}'));
        assert_eq!(type_key(&mut map, evdev::key::APOSTROPHE), Some(b'"'));
        assert_eq!(type_key(&mut map, evdev::key::GRAVE), Some(b'~'));
        assert_eq!(type_key(&mut map, evdev::key::BACKSLASH), Some(b'|'));
        assert_eq!(type_key(&mut map, evdev::key::COMMA), Some(b'<'));
        assert_eq!(type_key(&mut map, evdev::key::DOT), Some(b'>'));
        assert_eq!(type_key(&mut map, evdev::key::SLASH), Some(b'?'));
        assert_eq!(type_key(&mut map, evdev::key::N3), Some(b'#'));
        assert_eq!(type_key(&mut map, evdev::key::N8), Some(b'*'));
        assert_eq!(map.translate(&key_release(evdev::key::LEFTSHIFT)), None);
        assert_eq!(type_key(&mut map, evdev::key::GRAVE), Some(b'`'));
        assert_eq!(type_key(&mut map, evdev::key::SLASH), Some(b'/'));
    }

    #[test]
    fn keymap_unmapped_keys_and_events_produce_no_byte() {
        // Arrows, F-keys, Ctrl / Alt, Esc: read as events,
        // no byte. A mouse button (EV_KEY at BTN_MISC and up)
        // can never type. A mouse relative event, a SYN report,
        // and a key event with a bogus value are all ignored.
        // An unknown key code is ignored too.
        let mut map = Keymap::new();
        for code in [
            evdev::key::ESC,
            evdev::key::F1,
            evdev::key::UP,
            evdev::key::DOWN,
            evdev::key::LEFT,
            evdev::key::RIGHT,
            evdev::key::LEFTCTRL,
            evdev::key::LEFTALT,
        ] {
            assert_eq!(type_key(&mut map, code), None, "code {code}");
        }
        assert_eq!(
            map.translate(&InputEvent::new(INPUT_KIND_MOUSE, evdev::ev::KEY, 0x110, 1)),
            None
        );
        assert_eq!(
            map.translate(&InputEvent::new(INPUT_KIND_MOUSE, evdev::ev::REL, 0, -5)),
            None
        );
        assert_eq!(
            map.translate(&InputEvent::new(INPUT_KIND_KEYBOARD, evdev::ev::SYN, 0, 0)),
            None
        );
        assert_eq!(
            map.translate(&InputEvent::new(INPUT_KIND_KEYBOARD, evdev::ev::KEY, 30, 3)),
            None
        );
        assert_eq!(type_key(&mut map, 200), None);
        // None of that touched the Shift state.
        assert!(!map.shift());
        assert_eq!(type_key(&mut map, evdev::key::H), Some(b'h'));
    }

    #[test]
    fn keymap_autorepeat_and_keypad() {
        // Autorepeat (value 2) translates like a press.
        let mut map = Keymap::new();
        assert_eq!(
            map.translate(&InputEvent::new(INPUT_KIND_KEYBOARD, evdev::ev::KEY, 30, 2)),
            Some(b'a')
        );
        // Keypad digits and operators, whatever the Shift
        // state (no NumLock tracking — see the module docs).
        assert_eq!(type_key(&mut map, evdev::key::KP7), Some(b'7'));
        assert_eq!(type_key(&mut map, evdev::key::KP0), Some(b'0'));
        assert_eq!(type_key(&mut map, evdev::key::KPDOT), Some(b'.'));
        assert_eq!(type_key(&mut map, evdev::key::KPMINUS), Some(b'-'));
        assert_eq!(type_key(&mut map, evdev::key::KPPLUS), Some(b'+'));
        assert_eq!(type_key(&mut map, evdev::key::KPSLASH), Some(b'/'));
        assert_eq!(type_key(&mut map, evdev::key::KPASTERISK), Some(b'*'));
        assert_eq!(map.translate(&key_press(evdev::key::LEFTSHIFT)), None);
        assert_eq!(type_key(&mut map, evdev::key::KP7), Some(b'7'));
    }

    /// Queue press events (each followed by a SYN report, the
    /// way the device batches them) for the given key codes.
    fn push_keys(backend: &mut ScriptedBackend, codes: &[u16]) {
        for &code in codes {
            backend.push_input_event(key_press(code));
            backend.push_input_event(InputEvent::new(
                INPUT_KIND_KEYBOARD,
                evdev::ev::SYN,
                0,
                0,
            ));
        }
    }

    #[test]
    fn session_typed_entirely_from_virtio_keyboard() {
        // No UART input at all: the whole session — `echo hi`,
        // then `exit` — arrives as virtio key events (each
        // press followed by its SYN report, which the keymap
        // ignores). The shell echoes and runs it exactly like
        // serial input.
        use evdev::key::*;
        let mut backend = ScriptedBackend::new(vec![ReadStep::Again]);
        push_keys(&mut backend, &[E, C, H, O, SPACE, H, I, ENTER]);
        push_keys(&mut backend, &[E, X, I, T, ENTER]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(out.contains("echo hi\r\nhi\n"), "output: {out}");
        assert_eq!(out.matches(PROMPT).count(), 2, "output: {out}");
        // Idle iterations yield while waiting for keystrokes.
        assert!(backend.yields > 0);
    }

    #[test]
    fn session_mixed_uart_and_virtio_keyboard() {
        // "ec" over UART, then "ho\r" as virtio key events
        // (five idle reads — one per event, SYN reports
        // included — before the UART delivers "exit\r"): the
        // two sources feed one line. The command is `echo`
        // with no arguments, so it prints an empty line.
        use evdev::key::*;
        let mut backend = ScriptedBackend::new(vec![
            ReadStep::Text(b"ec".to_vec()),
            ReadStep::Again,
            ReadStep::Again,
            ReadStep::Again,
            ReadStep::Again,
            ReadStep::Again,
            ReadStep::Text(b"exit\r".to_vec()),
        ]);
        push_keys(&mut backend, &[H, O, ENTER]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(out.contains("echo\r\n\nrustos> "), "output: {out}");
    }

    #[test]
    fn session_virtio_backspace_and_shift() {
        // Shift+H gives 'H'; Backspace erases the 'x' — all
        // as virtio events. "echo Helo" is what runs: Shift is
        // held only for the H, not for the rest of the line.
        use evdev::key::*;
        let mut backend = ScriptedBackend::new(vec![ReadStep::Again]);
        push_keys(&mut backend, &[E, C, H, O, SPACE]);
        backend.push_input_event(key_press(LEFTSHIFT));
        push_keys(&mut backend, &[H]);
        backend.push_input_event(key_release(LEFTSHIFT));
        push_keys(&mut backend, &[E, X]);
        backend.push_input_event(key_press(BACKSPACE));
        push_keys(&mut backend, &[L, O, ENTER]);
        push_keys(&mut backend, &[E, X, I, T, ENTER]);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        // The raw keystrokes stay in the stream — the typed
        // "Hex" echoes before Backspace erases it on screen —
        // so the output line ("Helo"), not the absence of
        // "Hex", is the check (same shape as the UART
        // backspace test above).
        assert!(out.contains("lo\r\nHelo\n"), "output: {out}");
        assert_eq!(out.matches("\x08 \x08").count(), 1, "output: {out}");
    }

    #[test]
    fn session_input_poll_enosys_is_ignored() {
        // No input device (`-ENOSYS`, the x86 answer): the
        // poll error is ignored and the serial shell still
        // works — one yield on the empty read, then `exit`.
        let mut backend = ScriptedBackend::new(vec![
            ReadStep::Again,
            ReadStep::Text(b"exit\r".to_vec()),
        ]);
        backend.input_poll_error = Some(-38);
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        assert_eq!(backend.yields, 1);
    }

    #[test]
    fn session_input_builtin_dispatches_to_coreutils() {
        // `input 2` typed over UART, with three events queued
        // on the virtio side: the builtin prints the first two
        // and the done line — the third is never printed, the
        // count stopped the capture.
        let mut backend = ScriptedBackend::new(vec![ReadStep::Text(
            b"input 2\rexit\r".to_vec(),
        )]);
        backend.push_input_event(key_press(30));
        backend.push_input_event(InputEvent::new(INPUT_KIND_MOUSE, evdev::ev::REL, 0, -5));
        backend.push_input_event(InputEvent::new(INPUT_KIND_MOUSE, evdev::ev::KEY, 272, 1));
        let code = {
            let mut sys = Syscalls::new(&mut backend);
            run(&mut sys)
        };
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&backend.output);
        assert!(out.contains("input: keyboard key 30 press\n"), "output: {out}");
        assert!(out.contains("input: mouse rel 0 -5\n"), "output: {out}");
        assert!(!out.contains("btn 272"), "output: {out}");
        assert!(out.contains("input: done (2 events)\n"), "output: {out}");
    }

    #[test]
    fn tab_inserts_a_literal_tab() {
        // Desktop Phase 1: Tab is stored and echoed (the
        // splitter treats it as whitespace), so `echo<TAB>hi`
        // runs `echo hi`.
        let (mock, code) = run_session(b"echo\thi\rexit\r");
        assert_eq!(code, 0);
        let out = String::from_utf8_lossy(&mock.output);
        assert!(out.contains("echo\thi\r\nhi\n"), "output: {out}");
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
