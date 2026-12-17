//! Every call into a generated library passes through here: one at a
//! time in the process, and traced when asked.
//!
//! Mojo's runtime crashes when several threads use it at once (the
//! README says what was measured), so each call holds one lock.
//!
//! - `XETAL_GPU_MOJO_TRACE=1` writes a line to standard error as each
//!   call starts (`>`) and ends (`<`), with the thread and the library.
//!   The lines are written straight through, past the test harness's
//!   capture, so after a crash the calls with no end are the ones that
//!   were running.
//! - `XETAL_GPU_MOJO_SERIALIZE` names the calls that take the lock
//!   (`load,init,info,run,unload`, the default `all`, or `none`). It is
//!   for finding what races in a Mojo version, with
//!   `xetal-mojo-stress`; anything but `all` can crash.

use std::io::Write;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

pub const SERIALIZE: &str = "XETAL_GPU_MOJO_SERIALIZE";
pub const TRACE: &str = "XETAL_GPU_MOJO_TRACE";

/// A call into a generated library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Load,
    Init,
    Info,
    Run,
    Unload,
}

impl Call {
    pub const ALL: [Call; 5] = [Call::Load, Call::Init, Call::Info, Call::Run, Call::Unload];

    pub fn name(self) -> &'static str {
        match self {
            Call::Load => "load",
            Call::Init => "init",
            Call::Info => "info",
            Call::Run => "run",
            Call::Unload => "unload",
        }
    }
}

/// The calls `list` names: `all`, `none`, or names with commas.
pub fn parse(list: &str) -> Result<Vec<Call>, String> {
    match list.trim() {
        "all" => Ok(Call::ALL.to_vec()),
        "none" => Ok(Vec::new()),
        names => names
            .split(',')
            .map(|n| {
                Call::ALL
                    .into_iter()
                    .find(|c| c.name() == n.trim())
                    .ok_or_else(|| format!("`{n}` is not a call: all, none, or some of load,init,info,run,unload"))
            })
            .collect(),
    }
}

struct Settings {
    serialized: Vec<Call>,
    trace: bool,
    start: Instant,
}

fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| Settings {
        // A list that cannot be read is the safe one.
        serialized: std::env::var(SERIALIZE).map_or(Call::ALL.to_vec(), |list| {
            parse(&list).unwrap_or_else(|e| {
                eprintln!("{SERIALIZE}: {e}; every call is serialized");
                Call::ALL.to_vec()
            })
        }),
        trace: std::env::var_os(TRACE).is_some_and(|v| !v.is_empty() && v != "0"),
        start: Instant::now(),
    })
}

static RUNTIME: Mutex<()> = Mutex::new(());

/// A call under way: the lock is held and the end traced until it drops.
pub(crate) struct Running<'a> {
    _lock: Option<MutexGuard<'static, ()>>,
    call: Call,
    library: &'a str,
    since: Instant,
}

/// Start `call` of `library`, after any other in the process.
pub(crate) fn start(call: Call, library: &str) -> Running<'_> {
    let asked = Instant::now();
    // A panic elsewhere while holding the lock leaves nothing half done here.
    let lock = settings()
        .serialized
        .contains(&call)
        .then(|| RUNTIME.lock().unwrap_or_else(|e| e.into_inner()));
    trace('>', call, library, "waited", asked);
    Running {
        _lock: lock,
        call,
        library,
        since: Instant::now(),
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        trace('<', self.call, self.library, "took", self.since);
    }
}

fn trace(mark: char, call: Call, library: &str, word: &str, since: Instant) {
    let s = settings();
    if !s.trace {
        return;
    }
    let thread = std::thread::current();
    let line = format!(
        "mojo-trace {:10.3} ms {:?} {mark} {} {library} {word} {:.3} ms ({})\n",
        s.start.elapsed().as_secs_f64() * 1e3,
        thread.id(),
        call.name(),
        since.elapsed().as_secs_f64() * 1e3,
        thread.name().unwrap_or("-"),
    );
    // Not eprintln!, which the test harness captures and a crash loses.
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// The calls a trace shows started and not ended, as `thread call library`.
pub fn unfinished(trace: &str) -> Vec<String> {
    let mut running: Vec<String> = Vec::new();
    for line in trace.lines().filter(|l| l.starts_with("mojo-trace ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let [_, _, _, thread, mark, call, library, ..] = words[..] else {
            continue;
        };
        let what = format!("{thread} {call} {library}");
        match mark {
            ">" => running.push(what),
            _ => running.retain(|r| *r != what),
        }
    }
    running
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_of_calls() {
        assert_eq!(parse("all").unwrap(), Call::ALL);
        assert_eq!(parse("none").unwrap(), []);
        assert_eq!(parse("init, run").unwrap(), [Call::Init, Call::Run]);
        assert!(parse("runs").unwrap_err().contains("`runs` is not a call"));
    }

    #[test]
    fn a_trace_names_the_calls_that_did_not_end() {
        let trace = "\
mojo-trace      0.100 ms ThreadId(2) > init liba.dylib waited 0.000 ms (a)
noise
mojo-trace      0.200 ms ThreadId(3) > run libb.dylib waited 0.000 ms (b)
mojo-trace      0.300 ms ThreadId(2) < init liba.dylib took 0.200 ms (a)
";
        assert_eq!(unfinished(trace), ["ThreadId(3) run libb.dylib"]);
    }

    #[test]
    fn calls_do_not_overlap() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let inside = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for call in Call::ALL {
                        let _running = start(call, "test");
                        assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        inside.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
    }
}
