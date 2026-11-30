//! Building ffmpeg command lines. Order matters to ffmpeg (options apply to the next input or output), so this only
//! saves the `.into()` noise; it does not reorder anything.

use anyhow::{Context, Result};
use std::{
    ffi::OsString,
    io::Read,
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread::JoinHandle,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
/// Kept as OS strings: a path that is not valid UTF-8 must reach ffmpeg as it is.
pub struct Args(Vec<OsString>);

impl Args {
    /// `ffmpeg -v error`: only problems are printed.
    pub fn quiet() -> Self {
        Self::default().flag("-v", "error")
    }

    pub fn arg(mut self, arg: impl ToString) -> Self {
        self.0.push(arg.to_string().into());
        self
    }

    /// An option and its value.
    pub fn flag(self, name: &str, value: impl ToString) -> Self {
        self.arg(name).arg(value)
    }

    /// The arguments of `other`, after these.
    pub fn join(mut self, other: Self) -> Self {
        self.0.extend(other.0);
        self
    }

    pub fn args(mut self, args: impl IntoIterator<Item = impl ToString>) -> Self {
        self.0
            .extend(args.into_iter().map(|a| OsString::from(a.to_string())));
        self
    }

    /// `-i path`
    pub fn input(self, path: &Path) -> Self {
        self.arg("-i").path(path)
    }

    fn path(mut self, path: &Path) -> Self {
        self.0.push(path.as_os_str().to_owned());
        self
    }

    /// The output file (or `-` for stdout), which ends the command line.
    pub fn output(self, path: &Path) -> Self {
        self.path(path)
    }

    /// `-ss seconds`, or nothing when it would seek to the start anyway.
    pub fn seek(self, seconds: f64) -> Self {
        if seconds > 0.0 {
            self.flag("-ss", format!("{seconds:.6}"))
        } else {
            self
        }
    }

    pub fn when(self, condition: bool, add: impl FnOnce(Self) -> Self) -> Self {
        if condition { add(self) } else { self }
    }

    #[cfg(test)]
    pub(crate) fn as_slice(&self) -> Vec<String> {
        self.0
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    fn command(&self) -> Command {
        let mut command = Command::new("ffmpeg");
        command.args(&self.0);
        command
    }

    /// Start ffmpeg with the given pipes. Its stderr is always piped and collected on a thread of its own, so a chatty
    /// ffmpeg can never block on a full pipe.
    pub fn spawn(&self, stdin: Stdio, stdout: Stdio) -> Result<Process> {
        let mut child = self
            .command()
            .stdin(stdin)
            .stdout(stdout)
            .stderr(Stdio::piped())
            .spawn()
            .context("ffmpeg is not installed or not on PATH")?;
        let mut stderr = child.stderr.take();
        let stderr = std::thread::spawn(move || {
            let mut text = String::new();
            if let Some(pipe) = stderr.as_mut() {
                let _ = pipe.read_to_string(&mut text);
            }
            text
        });
        Ok(Process {
            child,
            stderr: Some(stderr),
        })
    }

    /// Run to the end and collect what it printed.
    pub fn run(&self) -> Result<std::process::Output> {
        self.command()
            .stdin(Stdio::null())
            .output()
            .context("ffmpeg is not installed or not on PATH")
    }
}

/// A running ffmpeg. However the owner leaves its scope (an early `?`, a panic, the end of a run), the process does
/// not outlive it: dropping kills it and waits for it, so no ffmpeg is left behind.
pub struct Process {
    child: Child,
    stderr: Option<JoinHandle<String>>,
}

/// How a process ended.
pub struct Finished {
    pub success: bool,
    /// Everything it printed on stderr.
    pub stderr: String,
}

impl Process {
    #[cfg(all(test, unix))]
    fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn stdout(&mut self) -> Result<ChildStdout> {
        self.child.stdout.take().context("ffmpeg has no stdout")
    }

    pub fn stdin(&mut self) -> Result<ChildStdin> {
        self.child.stdin.take().context("ffmpeg has no stdin")
    }

    /// Wait for it to end by itself (close its stdin first, if it reads one).
    pub fn finish(mut self) -> Result<Finished> {
        self.child.stdin.take();
        let status = self.child.wait()?;
        Ok(Finished {
            success: status.success(),
            stderr: self.take_stderr(),
        })
    }

    /// Read what it writes on stdout to the end, then wait for it.
    pub fn output(mut self) -> Result<(Vec<u8>, Finished)> {
        let mut bytes = Vec::new();
        self.stdout()?.read_to_end(&mut bytes)?;
        Ok((bytes, self.finish()?))
    }

    /// Stop it now and wait until it is gone. Does nothing the second time.
    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.take_stderr();
    }

    fn take_stderr(&mut self) -> String {
        self.stderr
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default()
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_in_the_order_written() {
        let args = Args::quiet()
            .seek(0.0)
            .seek(1.5)
            .input(Path::new("a b.mp4"))
            .when(true, |a| a.arg("-an"))
            .when(false, |a| a.arg("-sn"))
            .args(["-f", "null"])
            .output(Path::new("-"));
        assert_eq!(
            args.as_slice(),
            [
                "-v", "error", "-ss", "1.500000", "-i", "a b.mp4", "-an", "-f", "null", "-"
            ]
        );
    }

    /// Whether the process `pid` still exists (signal 0 only checks).
    #[cfg(unix)]
    fn exists(pid: u32) -> bool {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(unix)]
    #[test]
    fn dropping_a_process_stops_it() {
        let slow = Args::quiet()
            .args(["-re", "-f", "lavfi", "-i", "testsrc=rate=1"])
            .args(["-f", "null"])
            .output(Path::new("-"));
        let Ok(process) = slow.spawn(Stdio::null(), Stdio::null()) else {
            return;
        }; // no ffmpeg here
        let pid = process.id();
        assert!(exists(pid));
        drop(process);
        assert!(!exists(pid), "ffmpeg must not outlive its guard");
    }

    #[cfg(unix)]
    #[test]
    fn finish_reports_how_it_ended() {
        let Ok(process) = Args::quiet()
            .args(["-f", "lavfi", "-i", "nosuchsource"])
            .args(["-f", "null"])
            .output(Path::new("-"))
            .spawn(Stdio::null(), Stdio::null())
        else {
            return;
        };
        let done = process.finish().unwrap();
        assert!(!done.success);
        assert_ne!(done.stderr.trim(), "");
    }
}
