//! Safe process-group signaling shared by foreground and background execution.

/// Signal every process in the child's dedicated process group.
///
/// Invalid host PID conversions and already-reaped groups are ignored.
#[cfg(unix)]
pub(crate) fn kill_process_group(pid: u32) {
    use rustix::process::{Pid, Signal, kill_process_group};

    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != rustix::io::Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal terminal process group");
    }
}

/// Non-Unix fallback; direct-child `kill_on_drop` and `start_kill` still apply.
#[cfg(not(unix))]
pub(crate) fn kill_process_group(_pid: u32) {}

/// Signal a process group when the platform provided a child identifier.
pub(crate) fn kill_optional_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        kill_process_group(pid);
    }
}
