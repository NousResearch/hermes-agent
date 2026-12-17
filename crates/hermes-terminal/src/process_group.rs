//! Safe process-group signaling shared by foreground and background execution.

use tokio::process::Child;

/// Signal every process in the child's dedicated process group.
///
/// Invalid host PID conversions (including `0`, `1`, and values exceeding
/// `i32::MAX`) and already-reaped groups are ignored.
#[cfg(unix)]
pub(crate) fn kill_process_group(pid: u32) {
    use rustix::process::{Pid, Signal, kill_process_group};

    if pid <= 1 {
        return;
    }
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
pub fn kill_optional_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        kill_process_group(pid);
    }
}

/// Wait for `child` to terminate, kill any surviving members of its dedicated
/// process group *before* reaping the leader, invoke `before_reap`, and then
/// reap and return the child's exit status.
///
/// Waiting with `WEXITED | WNOWAIT` keeps the exited leader as an unreaped
/// zombie until after `SIGKILL` is sent to `pgid`, pinning both its PID and
/// PGID so the kernel cannot recycle `pgid` to an unrelated process.
#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
pub(crate) async fn wait_and_cleanup_group(
    child: &mut Child,
    pgid: Option<u32>,
    before_reap: impl FnOnce(),
) -> std::io::Result<std::process::ExitStatus> {
    use rustix::process::Pid;

    let target = child
        .id()
        .filter(|&id| pgid == Some(id) && id > 1)
        .and_then(|id| {
            i32::try_from(id)
                .ok()
                .and_then(Pid::from_raw)
                .map(|p| (id, p))
        });

    if let Some((raw_pid, pid)) = target
        && wait_for_exit_unreaped(pid).await
    {
        kill_process_group(raw_pid);
        before_reap();
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
    }
    child.wait().await
}

/// Fallback for platforms without `waitid(..., WNOWAIT)`.
///
/// Never signals `pgid` after reaping `child` to avoid PID-reuse races.
#[cfg(not(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
)))]
pub(crate) async fn wait_and_cleanup_group(
    child: &mut Child,
    _pgid: Option<u32>,
    _before_reap: impl FnOnce(),
) -> std::io::Result<std::process::ExitStatus> {
    child.wait().await
}

#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
async fn wait_for_exit_unreaped(pid: rustix::process::Pid) -> bool {
    use rustix::io::Errno;
    use rustix::process::{WaitId, WaitIdOptions, waitid};
    use tokio::signal::unix::{SignalKind, signal};

    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG;
    let Ok(mut sigchld) = signal(SignalKind::child()) else {
        loop {
            match waitid(WaitId::Pid(pid), options) {
                Ok(status) => return status.is_some(),
                Err(Errno::INTR) => {}
                Err(_) => return false,
            }
        }
    };
    loop {
        match waitid(WaitId::Pid(pid), options) {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if sigchld.recv().await.is_none() {
                    return false;
                }
            }
            Err(Errno::INTR) => {}
            Err(error) => {
                tracing::debug!(%error, "waitid(WNOWAIT) unavailable; falling back to direct wait");
                return false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{kill_optional_process_group, kill_process_group};

    #[test]
    fn kill_process_group_ignores_reserved_and_overflow_pids() {
        kill_process_group(0);
        kill_process_group(1);
        kill_process_group(u32::MAX);
        kill_optional_process_group(None);
        kill_optional_process_group(Some(0));
        kill_optional_process_group(Some(1));
    }
}
