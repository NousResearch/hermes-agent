//go:build unix

package terminal

import (
	"os/exec"
	"syscall"
)

// isolate gives the command its own process group, so that stopping it also stops its children.
func isolate(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
}
