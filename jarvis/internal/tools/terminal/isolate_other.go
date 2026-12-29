//go:build !unix

package terminal

import "os/exec"

func isolate(*exec.Cmd) {}
