package gateway

import "syscall"

// bootID changes every time the computer starts. It proves that a restart happened.
func bootID() string {
	id, _ := syscall.Sysctl("kern.bootsessionuuid")
	return id
}
