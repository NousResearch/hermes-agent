package gateway

import (
	"os"
	"strings"
)

// bootID changes every time the computer starts. It proves that a restart happened.
func bootID() string {
	raw, _ := os.ReadFile("/proc/sys/kernel/random/boot_id")
	return strings.TrimSpace(string(raw))
}
