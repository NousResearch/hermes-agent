// Package permissions decides whether a requested action may run. The model asks; this package, and
// the user behind an approval, answer.
package permissions

import "slices"

// Tool permissions a user can hold. A tool lists the ones it needs.
const (
	FSRead        = "fs:read"
	FSWrite       = "fs:write"
	TerminalExec  = "terminal:exec"
	NetFetch      = "net:fetch"
	BrowserUse    = "browser:use"
	MemoryRead    = "memory:read"
	MemoryWrite   = "memory:write"
	SkillsRead    = "skills:read"
	SkillsPropose = "skills:propose"
	AgentDelegate = "agent:delegate"
	ScheduleWrite = "schedule:write"
	DeviceRead    = "device:read"
	DeviceControl = "device:control"
)

// All lists every known permission.
func All() []string {
	return []string{FSRead, FSWrite, TerminalExec, NetFetch, BrowserUse, MemoryRead, MemoryWrite,
		SkillsRead, SkillsPropose, AgentDelegate, ScheduleWrite, DeviceRead, DeviceControl}
}

// Defaults is what a new user gets: everything but arbitrary commands and the browser.
func Defaults() []string {
	return slices.DeleteFunc(All(), func(p string) bool { return p == TerminalExec || p == BrowserUse })
}

// Known reports whether p exists.
func Known(p string) bool { return slices.Contains(All(), p) }

// Intersect keeps the permissions present in both lists. Delegation uses it, so a child never holds
// more than its parent.
func Intersect(a, b []string) []string {
	out := []string{}
	for _, p := range a {
		if slices.Contains(b, p) && !slices.Contains(out, p) {
			out = append(out, p)
		}
	}
	return out
}
