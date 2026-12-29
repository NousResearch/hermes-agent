package agent

import (
	"strings"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// segments splits a batch into groups that run one after the other; calls inside a group run in
// parallel. The order of the batch is kept: nothing crosses an exclusive call.
func segments(plans []tools.Plan) [][]int {
	var out [][]int
	var current []int
	flush := func() {
		if len(current) > 0 {
			out = append(out, current)
			current = nil
		}
	}
	for i, p := range plans {
		if p.Valid && p.Concurrency == tools.Exclusive {
			flush()
			out = append(out, []int{i})
			continue
		}
		for _, j := range current {
			if conflicts(plans[j].Scope, p.Scope) {
				flush()
				break
			}
		}
		current = append(current, i)
	}
	flush()
	return out
}

// conflicts reports whether two calls touch the same resource and at least one writes to it.
func conflicts(a, b tools.Scope) bool {
	return overlap(a.Writes, b.Writes) || overlap(a.Writes, b.Reads) || overlap(a.Reads, b.Writes)
}

func overlap(a, b []string) bool {
	for _, x := range a {
		for _, y := range b {
			if x == y || strings.HasPrefix(x, y+"/") || strings.HasPrefix(y, x+"/") {
				return true
			}
		}
	}
	return false
}
