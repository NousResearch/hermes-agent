package agent

import (
	"crypto/sha256"
	"fmt"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Thresholds against unproductive loops, from Hermes Agent (agent/turn_guardrails).
const (
	maxIdenticalCalls  = 3
	warnFailures       = 3
	stopFailures       = 8
	maxInvalidAnswers  = 3
	maxRecoveryNotices = 3
)

// guard notices when the model repeats itself. It is rebuilt from the execution records when a run
// resumes.
type guard struct {
	identical map[string]*repeat // by digest of tool and arguments
	failures  map[string]int     // consecutive failures by tool
	effect    func(toolID string) permissions.Effect
}

type repeat struct {
	result [32]byte
	count  int
}

func newGuard(effect func(string) permissions.Effect) *guard {
	return &guard{map[string]*repeat{}, map[string]int{}, effect}
}

// blocked returns the reason not to run a call that already gave the same result twice in a row.
func (g *guard) blocked(digest string) (string, bool) {
	r := g.identical[digest]
	if r == nil || r.count < maxIdenticalCalls-1 {
		return "", false
	}
	return fmt.Sprintf("this exact call already returned the same result %d times and nothing changed since. It was not run again. Try something different, or tell the user what is blocking you", r.count), true
}

// record learns from a finished call and returns a warning to attach to its result, if any.
func (g *guard) record(o tools.Outcome) (warning string, stop bool) {
	result := sha256.Sum256([]byte(o.Text))
	if !o.Failed() && g.effect(o.ToolID) != permissions.Read {
		// Something changed, so repeating an earlier check makes sense again.
		for d := range g.identical {
			if d != o.Digest {
				delete(g.identical, d)
			}
		}
	}
	if r := g.identical[o.Digest]; r != nil && r.result == result {
		r.count++
	} else {
		g.identical[o.Digest] = &repeat{result, 1}
	}
	if !o.Failed() {
		g.failures[o.ToolID] = 0
		return "", false
	}
	g.failures[o.ToolID]++
	n := g.failures[o.ToolID]
	if n >= warnFailures {
		warning = fmt.Sprintf("\n\n[%s failed %d times in a row. Stop and rethink the approach before calling it again]", o.ToolID, n)
	}
	return warning, n >= stopFailures
}
