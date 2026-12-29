package agent

import (
	"fmt"
	"testing"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

func TestSegments(t *testing.T) {
	t.Parallel()
	plan := func(c tools.Concurrency, reads, writes []string) tools.Plan {
		return tools.Plan{Valid: true, Concurrency: c, Scope: tools.Scope{Reads: reads, Writes: writes}}
	}
	read := func(p string) tools.Plan { return plan(tools.Scoped, []string{p}, nil) }
	write := func(p string) tools.Plan { return plan(tools.Scoped, nil, []string{p}) }
	shared, exclusive := plan(tools.Shared, nil, nil), plan(tools.Exclusive, nil, nil)
	for name, c := range map[string]struct {
		plans []tools.Plan
		want  string
	}{
		"nothing":                       {nil, "[]"},
		"readers run together":          {[]tools.Plan{read("a"), read("a"), shared}, "[[0 1 2]]"},
		"writer waits for its reader":   {[]tools.Plan{read("a"), write("a")}, "[[0] [1]]"},
		"reader waits for its writer":   {[]tools.Plan{write("a"), read("a")}, "[[0] [1]]"},
		"two writers of one file":       {[]tools.Plan{write("a"), write("a")}, "[[0] [1]]"},
		"other files do not wait":       {[]tools.Plan{write("a"), read("b"), write("ab")}, "[[0 1 2]]"},
		"a directory holds its files":   {[]tools.Plan{read("a"), write("a/b/c")}, "[[0] [1]]"},
		"nothing crosses an exclusive":  {[]tools.Plan{shared, exclusive, shared, shared}, "[[0] [1] [2 3]]"},
		"order is kept after a barrier": {[]tools.Plan{write("a"), read("b"), read("a"), read("b")}, "[[0 1] [2 3]]"},
		"an invalid call blocks no one": {[]tools.Plan{shared, {Concurrency: tools.Exclusive}, shared}, "[[0 1 2]]"},
	} {
		if got := fmt.Sprint(segments(c.plans)); got != c.want {
			t.Errorf("%s: %s, want %s", name, got, c.want)
		}
	}
}
