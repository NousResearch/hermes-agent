package resilient

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

type script struct {
	name  string
	steps []error // nil answers
	seen  []string
}

func (s *script) Name() string { return s.name }
func (s *script) Complete(_ context.Context, req llm.Request, on llm.StreamFunc) (*llm.Response, error) {
	s.seen = append(s.seen, req.Model)
	i := len(s.seen) - 1
	on.Emit(llm.EventText, "partial")
	if i < len(s.steps) && s.steps[i] != nil {
		return nil, s.steps[i]
	}
	return &llm.Response{Provider: s.name}, nil
}

func fail(k llm.ErrorKind) error { return &llm.Error{Kind: k, Provider: "p"} }

func build(waits *[]time.Duration, routes ...Route) *Provider {
	p := New(Options{MaxAttempts: 3, Base: time.Second, Max: 10 * time.Second}, routes...)
	p.sleep = func(ctx context.Context, d time.Duration) error { *waits = append(*waits, d); return ctx.Err() }
	return p
}

func TestRetriesWithGrowingBackoffAndResets(t *testing.T) {
	s := &script{name: "a", steps: []error{fail(llm.ErrServer), &llm.Error{Kind: llm.ErrRateLimit, RetryAfter: 5 * time.Second}}}
	var waits []time.Duration
	var events []llm.EventKind
	resp, err := build(&waits, Route{s, "m"}).Complete(t.Context(), llm.Request{}, func(e llm.StreamEvent) { events = append(events, e.Kind) })
	if err != nil || resp.Provider != "a" {
		t.Fatalf("resp %+v err %v", resp, err)
	}
	if len(waits) != 2 || waits[0] < time.Second || waits[0] > 1500*time.Millisecond || waits[1] != 5*time.Second {
		t.Errorf("waits = %v", waits)
	}
	want := []llm.EventKind{"text", "reset", "text", "reset", "text"}
	if len(events) != len(want) {
		t.Fatalf("events = %v", events)
	}
	for i := range want {
		if events[i] != want[i] {
			t.Fatalf("events = %v", events)
		}
	}
}

func TestFallsBackAndRemembersTheBadRoute(t *testing.T) {
	a := &script{name: "a", steps: []error{fail(llm.ErrAuth), nil}}
	b := &script{name: "b"}
	var waits []time.Duration
	p := build(&waits, Route{a, "ma"}, Route{b, "mb"})
	now := time.Now()
	p.now = func() time.Time { return now }
	for range 2 {
		resp, err := p.Complete(t.Context(), llm.Request{Model: "pinned"}, nil)
		if err != nil || resp.Provider != "b" {
			t.Fatalf("resp %+v err %v", resp, err)
		}
	}
	if len(a.seen) != 1 || a.seen[0] != "pinned" || b.seen[0] != "mb" || len(waits) != 0 {
		t.Errorf("a saw %v, b saw %v, waits %v", a.seen, b.seen, waits)
	}
	now = now.Add(time.Hour)
	if resp, _ := p.Complete(t.Context(), llm.Request{}, nil); resp.Provider != "a" {
		t.Error("the preferred route did not come back after its cooldown")
	}
}

func TestRequestProblemsDoNotTravel(t *testing.T) {
	a := &script{name: "a", steps: []error{fail(llm.ErrContextOverflow)}}
	b := &script{name: "b"}
	var waits []time.Duration
	_, err := build(&waits, Route{a, ""}, Route{b, ""}).Complete(t.Context(), llm.Request{}, nil)
	if llm.KindOf(err) != llm.ErrContextOverflow || len(a.seen) != 1 || len(b.seen) != 0 {
		t.Errorf("err %v, a %d, b %d", err, len(a.seen), len(b.seen))
	}
}

func TestCancellationStopsRetrying(t *testing.T) {
	a := &script{name: "a", steps: []error{fail(llm.ErrServer), fail(llm.ErrServer), fail(llm.ErrServer)}}
	p := New(Options{Base: time.Hour}, Route{a, ""})
	stop := errors.New("stop")
	ctx, cancel := context.WithCancelCause(t.Context())
	time.AfterFunc(20*time.Millisecond, func() { cancel(stop) })
	if _, err := p.Complete(ctx, llm.Request{}, nil); !errors.Is(err, stop) || len(a.seen) != 1 {
		t.Errorf("err %v after %d attempts", err, len(a.seen))
	}
}
