package agent

import (
	"sync"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

// Delta types. A Delta without a type only says that new durable events were stored.
const (
	TextDelta      = "text_delta"
	ReasoningDelta = "reasoning_delta"
	StreamReset    = "stream_reset"
)

var deltaTypes = map[llm.EventKind]string{llm.EventText: TextDelta, llm.EventReasoning: ReasoningDelta, llm.EventReset: StreamReset}

// Delta is a fragment of an answer in progress. It is never stored: a listener that misses one reads
// the complete message from the durable events.
type Delta struct {
	Type string `json:"-"`
	Text string `json:"text,omitempty"`
}

// Broker carries deltas from the runs of this process to its listeners.
type Broker struct {
	mu   sync.Mutex
	subs map[uuid.UUID]map[chan Delta]struct{}
}

// NewBroker returns an empty broker.
func NewBroker() *Broker { return &Broker{subs: map[uuid.UUID]map[chan Delta]struct{}{}} }

// Subscribe listens to a run until the returned function is called.
func (b *Broker) Subscribe(run uuid.UUID) (<-chan Delta, func()) {
	ch := make(chan Delta, 256)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.subs[run] == nil {
		b.subs[run] = map[chan Delta]struct{}{}
	}
	b.subs[run][ch] = struct{}{}
	return ch, func() {
		b.mu.Lock()
		defer b.mu.Unlock()
		delete(b.subs[run], ch)
		if len(b.subs[run]) == 0 {
			delete(b.subs, run)
		}
	}
}

// Publish hands a delta to the listeners. A slow listener loses it instead of slowing the agent.
func (b *Broker) Publish(run uuid.UUID, d Delta) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for ch := range b.subs[run] {
		select {
		case ch <- d:
		default:
		}
	}
}

// Signal says that the run has new durable events.
func (b *Broker) Signal(run uuid.UUID) { b.Publish(run, Delta{}) }
