package api

import (
	"context"
	"encoding/json"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
)

// StreamItem is one event for the client. Seq is zero for fragments, which are not stored.
type StreamItem struct {
	Seq  int64
	Type string
	Data json.RawMessage
}

// RunStream follows a run: stored events come from the database, fragments of the answer come from
// this process when the run is executing here.
type RunStream struct {
	Run    uuid.UUID
	after  int64
	store  ConversationStore
	deltas <-chan agent.Delta
	// Close stops listening. Each calls it.
	Close func()
}

const (
	streamPoll      = time.Second
	streamKeepAlive = 15 * time.Second
	eventPage       = 200
)

// newStream subscribes before the run starts, so that no fragment is lost.
func (s *Service) newStream(run uuid.UUID, after int64) *RunStream {
	deltas, stop := s.Broker.Subscribe(run)
	return &RunStream{Run: run, after: after, store: s.Conversations, deltas: deltas, Close: stop}
}

// Each sends events until the run ends or pauses, ctx ends, or send fails. An item without a type is
// a keep-alive.
func (r *RunStream) Each(ctx context.Context, send func(StreamItem) error) error {
	defer r.Close()
	poll := time.NewTicker(streamPoll)
	defer poll.Stop()
	quiet := time.Now()
	for {
		ended, sent, err := r.drain(ctx, send)
		if err != nil || ended {
			return err
		}
		if sent {
			quiet = time.Now()
		}
		select {
		case <-ctx.Done():
			return nil
		case d := <-r.deltas:
			if err := sendDelta(d, send); err != nil {
				return err
			}
			quiet = time.Now()
		case <-poll.C:
			if time.Since(quiet) > streamKeepAlive {
				if err := send(StreamItem{}); err != nil {
					return err
				}
				quiet = time.Now()
			}
		}
	}
}

// drain sends the stored events not seen yet. The stream ends when the last of them says that the run
// is not running; an older one may only be a pause that is over.
func (r *RunStream) drain(ctx context.Context, send func(StreamItem) error) (ended, sent bool, err error) {
	for {
		events, err := r.store.Events(ctx, r.Run, r.after, eventPage)
		if err != nil {
			if ctx.Err() != nil {
				return true, sent, nil //nolint:nilerr // the client left
			}
			return false, sent, err
		}
		// A fragment is published before the event that completes it is stored, so what is waiting now
		// belongs before these events.
		if err := r.flushDeltas(send); err != nil {
			return false, sent, err
		}
		for _, e := range events {
			if err := send(StreamItem{Seq: e.Seq, Type: e.Type, Data: e.Data}); err != nil {
				return false, sent, err
			}
			r.after, sent = e.Seq, true
		}
		if len(events) == eventPage {
			continue
		}
		return len(events) > 0 && stops(events[len(events)-1]), sent, nil
	}
}

func (r *RunStream) flushDeltas(send func(StreamItem) error) error {
	for {
		select {
		case d := <-r.deltas:
			if err := sendDelta(d, send); err != nil {
				return err
			}
		default:
			return nil
		}
	}
}

// sendDelta sends a fragment. One without a type only announces that events were stored.
func sendDelta(d agent.Delta, send func(StreamItem) error) error {
	if d.Type == "" {
		return nil
	}
	data, err := json.Marshal(d)
	if err != nil {
		return err
	}
	return send(StreamItem{Type: d.Type, Data: data})
}

func stops(e conversation.Event) bool {
	var d struct{ Status conversation.RunStatus }
	return e.Type == "run_status" && json.Unmarshal(e.Data, &d) == nil && d.Status != conversation.RunRunning
}
