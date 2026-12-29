package http

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
)

// encodeRun answers a started run: as events when the client asked for a stream, or as JSON.
func encodeRun(ctx context.Context, w http.ResponseWriter, response any) error {
	if s, ok := response.(*api.RunStream); ok {
		return encodeEvents(ctx, w, s)
	}
	return writeJSON(w, http.StatusAccepted, response)
}

// encodeEvents writes server-sent events. Stored events carry an id, so a client that reconnects with
// Last-Event-ID misses nothing.
func encodeEvents(ctx context.Context, w http.ResponseWriter, response any) error {
	stream := response.(*api.RunStream)
	out := http.NewResponseController(w)
	// The read timeout of the server covers slow uploads. Here it would cut the stream.
	_ = out.SetReadDeadline(time.Time{})
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set(RunHeader, stream.Run.String())
	h.Set("X-Accel-Buffering", "no") // nginx and similar proxies would hold the events back
	w.WriteHeader(http.StatusOK)
	if err := out.Flush(); err != nil {
		stream.Close()
		return err
	}
	// The status line is gone, so a failure can only end the stream; the client resumes from its id.
	_ = stream.Each(ctx, func(e api.StreamItem) error {
		var err error
		switch {
		case e.Type == "":
			_, err = fmt.Fprint(w, ": keep-alive\n\n")
		case e.Seq == 0:
			_, err = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", e.Type, e.Data)
		default:
			_, err = fmt.Fprintf(w, "id: %d\nevent: %s\ndata: %s\n\n", e.Seq, e.Type, e.Data)
		}
		if err != nil {
			return err
		}
		return out.Flush()
	})
	return nil
}

// RunHeader carries the ID of the run that a stream follows.
const RunHeader = "Jarvis-Run-Id"

// Event is a server-sent event as a client reads it.
type Event struct {
	ID, Type string
	Data     []byte
}

// ReadEvents parses a stream written by this package. A stream that ends without error may still be
// incomplete: the caller checks the last run_status.
func ReadEvents(r io.Reader, handle func(Event) error) error {
	s := bufio.NewScanner(r)
	s.Buffer(nil, 32<<20)
	var e Event
	for s.Scan() {
		field, value, _ := strings.Cut(s.Text(), ": ")
		switch field {
		case "id":
			e.ID = value
		case "event":
			e.Type = value
		case "data":
			e.Data = []byte(value)
		case "":
			if e.Type != "" {
				if err := handle(e); err != nil {
					return err
				}
			}
			e = Event{}
		}
	}
	return s.Err()
}
