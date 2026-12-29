// Package testllm is a scripted model behind a real HTTP server that speaks the OpenAI-compatible
// protocol. Only tests use it.
package testllm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// Message is a message the model received.
type Message struct {
	Role       string `json:"role"`
	Content    string `json:"content"`
	ToolCallID string `json:"tool_call_id"`
	ToolCalls  []struct {
		ID       string `json:"id"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
}

// Request is an inference the model was asked for.
type Request struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Tools    []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	} `json:"tools"`
}

// Last returns the last message.
func (r Request) Last() Message { return r.Messages[len(r.Messages)-1] }

// System returns the system prompt.
func (r Request) System() string { return r.Messages[0].Content }

// Text joins every message.
func (r Request) Text() string {
	var b strings.Builder
	for _, m := range r.Messages {
		b.WriteString(m.Content + "\n")
	}
	return b.String()
}

// Has reports whether a tool was offered, by wire name.
func (r Request) Has(tool string) bool {
	for _, t := range r.Tools {
		if t.Function.Name == tool {
			return true
		}
	}
	return false
}

// Call is a tool call to answer with.
type Call struct {
	Name string
	Args any
}

// Reply is an answer of the model.
type Reply struct {
	Text  string
	Calls []Call
}

// Say answers with text.
func Say(format string, args ...any) Reply { return Reply{Text: fmt.Sprintf(format, args...)} }

// Use answers with one tool call.
func Use(name string, args any) Reply { return Reply{Calls: []Call{{name, args}}} }

// Server is the scripted provider.
type Server struct {
	URL string
	// Embed computes vectors; nil refuses embeddings.
	Embed func(text string) []float32

	mu   sync.Mutex
	seen []Request
}

// Seen returns the requests received so far.
func (s *Server) Seen() []Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]Request(nil), s.seen...)
}

// New starts a server that answers with think, which may be called concurrently.
func New(t testing.TB, think func(Request) Reply) *Server {
	s := &Server{}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req Request
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		s.mu.Lock()
		s.seen = append(s.seen, req)
		n := len(s.seen)
		s.mu.Unlock()
		reply := think(req)
		w.Header().Set("Content-Type", "text/event-stream")
		send := func(delta map[string]any, finish any) {
			b, _ := json.Marshal(map[string]any{"id": "x", "choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
			w.(http.Flusher).Flush()
		}
		for word := range strings.SplitAfterSeq(reply.Text, " ") {
			if word != "" {
				send(map[string]any{"content": word}, nil)
			}
		}
		finish := "stop"
		for i, c := range reply.Calls {
			finish = "tool_calls"
			args, _ := json.Marshal(c.Args)
			send(map[string]any{"tool_calls": []any{map[string]any{"index": i, "id": fmt.Sprintf("call_%d_%d", n, i), "type": "function",
				"function": map[string]any{"name": c.Name, "arguments": string(args)}}}}, nil)
		}
		send(map[string]any{}, finish)
		fmt.Fprint(w, "data: {\"id\":\"x\",\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n")
	})
	mux.HandleFunc("POST /v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Input []string }
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || s.Embed == nil {
			http.Error(w, "no embeddings", http.StatusBadRequest)
			return
		}
		var data []any
		for i, text := range req.Input {
			data = append(data, map[string]any{"index": i, "embedding": s.Embed(text)})
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	s.URL = srv.URL + "/v1"
	return s
}
