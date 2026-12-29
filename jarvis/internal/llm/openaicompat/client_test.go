package openaicompat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

func serve(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return New(Options{BaseURL: srv.URL, APIKey: "k", Model: "m", Dialect: Dialect{Name: "test"}, Idle: 200 * time.Millisecond, Total: 2 * time.Second})
}

func sse(w http.ResponseWriter, lines ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, l := range lines {
		fmt.Fprintf(w, "data: %s\n\n", l)
		w.(http.Flusher).Flush()
	}
}

func TestStreamAssemblesTextReasoningAndParallelCalls(t *testing.T) {
	var sent map[string]any
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" || r.Header.Get("Authorization") != "Bearer k" {
			t.Errorf("request %s auth %q", r.URL.Path, r.Header.Get("Authorization"))
		}
		_ = json.NewDecoder(r.Body).Decode(&sent)
		sse(w,
			`{"model":"real","choices":[{"delta":{"role":"assistant","content":""}}]}`,
			`{"choices":[{"delta":{"reasoning_content":"think"}}]}`,
			`{"choices":[{"delta":{"content":"Hel"}}]}`,
			`{"choices":[{"delta":{"content":"lo"}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":""}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"g","arguments":"{\"y\""}},{"index":0,"function":{"arguments":"{\"x\":"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}},{"index":1,"function":{"arguments":":2}"}}]},"finish_reason":"tool_calls"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4}}}`,
			`[DONE]`)
	})
	var text, thinking string
	resp, err := c.Complete(t.Context(), llm.Request{System: "sys", Messages: []llm.Message{
		{Role: llm.RoleUser, Content: "hi"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "z", Name: "f", Arguments: "{}"}}, Reasoning: "r"},
		{Role: llm.RoleTool, ToolCallID: "z", ToolName: "f", Content: "ok"},
	}, Tools: []llm.ToolDef{{Name: "f", Parameters: json.RawMessage(`{"type":"object"}`)}}}, func(e llm.StreamEvent) {
		if e.Kind == llm.EventText {
			text += e.Text
		} else {
			thinking += e.Text
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	m := resp.Message
	if m.Content != "Hello" || text != "Hello" || m.Reasoning != "think" || thinking != "think" {
		t.Errorf("content %q streamed %q reasoning %q", m.Content, text, m.Reasoning)
	}
	want := []llm.ToolCall{{ID: "a", Name: "f", Arguments: `{"x":1}`}, {ID: "b", Name: "g", Arguments: `{"y":2}`}}
	if len(m.ToolCalls) != 2 || m.ToolCalls[0] != want[0] || m.ToolCalls[1] != want[1] {
		t.Errorf("calls = %+v", m.ToolCalls)
	}
	if resp.Finish != llm.FinishToolCalls || resp.Usage.Input != 10 || resp.Usage.Cached != 4 || resp.Model != "real" {
		t.Errorf("resp = %+v", resp)
	}
	msgs := sent["messages"].([]any)
	if len(msgs) != 4 || msgs[0].(map[string]any)["role"] != "system" || msgs[2].(map[string]any)["content"] != nil || msgs[3].(map[string]any)["tool_call_id"] != "z" {
		t.Errorf("wire messages = %v", msgs)
	}
}

func TestCallsThatShareIndexZeroStaySeparate(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		sse(w, `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"b","function":{"name":"g","arguments":"{}"}}]},"finish_reason":"stop"}]}`, `[DONE]`)
	})
	resp, err := c.Complete(t.Context(), llm.Request{}, nil)
	if err != nil || len(resp.Message.ToolCalls) != 2 || resp.Finish != llm.FinishToolCalls {
		t.Fatalf("resp = %+v, err = %v", resp, err)
	}
}

func TestServerThatIgnoresStreaming(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"whole"},"finish_reason":"stop"}]}`)
	})
	resp, err := c.Complete(t.Context(), llm.Request{}, nil)
	if err != nil || resp.Message.Content != "whole" {
		t.Fatalf("resp = %+v, err = %v", resp, err)
	}
}

func TestFailuresAreClassified(t *testing.T) {
	status := func(code int, body string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Retry-After", "7")
			w.WriteHeader(code)
			_, _ = io.WriteString(w, body)
		}
	}
	for name, tc := range map[string]struct {
		h    http.HandlerFunc
		want llm.ErrorKind
	}{
		"plain text 401":  {status(401, "Unauthorized access"), llm.ErrAuth},
		"rate limit":      {status(429, `{"error":{"message":"slow down"}}`), llm.ErrRateLimit},
		"quota as 429":    {status(429, `{"error":{"message":"x","code":"insufficient_quota"}}`), llm.ErrBilling},
		"overflow":        {status(400, `{"error":"This model's maximum context length is 10 tokens"}`), llm.ErrContextOverflow},
		"too large":       {status(413, ``), llm.ErrContextOverflow},
		"out of credit":   {status(402, `{"error":{"message":"pay first"}}`), llm.ErrBilling},
		"forbidden":       {status(403, ``), llm.ErrAuth},
		"gateway timeout": {status(504, ``), llm.ErrTimeout},
		"bad request":     {status(400, `{"detail":"nope"}`), llm.ErrBadRequest},
		"missing model":   {status(404, `{"title":"Not Found"}`), llm.ErrModelNotFound},
		"server":          {status(500, ``), llm.ErrServer},
		"overloaded":      {status(503, ``), llm.ErrOverloaded},
		"error in stream": {func(w http.ResponseWriter, _ *http.Request) { sse(w, `{"error":{"message":"boom"}}`) }, llm.ErrServer},
		"garbage":         {func(w http.ResponseWriter, _ *http.Request) { sse(w, `{"cho`) }, llm.ErrMalformed},
		"empty answer": {func(w http.ResponseWriter, _ *http.Request) {
			sse(w, `{"choices":[{"finish_reason":"stop"}]}`, `[DONE]`)
		}, llm.ErrMalformed},
		"cut stream": {func(w http.ResponseWriter, _ *http.Request) {
			sse(w, `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"rm","arguments":"{\"path\":\"/tm"}}]}}]}`)
		}, llm.ErrNetwork},
		"silence": {func(w http.ResponseWriter, r *http.Request) {
			sse(w, `{"choices":[{"delta":{"content":"a"}}]}`)
			select {
			case <-r.Context().Done():
			case <-time.After(time.Second):
			}
		}, llm.ErrTimeout},
	} {
		t.Run(name, func(t *testing.T) {
			resp, err := serve(t, tc.h).Complete(t.Context(), llm.Request{}, nil)
			if resp != nil || llm.KindOf(err) != tc.want {
				t.Fatalf("resp %+v err %v, want kind %s", resp, err, tc.want)
			}
			var e *llm.Error
			if errors.As(err, &e) && e.Status == 429 && e.RetryAfter != 7*time.Second {
				t.Errorf("RetryAfter = %s", e.RetryAfter)
			}
		})
	}
}

func TestCallerCancellationIsNotAProviderError(t *testing.T) {
	started := make(chan struct{})
	c := serve(t, func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done()
	})
	stop := errors.New("user pressed stop")
	ctx, cancel := context.WithCancelCause(t.Context())
	go func() { <-started; cancel(stop) }()
	if _, err := c.Complete(ctx, llm.Request{}, nil); !errors.Is(err, stop) || llm.KindOf(err) != "" {
		t.Errorf("err = %v", err)
	}
}

func TestRefusesRedirects(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "https://example.com/", http.StatusTemporaryRedirect)
	})
	if _, err := c.Complete(t.Context(), llm.Request{}, nil); err == nil || !strings.Contains(err.Error(), "redirect") {
		t.Errorf("err = %v", err)
	}
}

func TestEmbeddingsKeepInputOrder(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"data":[{"index":1,"embedding":[2]},{"index":0,"embedding":[1]}]}`)
	})
	v, err := (&Embedder{c}).Embed(t.Context(), llm.EmbedQuery, []string{"a", "b"})
	if err != nil || v[0][0] != 1 || v[1][0] != 2 {
		t.Fatalf("v = %v, err = %v", v, err)
	}
	if _, err := (&Embedder{c}).Embed(t.Context(), llm.EmbedQuery, []string{"a", "b", "c"}); llm.KindOf(err) != llm.ErrMalformed {
		t.Errorf("a missing vector passed: %v", err)
	}
}
