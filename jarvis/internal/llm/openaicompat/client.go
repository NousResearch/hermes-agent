// Package openaicompat speaks the chat-completions protocol that most inference servers accept.
// Vendors differ in details; a Dialect holds those differences.
package openaicompat

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

// Dialect adapts the generic protocol to one vendor.
type Dialect struct {
	// Name identifies the provider in errors, logs and metrics.
	Name string
	// Adjust edits the request body before it is sent.
	Adjust func(req llm.Request, body *Body)
	// EmbedInput returns extra fields for an embeddings request.
	EmbedInput func(kind llm.EmbedKind) map[string]any
}

// Options configure a client.
type Options struct {
	BaseURL string
	APIKey  string
	Model   string // default model
	Dialect Dialect
	// Idle bounds the silence between two chunks of a stream, and the wait for the first one.
	Idle time.Duration
	// Total bounds a whole request.
	Total time.Duration
	HTTP  *http.Client
}

// errTotal tells this client's own deadline from the caller's.
var errTotal = errors.New("request deadline")

// Client is an llm.Provider over HTTP.
type Client struct{ o Options }

// New builds a client.
func New(o Options) *Client {
	if o.HTTP == nil {
		t := http.DefaultTransport.(*http.Transport).Clone()
		t.MaxIdleConnsPerHost = 16
		o.HTTP = &http.Client{Transport: t, CheckRedirect: func(*http.Request, []*http.Request) error {
			return errors.New("the inference endpoint redirected; refusing to resend the conversation")
		}}
	}
	return &Client{o}
}

// Name implements llm.Provider.
func (c *Client) Name() string { return c.o.Dialect.Name }

// Body is the wire request. Dialects may change any field and add vendor fields to Extra.
type Body struct {
	Model          string         `json:"model"`
	Messages       []Message      `json:"messages"`
	Tools          []Tool         `json:"tools,omitempty"`
	ToolChoice     string         `json:"tool_choice,omitempty"`
	ResponseFormat any            `json:"response_format,omitempty"`
	Effort         string         `json:"reasoning_effort,omitempty"`
	MaxTokens      int            `json:"max_tokens,omitempty"`
	Temperature    *float64       `json:"temperature,omitempty"`
	Stream         bool           `json:"stream"`
	StreamOptions  map[string]any `json:"stream_options,omitempty"`
}

// Message is the wire form of a message.
type Message struct {
	Role             string     `json:"role"`
	Content          *string    `json:"content"`
	ReasoningContent *string    `json:"reasoning_content,omitempty"`
	ToolCalls        []WireCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
	Name             string     `json:"name,omitempty"`
}

// WireCall is the wire form of a tool call. Index only appears in streams.
type WireCall struct {
	Index    *int         `json:"index,omitempty"`
	ID       string       `json:"id,omitempty"`
	Type     string       `json:"type,omitempty"`
	Function WireFunction `json:"function"`
}

// WireFunction is the name and raw arguments of a call.
type WireFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments"`
}

// Tool is the wire form of a tool definition.
type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// ToolFunction describes a callable function.
type ToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

func (c *Client) body(req llm.Request) Body {
	b := Body{
		Model: req.Model, Effort: string(req.Effort), MaxTokens: req.MaxTokens, Temperature: req.Temperature,
		Stream: true, StreamOptions: map[string]any{"include_usage": true},
	}
	if b.Model == "" {
		b.Model = c.o.Model
	}
	if req.System != "" {
		b.Messages = append(b.Messages, Message{Role: "system", Content: &req.System})
	}
	for _, m := range req.Messages {
		w := Message{Role: string(m.Role), Content: &m.Content, ToolCallID: m.ToolCallID, Name: m.ToolName}
		if len(m.ToolCalls) > 0 {
			if m.Content == "" {
				w.Content = nil
			}
			if m.Reasoning != "" {
				w.ReasoningContent = &m.Reasoning
			}
			for _, tc := range m.ToolCalls {
				w.ToolCalls = append(w.ToolCalls, WireCall{ID: tc.ID, Type: "function", Function: WireFunction{tc.Name, tc.Arguments}})
			}
		}
		b.Messages = append(b.Messages, w)
	}
	for _, t := range req.Tools {
		b.Tools = append(b.Tools, Tool{"function", ToolFunction(t)})
	}
	if len(b.Tools) > 0 {
		b.ToolChoice = string(req.ToolChoice)
	}
	if req.Output != nil {
		b.ResponseFormat = map[string]any{"type": "json_schema", "json_schema": map[string]any{
			"name": req.Output.Name, "schema": req.Output.Schema, "strict": true}}
	}
	if c.o.Dialect.Adjust != nil {
		c.o.Dialect.Adjust(req, &b)
	}
	return b
}

// Complete implements llm.Provider.
func (c *Client) Complete(ctx context.Context, req llm.Request, onEvent llm.StreamFunc) (*llm.Response, error) {
	ctx, cancel := context.WithTimeoutCause(ctx, c.o.Total, errTotal)
	defer cancel()
	watch := newIdleWatch(ctx, c.o.Idle)
	defer watch.stop()

	resp, err := c.post(watch.ctx, "/chat/completions", c.body(req), "text/event-stream")
	if err != nil {
		return nil, c.classifyTransport(watch, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, c.classifyStatus(resp)
	}
	a := newAssembler(onEvent)
	if kind, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); kind == "application/json" {
		// Some servers ignore stream=true and answer at once.
		var whole chunk
		if err := json.NewDecoder(resp.Body).Decode(&whole); err != nil {
			return nil, c.fail(llm.ErrMalformed, "the answer is not valid JSON", err)
		}
		if err := c.apply(a, whole); err != nil {
			return nil, err
		}
		a.done = true
	} else if err := c.readStream(watch, resp.Body, a); err != nil {
		return nil, err
	}
	out, err := a.response()
	if err != nil {
		return nil, c.fail(llm.ErrMalformed, err.Error(), nil)
	}
	out.Provider = c.Name()
	return out, nil
}

func (c *Client) apply(a *assembler, ch chunk) error {
	if ch.Error != nil {
		return c.classifyBody(0, ch.Error.text(), 0)
	}
	a.add(ch)
	return nil
}

func (c *Client) readStream(watch *idleWatch, body io.Reader, a *assembler) error {
	events := newEventReader(body)
	for {
		data, err := events.next()
		watch.touch()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return c.classifyTransport(watch, err)
		}
		if data == "[DONE]" {
			a.done = true
			break
		}
		var ch chunk
		if err := json.Unmarshal([]byte(data), &ch); err != nil {
			return c.fail(llm.ErrMalformed, "invalid JSON in the stream", err)
		}
		if err := c.apply(a, ch); err != nil {
			return err
		}
	}
	// A stream that ends without [DONE] or a finish reason was cut. Its partial tool calls must not
	// run, so the whole attempt fails.
	if !a.done && a.finish == "" {
		return c.fail(llm.ErrNetwork, "the stream ended before the answer was complete", io.ErrUnexpectedEOF)
	}
	return nil
}

func (c *Client) post(ctx context.Context, path string, body any, accept string) (*http.Response, error) {
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.o.BaseURL+path, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", accept)
	if c.o.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.o.APIKey)
	}
	return c.o.HTTP.Do(req)
}

func (c *Client) fail(kind llm.ErrorKind, message string, err error) *llm.Error {
	return &llm.Error{Kind: kind, Provider: c.Name(), Message: message, Err: err}
}

// classifyTransport explains a failure without an HTTP status. A cancelled caller gets its own
// context error back, so nobody retries on its behalf.
func (c *Client) classifyTransport(w *idleWatch, err error) error {
	if w.idled() {
		return c.fail(llm.ErrTimeout, fmt.Sprintf("no data for %s", c.o.Idle), err)
	}
	switch cause := context.Cause(w.parent); {
	case errors.Is(cause, errTotal):
		return c.fail(llm.ErrTimeout, fmt.Sprintf("no complete answer in %s", c.o.Total), err)
	case cause != nil:
		return cause
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return c.fail(llm.ErrTimeout, "network timeout", err)
	}
	// url.Error repeats the method and URL; the cause is enough and shorter.
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		err = urlErr.Err
	}
	return c.fail(llm.ErrNetwork, err.Error(), err)
}

func (c *Client) classifyStatus(resp *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	message := strings.TrimSpace(string(raw)) // NVIDIA answers 401 with plain text
	var body struct {
		Error  wireError `json:"error"`
		Detail any       `json:"detail"`
		Title  string    `json:"title"`
	}
	if json.Unmarshal(raw, &body) == nil {
		switch {
		case body.Error.text() != "":
			message = body.Error.text()
		case body.Detail != nil:
			message = fmt.Sprint(body.Detail)
		case body.Title != "":
			message = body.Title
		}
	}
	return c.classifyBody(resp.StatusCode, message, retryAfter(resp.Header, time.Now()))
}

var overflowHints = []string{"context length", "context_length", "maximum context", "context window", "too many tokens", "prompt is too long", "maximum input"}

func (c *Client) classifyBody(status int, message string, after time.Duration) error {
	if len(message) > 500 {
		message = strings.ToValidUTF8(message[:500], "") + "…"
	}
	e := &llm.Error{Provider: c.Name(), Status: status, Message: message, RetryAfter: after}
	low := strings.ToLower(message)
	switch {
	case containsAny(low, overflowHints) || status == http.StatusRequestEntityTooLarge:
		e.Kind = llm.ErrContextOverflow
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		e.Kind = llm.ErrAuth
	case status == http.StatusPaymentRequired || containsAny(low, []string{"insufficient_quota", "insufficient credit", "credits exhausted"}):
		e.Kind = llm.ErrBilling
	case status == http.StatusNotFound || status == http.StatusGone:
		e.Kind = llm.ErrModelNotFound
	case status == http.StatusRequestTimeout || status == http.StatusGatewayTimeout:
		e.Kind = llm.ErrTimeout
	case status == http.StatusTooManyRequests:
		e.Kind = llm.ErrRateLimit
	case status == http.StatusServiceUnavailable || status == 529 || strings.Contains(low, "overloaded"):
		e.Kind = llm.ErrOverloaded
	case containsAny(low, []string{"content policy", "content_policy", "content_filter", "safety"}) && status < 500:
		e.Kind = llm.ErrContentPolicy
	case status >= 500 || status == 0:
		e.Kind = llm.ErrServer
	default:
		e.Kind = llm.ErrBadRequest
	}
	return e
}

func containsAny(s string, hints []string) bool {
	for _, h := range hints {
		if strings.Contains(s, h) {
			return true
		}
	}
	return false
}

// retryAfter reads both forms of the Retry-After header.
func retryAfter(h http.Header, now time.Time) time.Duration {
	v := h.Get("Retry-After")
	if v == "" {
		return 0
	}
	if s, err := strconv.ParseFloat(v, 64); err == nil && s > 0 {
		return time.Duration(s * float64(time.Second))
	}
	if at, err := http.ParseTime(v); err == nil && at.After(now) {
		return at.Sub(now)
	}
	return 0
}
