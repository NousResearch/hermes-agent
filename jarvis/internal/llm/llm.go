// Package llm defines the vendor-neutral language model port. Nothing here names a vendor.
package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// Role is the author of a message.
type Role string

// Roles. The system prompt travels in Request.System, not as a message.
const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ToolCall is a request of the model to run a tool. Arguments is the raw text the model wrote, which
// may not be valid JSON.
type ToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Message is one turn of the conversation.
type Message struct {
	Role       Role
	Content    string
	Reasoning  string // the model's thinking, replayed to providers that ask for it
	ToolCalls  []ToolCall
	ToolCallID string // on tool messages, the call being answered
	ToolName   string
}

// ToolDef describes a tool to the model.
type ToolDef struct {
	Name        string
	Description string
	Parameters  json.RawMessage // JSON Schema
}

// ToolChoice restricts how the model may use tools.
type ToolChoice string

// Tool choices.
const (
	ToolAuto     ToolChoice = ""
	ToolNone     ToolChoice = "none"
	ToolRequired ToolChoice = "required"
)

// Schema asks for a structured output that follows a JSON Schema.
type Schema struct {
	Name   string
	Schema json.RawMessage
}

// Effort is how much the model should think. Providers map it to what they support.
type Effort string

// Reasoning efforts.
const (
	EffortDefault Effort = ""
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortMax     Effort = "max"
)

// Request is one inference.
type Request struct {
	Model       string // empty uses the provider's default model
	System      string
	Messages    []Message
	Tools       []ToolDef
	ToolChoice  ToolChoice
	Output      *Schema
	Effort      Effort
	MaxTokens   int
	Temperature *float64
}

// Usage counts tokens. Input includes Cached; Output includes Reasoning.
type Usage struct {
	Input     int64 `json:"input"`
	Output    int64 `json:"output"`
	Cached    int64 `json:"cached"`
	Reasoning int64 `json:"reasoning"`
}

// Total is what counts against a token budget.
func (u Usage) Total() int64 { return u.Input + u.Output }

// Add sums two usages.
func (u Usage) Add(o Usage) Usage {
	return Usage{u.Input + o.Input, u.Output + o.Output, u.Cached + o.Cached, u.Reasoning + o.Reasoning}
}

// FinishReason says why the model stopped.
type FinishReason string

// Finish reasons.
const (
	FinishStop      FinishReason = "stop"
	FinishToolCalls FinishReason = "tool_calls"
	FinishLength    FinishReason = "length"
	FinishFilter    FinishReason = "content_filter"
)

// Response is a complete model answer.
type Response struct {
	Message  Message
	Finish   FinishReason
	Usage    Usage
	Provider string
	Model    string
}

// EventKind classifies a streaming event.
type EventKind string

// Streaming events.
const (
	EventText      EventKind = "text"
	EventReasoning EventKind = "reasoning"
	// EventReset tells the listener to discard what this inference streamed: the attempt failed and
	// another one starts from zero.
	EventReset EventKind = "reset"
)

// StreamEvent is a fragment of an answer in progress.
type StreamEvent struct {
	Kind EventKind
	Text string
}

// StreamFunc receives fragments, in order and never concurrently. It may be nil.
type StreamFunc func(StreamEvent)

// Emit calls f if it is set.
func (f StreamFunc) Emit(kind EventKind, text string) {
	if f != nil {
		f(StreamEvent{kind, text})
	}
}

// Provider runs inferences. Implementations stream fragments to onEvent and return the assembled
// answer; failures are *Error.
type Provider interface {
	Name() string
	Complete(ctx context.Context, req Request, onEvent StreamFunc) (*Response, error)
}

// EmbedKind tells asymmetric embedding models which side of the search a text is on.
type EmbedKind string

// Embedding kinds.
const (
	EmbedDocument EmbedKind = "document"
	EmbedQuery    EmbedKind = "query"
)

// Embedder turns texts into vectors.
type Embedder interface {
	Model() string
	Embed(ctx context.Context, kind EmbedKind, texts []string) ([][]float32, error)
}

// ErrorKind classifies a provider failure by what can be done about it.
type ErrorKind string

// Error kinds.
const (
	ErrAuth            ErrorKind = "auth"
	ErrBilling         ErrorKind = "billing"
	ErrRateLimit       ErrorKind = "rate_limit"
	ErrOverloaded      ErrorKind = "overloaded"
	ErrServer          ErrorKind = "server"
	ErrTimeout         ErrorKind = "timeout"
	ErrNetwork         ErrorKind = "network"
	ErrContextOverflow ErrorKind = "context_overflow"
	ErrBadRequest      ErrorKind = "bad_request"
	ErrModelNotFound   ErrorKind = "model_not_found"
	ErrContentPolicy   ErrorKind = "content_policy"
	ErrMalformed       ErrorKind = "malformed_response"
)

// Error is a classified provider failure.
type Error struct {
	Kind       ErrorKind
	Provider   string
	Status     int
	Message    string
	RetryAfter time.Duration // zero when the provider did not say
	Err        error
}

func (e *Error) Error() string {
	s := fmt.Sprintf("%s: %s", e.Provider, e.Kind)
	if e.Status != 0 {
		s += fmt.Sprintf(" (HTTP %d)", e.Status)
	}
	if e.Message != "" {
		s += ": " + e.Message
	}
	return s
}

func (e *Error) Unwrap() error { return e.Err }

// Retryable reports whether the same request may succeed on the same provider later.
func (e *Error) Retryable() bool {
	switch e.Kind {
	case ErrRateLimit, ErrOverloaded, ErrServer, ErrTimeout, ErrNetwork, ErrMalformed:
		return true
	default:
		return false
	}
}

// Fallback reports whether another provider or model could serve the request.
func (e *Error) Fallback() bool {
	switch e.Kind {
	case ErrContextOverflow, ErrBadRequest:
		return false // the request itself is the problem
	default:
		return true
	}
}

// KindOf returns the kind of a provider error, or "".
func KindOf(err error) ErrorKind {
	var e *Error
	if errors.As(err, &e) {
		return e.Kind
	}
	return ""
}
