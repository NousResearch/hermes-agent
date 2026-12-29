// Package conversation holds the entities of a dialogue: sessions, messages and runs.
package conversation

import (
	"encoding/json"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

// SessionKind says who started a session.
type SessionKind string

// Session kinds.
const (
	Interactive SessionKind = "interactive"
	Background  SessionKind = "background" // tasks and schedules
	Subagent    SessionKind = "subagent"
)

// Session is one conversation of a user with the agent.
type Session struct {
	ID           uuid.UUID   `json:"id"`
	UserID       uuid.UUID   `json:"user_id"`
	Kind         SessionKind `json:"kind"`
	Title        string      `json:"title"`
	SystemPrompt string      `json:"-"`
	Tools        []string    `json:"tools"`
	Permissions  []string    `json:"permissions"`
	Attended     bool        `json:"attended"`
	Depth        int         `json:"depth"`
	CreatedAt    time.Time   `json:"created_at"`
	UpdatedAt    time.Time   `json:"updated_at"`
}

// MessageKind tells ordinary messages from the ones the engine writes.
type MessageKind string

// Message kinds.
const (
	KindMessage MessageKind = "message"
	KindSteer   MessageKind = "steer"   // sent by the user while a run was in progress
	KindNotice  MessageKind = "notice"  // guidance written by the engine, not by the user
	KindSummary MessageKind = "summary" // replaces compacted messages
	KindPruned  MessageKind = "pruned"  // a tool result reduced to one line
)

// Message is a stored turn.
type Message struct {
	ID         int64          `json:"id"`
	SessionID  uuid.UUID      `json:"session_id"`
	RunID      uuid.UUID      `json:"run_id"`
	Seq        int            `json:"seq"`
	Role       llm.Role       `json:"role"`
	Kind       MessageKind    `json:"kind"`
	Content    string         `json:"content"`
	Context    string         `json:"context,omitempty"`
	Reasoning  string         `json:"reasoning,omitempty"`
	ToolCalls  []llm.ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	ToolName   string         `json:"tool_name,omitempty"`
	Compacted  bool           `json:"compacted"`
	CreatedAt  time.Time      `json:"created_at"`
}

// ForModel renders the message as the model sees it.
func (m Message) ForModel() llm.Message {
	out := llm.Message{Role: m.Role, Content: m.Content, Reasoning: m.Reasoning, ToolCalls: m.ToolCalls, ToolCallID: m.ToolCallID, ToolName: m.ToolName}
	if m.Context != "" {
		out.Content += "\n\n" + m.Context
	}
	return out
}

// RunStatus is the state of a run.
type RunStatus string

// Run states. The last three are final.
const (
	RunQueued          RunStatus = "queued"
	RunRunning         RunStatus = "running"
	RunWaitingApproval RunStatus = "waiting_approval"
	RunSucceeded       RunStatus = "succeeded"
	RunFailed          RunStatus = "failed"
	RunCancelled       RunStatus = "cancelled"
)

// Final reports whether the run can no longer change.
func (s RunStatus) Final() bool { return s == RunSucceeded || s == RunFailed || s == RunCancelled }

// Run is one execution of the agent inside a session, from a user message to an answer.
type Run struct {
	ID              uuid.UUID     `json:"id"`
	SessionID       uuid.UUID     `json:"session_id"`
	UserID          uuid.UUID     `json:"user_id"`
	ParentID        *uuid.UUID    `json:"parent_run_id,omitempty"`
	Status          RunStatus     `json:"status"`
	StopReason      string        `json:"stop_reason,omitempty"`
	Error           string        `json:"error,omitempty"`
	Iterations      int           `json:"iterations"`
	MaxIterations   int           `json:"max_iterations"`
	InputTokens     int64         `json:"input_tokens"`
	OutputTokens    int64         `json:"output_tokens"`
	TokenBudget     int64         `json:"token_budget"`
	Active          time.Duration `json:"-"`
	Attempts        int           `json:"-"`
	CancelRequested bool          `json:"cancel_requested,omitempty"`
	CreatedAt       time.Time     `json:"created_at"`
	StartedAt       *time.Time    `json:"started_at,omitempty"`
	FinishedAt      *time.Time    `json:"finished_at,omitempty"`
	LeaseToken      int64         `json:"-"`
}

// Signal is what a heartbeat brings back to the process that executes a run.
type Signal int

// Signals.
const (
	SignalNone   Signal = iota
	SignalCancel        // the user cancelled the run
	SignalPause         // the emergency stop is on: hand the run back to the queue
)

// Lease identifies one ownership of a run. The token grows each time the run changes hands, so
// writes from a previous owner are recognised and refused.
type Lease struct {
	RunID uuid.UUID
	Token int64
}

// Lease returns the ownership this copy of the run was read under.
func (r Run) Lease() Lease { return Lease{r.ID, r.LeaseToken} }

// Event is a durable entry of a run's history.
type Event struct {
	Seq       int64           `json:"seq"`
	Type      string          `json:"type"`
	Data      json.RawMessage `json:"data"`
	CreatedAt time.Time       `json:"created_at"`
}

// NewRun is a run to create together with the user message that starts it.
type NewRun struct {
	ID             uuid.UUID
	SessionID      uuid.UUID
	UserID         uuid.UUID
	ParentID       *uuid.UUID
	Session        *Session // set to create the session in the same transaction
	Message        string
	IdempotencyKey string
	MaxIterations  int
	TokenBudget    int64
	Delay          time.Duration // keeps workers away while the creator runs it itself
}

// Progress is what an inference changed.
type Progress struct {
	Iterations   int
	InputTokens  int64
	OutputTokens int64
	Active       time.Duration
	Messages     []Message // the answer, and the engine's notice about it if any
}

// Compaction replaces part of the context with something shorter.
type Compaction struct {
	SessionID    uuid.UUID
	Remove       []int64
	Insert       []Message // Seq says where each one goes
	SystemPrompt string    // rebuilt prompt, or "" to keep the current one
}

// PassEnd is how an execution pass left the run.
type PassEnd struct {
	Status     RunStatus
	StopReason string
	Error      string
	Active     time.Duration
	// Voluntary hand-overs do not count as failed attempts.
	Voluntary bool
}
