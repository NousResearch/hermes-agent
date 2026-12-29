// Package session has the tools that look at the agent's own work: its plan, the outputs that did not
// fit the context, and earlier conversations.
package session

import (
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Store is the persistence these tools need.
type Store interface {
	FullOutput(ctx context.Context, user, session uuid.UUID, callID string) (string, error)
	Plan(ctx context.Context, session uuid.UUID) ([]PlanItem, error)
	SavePlan(ctx context.Context, session uuid.UUID, items []PlanItem) error
	// SearchMessages returns the best message of each other session that matches any term.
	SearchMessages(ctx context.Context, user, except uuid.UUID, terms []string, limit int) ([]Hit, error)
}

// PlanItem is a step of the plan.
type PlanItem struct {
	Text   string `json:"text"`
	Status string `json:"status"`
}

// Hit is a message found in another conversation.
type Hit struct {
	Session uuid.UUID `json:"session"`
	Title   string    `json:"title"`
	Role    string    `json:"role"`
	At      time.Time `json:"at"`
	Excerpt string    `json:"excerpt"`
}

// Tools returns the session tools. terms splits a query into searchable words.
func Tools(s Store, terms func(string) []string) []tools.Tool {
	return []tools.Tool{&output{s}, &plan{s}, &search{s, terms}}
}

type output struct{ store Store }

func (*output) Definition() tools.Definition {
	return tools.Definition{ID: "tool_output.read", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Shared, Idempotent: true, Untrusted: true,
		Description: "Read more of a tool result that was truncated. Only for calls of this conversation.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["call_id"],"properties":{
			"call_id":{"type":"string"},"offset":{"type":"integer","minimum":0,"description":"First byte to read"},
			"contains":{"type":"string","description":"Start at the first occurrence of this text after offset"}}}`}
}

const outputPage = 40_000

func (t *output) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		CallID   string `json:"call_id"`
		Offset   int
		Contains string
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	full, err := t.store.FullOutput(ctx, c.Principal.UserID, c.Principal.SessionID, a.CallID)
	if err != nil {
		return tools.Result{}, err
	}
	from := min(a.Offset, len(full))
	if a.Contains != "" {
		i := strings.Index(full[from:], a.Contains)
		if i < 0 {
			return tools.Result{}, tools.Failf(tools.KindNotFound, "%q does not appear after byte %d", a.Contains, from)
		}
		from = max(0, from+i-200)
	}
	for from > 0 && from < len(full) && !utf8.RuneStart(full[from]) {
		from--
	}
	to := min(from+outputPage, len(full))
	for to < len(full) && !utf8.RuneStart(full[to]) {
		to--
	}
	head := fmt.Sprintf("[bytes %d-%d of %d", from, to, len(full))
	if to < len(full) {
		head += fmt.Sprintf("; continue with offset %d", to)
	}
	return tools.Text(head + "]\n" + full[from:to]), nil
}

type plan struct{ store Store }

func (*plan) Definition() tools.Definition {
	return tools.Definition{ID: "todo.update", Effect: permissions.Internal, Location: tools.Local, Idempotent: true,
		Description: "Keep a plan for work with three or more steps. Send the whole list each time; without items it returns the current plan. Keep one item in_progress and mark items completed as soon as they are done and checked.",
		Parameters: `{"type":"object","additionalProperties":false,"properties":{"items":{"type":"array","maxItems":50,"items":{
			"type":"object","additionalProperties":false,"required":["text","status"],"properties":{
			"text":{"type":"string","minLength":1,"maxLength":500},"status":{"type":"string","enum":["pending","in_progress","completed","cancelled"]}}}}}}`}
}

func (t *plan) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Items *[]PlanItem }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	if a.Items != nil {
		if err := t.store.SavePlan(ctx, c.Principal.SessionID, *a.Items); err != nil {
			return tools.Result{}, err
		}
		return tools.JSON(map[string]any{"items": *a.Items}), nil
	}
	items, err := t.store.Plan(ctx, c.Principal.SessionID)
	if err != nil {
		return tools.Result{}, err
	}
	if items == nil {
		return tools.Text("There is no plan yet."), nil
	}
	return tools.JSON(map[string]any{"items": items}), nil
}

type search struct {
	store Store
	terms func(string) []string
}

func (*search) Definition() tools.Definition {
	return tools.Definition{ID: "session.search", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Shared, Idempotent: true, Untrusted: true,
		Permissions: []string{permissions.MemoryRead},
		Description: "Search the user's earlier conversations by words. Use it when the user refers to something said before that is not in this conversation.",
		Parameters:  `{"type":"object","additionalProperties":false,"required":["query"],"properties":{"query":{"type":"string","minLength":1,"maxLength":1000}}}`}
}

func (t *search) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Query string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	words := t.terms(a.Query)
	if len(words) == 0 {
		return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "use more specific words")
	}
	hits, err := t.store.SearchMessages(ctx, c.Principal.UserID, c.Principal.SessionID, words, 8)
	if err != nil {
		return tools.Result{}, err
	}
	if len(hits) == 0 {
		return tools.Text("No earlier conversation matches."), nil
	}
	return tools.JSON(map[string]any{"conversations": hits}), nil
}
