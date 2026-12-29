// Package subagents lets the agent delegate parts of its work to isolated copies of itself.
//
// A child is an ordinary run with a parent. It sees only what the parent writes to it, holds at most
// the permissions and tools of the parent, and returns one report.
package subagents

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"golang.org/x/sync/errgroup"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Store is the persistence delegation needs.
type Store interface {
	User(ctx context.Context, id uuid.UUID) (identity.User, error)
	Session(ctx context.Context, id uuid.UUID) (conversation.Session, error)
	Run(ctx context.Context, id uuid.UUID) (conversation.Run, error)
	CreateRun(ctx context.Context, n conversation.NewRun) (conversation.Run, bool, error)
	FinalAnswer(ctx context.Context, run uuid.UUID) (string, error)
	// ChildTokens is what the subagents of a run have used so far.
	ChildTokens(ctx context.Context, run uuid.UUID) (int64, error)
	CancelChildren(ctx context.Context, parent uuid.UUID) error
}

// Limits bound delegation.
type Limits struct {
	MaxParallel   int // children per call
	MaxDepth      int // 1 lets the user's agent delegate, but not its children
	MaxIterations int
	Timeout       time.Duration
}

// Delegate is the delegation tool.
type Delegate struct {
	Store    Store
	Sessions *agent.SessionFactory
	Engine   *agent.Engine
	Limits   Limits
}

// blocked tools write lasting state on behalf of the user. The parent decides about that, with the
// whole picture.
var blocked = []string{"memory.manage", "schedule.manage", "skill.propose", "session.search"}

const (
	toolID     = "agent.delegate"
	maxSummary = 24_000
	minBudget  = 5_000
)

// Definition implements tools.Tool. Every action of a child is authorised on its own, so starting one
// changes nothing by itself.
func (d *Delegate) Definition() tools.Definition {
	return tools.Definition{ID: toolID, Effect: permissions.Internal, Location: tools.Local, Idempotent: true, Timeout: d.Limits.Timeout,
		Permissions: []string{permissions.AgentDelegate}, MaxResultBytes: 100 << 10,
		Description: fmt.Sprintf("Give independent pieces of work to up to %d subagents that run in parallel and report back. Use it for research or work that would fill this conversation with details. "+
			"A subagent sees nothing of this conversation: write everything it needs. It cannot ask for approvals, so it can only do what needs none. Check important claims in its report.", d.Limits.MaxParallel),
		Parameters: fmt.Sprintf(`{"type":"object","additionalProperties":false,"required":["tasks"],"properties":{"tasks":{"type":"array","minItems":1,"maxItems":%d,"items":{
			"type":"object","additionalProperties":false,"required":["goal"],"properties":{
			"goal":{"type":"string","minLength":1,"maxLength":10000,"description":"What to achieve and what to report"},
			"context":{"type":"string","maxLength":50000,"description":"Facts, paths and constraints it needs"},
			"tools":{"type":"array","items":{"type":"string"},"description":"Limit it to these tools; default is all of yours that a subagent may use"}}}}}}`, d.Limits.MaxParallel)}
}

// Available implements tools.Availability.
func (d *Delegate) Available(_ context.Context, p permissions.Principal) bool {
	return p.Depth < d.Limits.MaxDepth
}

type task struct {
	Goal    string   `json:"goal"`
	Context string   `json:"context"`
	Tools   []string `json:"tools"`
}

type report struct {
	Task       int       `json:"task"`
	RunID      uuid.UUID `json:"run_id"`
	Status     string    `json:"status"`
	StopReason string    `json:"stop_reason,omitempty"`
	Report     string    `json:"report"`
	Tokens     int64     `json:"tokens"`
}

// Execute implements tools.Tool. After an interruption it is called again and finds the same children
// by their idempotency keys.
func (d *Delegate) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Tasks []task }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	if c.Principal.Depth >= d.Limits.MaxDepth {
		return tools.Result{}, tools.Failf(tools.KindDenied, "the delegation depth limit was reached")
	}
	parent, err := d.Store.Run(ctx, c.Principal.RunID)
	if err != nil {
		return tools.Result{}, err
	}
	used, err := d.Store.ChildTokens(ctx, parent.ID)
	if err != nil {
		return tools.Result{}, err
	}
	budget := (parent.TokenBudget - parent.InputTokens - parent.OutputTokens - used) / int64(len(a.Tasks))
	if budget < minBudget {
		return tools.Result{}, tools.Failf(tools.KindDenied, "the token budget left is too small to delegate; finish the work yourself")
	}
	reports := make([]report, len(a.Tasks))
	g, gctx := errgroup.WithContext(ctx)
	for i, t := range a.Tasks {
		g.Go(func() error {
			r, err := d.child(gctx, c, parent, t, i, budget)
			reports[i] = r
			return err
		})
	}
	if err := g.Wait(); err != nil {
		// An interrupted call is repeated later and needs its children. A failed one is over.
		if cause := context.Cause(ctx); cause == nil || errors.Is(cause, tools.ErrTimeout) {
			end, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
			defer cancel()
			err = errors.Join(err, d.Store.CancelChildren(end, parent.ID))
		}
		return tools.Result{}, err
	}
	return tools.JSON(map[string]any{"reports": reports}), nil
}

func (d *Delegate) child(ctx context.Context, c tools.Call, parent conversation.Run, t task, index int, budget int64) (report, error) {
	out := report{Task: index + 1}
	user, err := d.Store.User(ctx, c.Principal.UserID)
	if err != nil {
		return out, err
	}
	own, err := d.Store.Session(ctx, c.Principal.SessionID)
	if err != nil {
		return out, err
	}
	// Nobody can answer an approval of a child, so it is not attended even when its parent is.
	session, err := d.Sessions.New(ctx, user, agent.SessionOptions{Kind: conversation.Subagent, Title: clip(t.Goal, 80), Depth: c.Principal.Depth + 1,
		Permissions: c.Principal.Permissions, Keep: func(def tools.Definition) bool {
			return slices.Contains(own.Tools, def.ID) && !slices.Contains(blocked, def.ID) &&
				(len(t.Tools) == 0 || slices.Contains(t.Tools, def.ID) || slices.Contains(t.Tools, def.Name()))
		}})
	if err != nil {
		return out, err
	}
	message := t.Goal
	if t.Context != "" {
		message += "\n\n# Context\n" + t.Context
	}
	run, _, err := d.Store.CreateRun(ctx, conversation.NewRun{ID: uuid.Must(uuid.NewV7()), Session: &session, SessionID: session.ID, UserID: user.ID, ParentID: &parent.ID,
		Message: message, IdempotencyKey: fmt.Sprintf("subagent:%s:%s:%d", parent.ID, c.ID, index),
		MaxIterations: min(d.Limits.MaxIterations, parent.MaxIterations), TokenBudget: budget, Delay: 3 * time.Second})
	if err != nil {
		return out, err
	}
	if run, err = d.Engine.Follow(ctx, run.ID); err != nil {
		return out, err
	}
	answer, err := d.Store.FinalAnswer(ctx, run.ID)
	if err != nil {
		return out, err
	}
	out.RunID, out.Status, out.StopReason, out.Tokens = run.ID, string(run.Status), run.StopReason, run.InputTokens+run.OutputTokens
	if out.Report = clip(answer, maxSummary); answer == "" {
		out.Report = "The subagent left no report. " + run.Error
	}
	return out, nil
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return strings.ToValidUTF8(s[:n], "") + "…"
}
