package tasks

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// KindPrompt is a task that gives the agent something to do with nobody watching.
const KindPrompt = "agent.prompt"

// PromptPayload is the content of a KindPrompt task.
type PromptPayload struct {
	Prompt string   `json:"prompt"`
	Tools  []string `json:"tools,omitempty"` // empty for every tool the user may use
}

// Prompter executes KindPrompt tasks.
type Prompter struct {
	Queue Store
	Runs  interface {
		User(ctx context.Context, id uuid.UUID) (identity.User, error)
		CreateRun(ctx context.Context, n conversation.NewRun) (conversation.Run, bool, error)
		FinalAnswer(ctx context.Context, run uuid.UUID) (string, error)
	}
	Sessions      *agent.SessionFactory
	Engine        *agent.Engine
	MaxIterations int
	TokenBudget   int64
}

// Handle implements Handler. The run has the task as idempotency key, so a second attempt follows the
// run of the first instead of starting over. A run that failed is not repeated: it may already have
// changed something.
func (p *Prompter) Handle(ctx context.Context, t Task) (string, error) {
	var in PromptPayload
	if err := json.Unmarshal(t.Payload, &in); err != nil {
		return "", Permanent(err)
	}
	user, err := p.Runs.User(ctx, t.UserID)
	if err != nil {
		return "", err
	}
	session, err := p.Sessions.New(ctx, user, agent.SessionOptions{Kind: conversation.Background, Title: t.Title, Permissions: user.Permissions,
		Keep: func(d tools.Definition) bool {
			return d.ID != "schedule.manage" && (len(in.Tools) == 0 || slices.Contains(in.Tools, d.ID))
		}})
	if err != nil {
		return "", err
	}
	run, _, err := p.Runs.CreateRun(ctx, conversation.NewRun{ID: uuid.Must(uuid.NewV7()), Session: &session, SessionID: session.ID, UserID: t.UserID,
		Message: in.Prompt, IdempotencyKey: "task:" + t.ID.String(), MaxIterations: p.MaxIterations, TokenBudget: p.TokenBudget, Delay: 3 * time.Second})
	if err != nil {
		return "", err
	}
	if err := p.Queue.SetTaskRun(ctx, t.Lease(), run.ID); err != nil {
		return "", err
	}
	if run, err = p.Engine.Follow(ctx, run.ID); err != nil {
		return "", err
	}
	answer, err := p.Runs.FinalAnswer(ctx, run.ID)
	if err != nil {
		return "", err
	}
	if run.Status != conversation.RunSucceeded {
		return answer, Permanent(fmt.Errorf("the run ended as %s: %w", run.Status, errors.New(run.StopReason+" "+run.Error)))
	}
	return answer, nil
}
