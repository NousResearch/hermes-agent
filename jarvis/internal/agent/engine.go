// Package agent runs the loop that turns a user message into inferences and tool calls.
//
// The transcript is the state machine: every pass looks at the last stored message to decide what is
// missing. That is what makes a run resumable by any process, at any point.
package agent

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/contextwindow"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Store is the persistence the engine needs. Writes carry the lease and fail with
// apperr.ErrLeaseLost once another process owns the run.
type Store interface {
	AcquireRun(ctx context.Context, id uuid.UUID, owner string, lease time.Duration) (conversation.Run, error)
	ClaimRun(ctx context.Context, owner string, lease time.Duration) (conversation.Run, error)
	RenewRun(ctx context.Context, l conversation.Lease, lease time.Duration) (conversation.Signal, error)
	Run(ctx context.Context, id uuid.UUID) (conversation.Run, error)
	EndPass(ctx context.Context, l conversation.Lease, e conversation.PassEnd) (conversation.Run, error)
	User(ctx context.Context, id uuid.UUID) (identity.User, error)
	Session(ctx context.Context, id uuid.UUID) (conversation.Session, error)
	ActiveMessages(ctx context.Context, session uuid.UUID) ([]conversation.Message, error)
	Executions(ctx context.Context, run uuid.UUID) ([]tools.Execution, error)
	AppendMessages(ctx context.Context, l conversation.Lease, msgs []conversation.Message) ([]conversation.Message, error)
	SaveProgress(ctx context.Context, l conversation.Lease, p conversation.Progress) ([]conversation.Message, error)
	SetMessageContext(ctx context.Context, l conversation.Lease, id int64, text string) error
	TakeInputs(ctx context.Context, l conversation.Lease) ([]conversation.Message, error)
	Compact(ctx context.Context, l conversation.Lease, c conversation.Compaction) error
	AppendEvent(ctx context.Context, run uuid.UUID, kind string, data any) error
}

// Recaller finds memories relevant to a message.
type Recaller interface {
	Recall(ctx context.Context, user uuid.UUID, query string) (string, error)
}

// Config bounds every run.
type Config struct {
	Owner       string        // identifies this process in leases
	Lease       time.Duration // ownership without a heartbeat
	RunTimeout  time.Duration // active time, across passes
	Slice       time.Duration // time of one pass; zero for no limit
	MaxParallel int
	MaxAttempts int // passes without progress before the run fails
	Effort      llm.Effort
	MaxTokens   int
}

// Deps are the collaborators of the engine.
type Deps struct {
	Store     Store
	Provider  llm.Provider
	Registry  *tools.Registry
	Executor  *tools.Executor
	Compactor *contextwindow.Compactor
	Prompt    *PromptBuilder
	Recaller  Recaller // may be nil
	Broker    *Broker
	Log       *slog.Logger
	Metrics   *observability.Metrics
}

// Engine executes runs.
type Engine struct {
	Deps
	cfg Config
}

// New builds an engine.
func New(d Deps, cfg Config) *Engine {
	if cfg.MaxAttempts == 0 {
		cfg.MaxAttempts = 5
	}
	return &Engine{d, cfg}
}

// Reasons for a run to stop, stored in stop_reason.
const (
	StopCompleted    = "completed"
	StopCancelled    = "cancelled"
	StopTimeout      = "timeout"
	StopIterations   = "max_iterations"
	StopTokens       = "token_budget"
	StopMalformed    = "malformed_tool_calls"
	StopStuck        = "repeated_failures"
	StopEmpty        = "empty_response"
	StopFiltered     = "content_filter"
	StopOverflow     = "context_overflow"
	StopProvider     = "provider_error"
	StopAttempts     = "too_many_attempts"
	StopApproval     = "approval_required"
	StopSlice        = "slice_ended"
	StopInternal     = "internal_error"
	finishGrace      = 15 * time.Second
	followPoll       = 250 * time.Millisecond
	heartbeatCeiling = 2 * time.Second
)

var (
	errCancelled = errors.New("cancelled by the user")
	errTimeout   = errors.New("run time limit reached")
	errSlice     = errors.New("slice ended")
	errPaused    = errors.New("emergency stop")
)

// RunNow takes a queued run and executes one pass of it in the calling goroutine.
func (e *Engine) RunNow(ctx context.Context, id uuid.UUID) (conversation.Run, error) {
	run, err := e.Store.AcquireRun(ctx, id, e.cfg.Owner, e.cfg.Lease)
	if err != nil {
		return run, err
	}
	return e.Execute(ctx, run)
}

// Follow executes a run here, pass after pass, until it ends. While another process has it, or it
// cannot start, it waits. When ctx ends the run goes back to the queue and Follow returns the cause.
func (e *Engine) Follow(ctx context.Context, id uuid.UUID) (conversation.Run, error) {
	for {
		run, err := e.RunNow(ctx, id)
		if errors.Is(err, apperr.ErrConflict) || errors.Is(err, apperr.ErrLeaseLost) || errors.Is(err, apperr.ErrUnavailable) {
			run, err = e.Store.Run(ctx, id)
		}
		if cause := context.Cause(ctx); cause != nil {
			return run, cause
		}
		if err != nil || run.Status.Final() {
			return run, err
		}
		select {
		case <-ctx.Done():
			return run, context.Cause(ctx)
		case <-time.After(followPoll):
		}
	}
}

// Execute runs one pass of an acquired run: until it finishes, waits for approval, uses up its slice
// or ctx ends. It returns the stored state. An error means the state could not be stored.
func (e *Engine) Execute(ctx context.Context, run conversation.Run) (conversation.Run, error) {
	ctx, span := observability.Tracer().Start(ctx, "agent.run")
	defer span.End()
	span.SetAttributes(attribute.String("run.id", run.ID.String()), attribute.String("session.id", run.SessionID.String()))
	log := e.Log.With("run", run.ID.String())

	ctx, stop := context.WithCancelCause(ctx)
	defer stop(nil)
	go e.heartbeat(ctx, run.Lease(), stop)

	p := &pass{engine: e, run: run, lease: run.Lease(), started: time.Now(), log: log}
	end, err := p.execute(ctx)
	if cause := context.Cause(ctx); errors.Is(err, apperr.ErrLeaseLost) || errors.Is(cause, apperr.ErrLeaseLost) {
		log.WarnContext(ctx, "run taken over by another process")
		return run, apperr.ErrLeaseLost
	}
	if err != nil {
		log.ErrorContext(ctx, "run pass failed", "err", err)
		end = conversation.PassEnd{Status: conversation.RunQueued, StopReason: StopInternal, Error: "internal error"}
		if run.Attempts >= e.cfg.MaxAttempts {
			end.Status = conversation.RunFailed
		}
	}
	end.Active = p.active()
	done, cancel := context.WithTimeout(context.WithoutCancel(ctx), finishGrace)
	defer cancel()
	final, err := e.Store.EndPass(done, p.lease, end)
	if err != nil {
		return run, fmt.Errorf("store the end of the pass: %w", err)
	}
	e.Broker.Signal(run.ID)
	e.Metrics.Runs.Add(done, 1, metric.WithAttributes(attribute.String("status", string(final.Status)), attribute.String("reason", final.StopReason)))
	span.SetAttributes(attribute.String("run.status", string(final.Status)), attribute.String("run.stop_reason", final.StopReason), attribute.Int("run.iterations", final.Iterations))
	log.InfoContext(done, "run pass ended", "status", string(final.Status), "reason", final.StopReason, "iterations", final.Iterations, "tokens", final.InputTokens+final.OutputTokens)
	return final, nil
}

// heartbeat keeps the lease alive and carries a cancellation asked in another process.
func (e *Engine) heartbeat(ctx context.Context, l conversation.Lease, stop context.CancelCauseFunc) {
	tick := time.NewTicker(min(e.cfg.Lease/3, heartbeatCeiling))
	defer tick.Stop()
	renewed := time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		signal, err := e.Store.RenewRun(ctx, l, e.cfg.Lease)
		switch {
		case ctx.Err() != nil:
			return
		case errors.Is(err, apperr.ErrLeaseLost), err != nil && time.Since(renewed) > e.cfg.Lease:
			stop(apperr.ErrLeaseLost)
			return
		case err != nil:
			e.Log.WarnContext(ctx, "heartbeat failed", "run", l.RunID.String(), "err", err)
		case signal == conversation.SignalCancel:
			stop(errCancelled)
			return
		case signal == conversation.SignalPause:
			stop(errPaused)
			return
		default:
			renewed = time.Now()
		}
	}
}
