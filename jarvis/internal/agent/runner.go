package agent

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
)

// Runner executes runs in the background of this process and stops them cleanly.
type Runner struct {
	engine *Engine
	inline chan struct{}
	base   context.Context
	stop   context.CancelFunc
	wg     sync.WaitGroup
	wake   chan struct{}
}

// NewRunner builds a runner. inline bounds the runs started with Start.
func NewRunner(e *Engine, inline int) *Runner {
	base, stop := context.WithCancel(context.Background())
	return &Runner{engine: e, inline: make(chan struct{}, inline), base: base, stop: stop, wake: make(chan struct{}, 1)}
}

// Start executes a queued run in the background, detached from the request that asked for it. When
// this process is full, or another one took the run first, it stays with the workers.
func (r *Runner) Start(ctx context.Context, id uuid.UUID) error {
	select {
	case r.inline <- struct{}{}:
	default:
		return nil
	}
	run, err := r.engine.Store.AcquireRun(ctx, id, r.engine.cfg.Owner, r.engine.cfg.Lease)
	if err != nil {
		<-r.inline
		if errors.Is(err, apperr.ErrConflict) {
			return nil
		}
		return err
	}
	r.wg.Go(func() {
		defer func() { <-r.inline }()
		r.execute(run)
	})
	return nil
}

func (r *Runner) execute(run conversation.Run) {
	if _, err := r.engine.Execute(r.base, run); err != nil && !errors.Is(err, apperr.ErrLeaseLost) {
		r.engine.Log.Error("run execution failed", "run", run.ID.String(), "err", err)
	}
}

// Wake makes Work look for runs now instead of at the next poll.
func (r *Runner) Wake() {
	select {
	case r.wake <- struct{}{}:
	default:
	}
}

// Work claims and executes queued runs until ctx ends, then waits for the ones in progress.
func (r *Runner) Work(ctx context.Context, concurrency int, poll time.Duration) {
	slots := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	defer wg.Wait()
	for {
		select {
		case <-ctx.Done():
			return
		case slots <- struct{}{}:
		}
		run, err := r.engine.Store.ClaimRun(ctx, r.engine.cfg.Owner, r.engine.cfg.Lease)
		if err == nil {
			wg.Go(func() {
				defer func() { <-slots }()
				if _, err := r.engine.Execute(ctx, run); err != nil && !errors.Is(err, apperr.ErrLeaseLost) {
					r.engine.Log.Error("run execution failed", "run", run.ID.String(), "err", err)
				}
			})
			continue
		}
		<-slots
		if !errors.Is(err, apperr.ErrNotFound) && ctx.Err() == nil {
			r.engine.Log.WarnContext(ctx, "could not claim a run", "err", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-r.wake:
		case <-time.After(poll):
		}
	}
}

// Shutdown hands the runs in progress back to the queue and waits for them to be stored.
func (r *Runner) Shutdown(ctx context.Context) error {
	r.stop()
	done := make(chan struct{})
	go func() { r.wg.Wait(); close(done) }()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
