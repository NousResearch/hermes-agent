// Package tasks runs persistent background work. The queue lives in PostgreSQL: a task is taken with
// a lease, retried with backoff, and never runs twice at the same time.
package tasks

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"runtime/debug"
	"sync"
	"time"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
)

// Status is the state of a task.
type Status string

// Task states.
const (
	Queued    Status = "queued"
	Running   Status = "running"
	Succeeded Status = "succeeded"
	Failed    Status = "failed"
	Cancelled Status = "cancelled"
)

// Final reports whether the task is over.
func (s Status) Final() bool { return s == Succeeded || s == Failed || s == Cancelled }

// Task is a unit of background work.
type Task struct {
	ID          uuid.UUID       `json:"id"`
	UserID      uuid.UUID       `json:"-"`
	Kind        string          `json:"kind"`
	Title       string          `json:"title"`
	Payload     json.RawMessage `json:"payload"`
	Status      Status          `json:"status"`
	Attempts    int             `json:"attempts"`
	MaxAttempts int             `json:"max_attempts"`
	AvailableAt time.Time       `json:"available_at"`
	ScheduleID  *uuid.UUID      `json:"schedule_id,omitempty"`
	RunID       *uuid.UUID      `json:"run_id,omitempty"`
	Result      string          `json:"result,omitempty"`
	Error       string          `json:"error,omitempty"`
	CreatedAt   time.Time       `json:"created_at"`
	FinishedAt  *time.Time      `json:"finished_at,omitempty"`
	LeaseToken  int64           `json:"-"`
}

// Lease identifies one ownership of a task.
type Lease struct {
	TaskID uuid.UUID
	Token  int64
}

// Lease returns the ownership this copy was read under.
func (t Task) Lease() Lease { return Lease{t.ID, t.LeaseToken} }

// New is a task to enqueue. With an idempotency key the same task is created only once per user.
type New struct {
	ID             uuid.UUID
	UserID         uuid.UUID
	Kind           string
	Title          string
	Payload        any
	IdempotencyKey string
	MaxAttempts    int
	AvailableAt    time.Time // zero for now
	ScheduleID     *uuid.UUID
}

// Outcome is how an attempt ended. A Status that is not final puts the task back in the queue.
type Outcome struct {
	Status Status
	Result string
	Error  string
	Delay  time.Duration
	// Voluntary returns do not count as an attempt: the process is stopping, the task did not fail.
	Voluntary bool
}

// Store is the queue.
type Store interface {
	EnqueueTask(ctx context.Context, n New) (t Task, created bool, err error)
	// ClaimTask returns apperr.ErrNotFound when nothing is due, and during an emergency stop.
	ClaimTask(ctx context.Context, owner string, lease time.Duration, kinds []string) (Task, error)
	RenewTask(ctx context.Context, l Lease, lease time.Duration) (cancel bool, err error)
	SetTaskRun(ctx context.Context, l Lease, run uuid.UUID) error
	EndTask(ctx context.Context, l Lease, o Outcome) error
}

// Handler performs one kind of task. It must be safe to call again after an interruption.
type Handler func(ctx context.Context, t Task) (result string, err error)

type permanent struct{ error }

func (p permanent) Unwrap() error { return p.error }

// Permanent marks an error that another attempt would not fix.
func Permanent(err error) error { return permanent{err} }

// ErrCancelled is the cause of a context whose task the user cancelled.
var ErrCancelled = errors.New("task cancelled")

// Worker executes tasks.
type Worker struct {
	Store    Store
	Handlers map[string]Handler
	Owner    string
	Lease    time.Duration
	Log      *slog.Logger
	Metrics  *observability.Metrics

	wake chan struct{}
	once sync.Once
}

func (w *Worker) signal() chan struct{} {
	w.once.Do(func() { w.wake = make(chan struct{}, 1) })
	return w.wake
}

// Wake makes Work look for tasks now instead of at the next poll.
func (w *Worker) Wake() {
	select {
	case w.signal() <- struct{}{}:
	default:
	}
}

// Work claims and executes tasks until ctx ends, then waits for the ones in progress.
func (w *Worker) Work(ctx context.Context, concurrency int, poll time.Duration) {
	kinds := make([]string, 0, len(w.Handlers))
	for k := range w.Handlers {
		kinds = append(kinds, k)
	}
	slots := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	defer wg.Wait()
	for {
		select {
		case <-ctx.Done():
			return
		case slots <- struct{}{}:
		}
		t, err := w.Store.ClaimTask(ctx, w.Owner, w.Lease, kinds)
		if err == nil {
			wg.Go(func() {
				defer func() { <-slots }()
				w.execute(ctx, t)
			})
			continue
		}
		<-slots
		if !errors.Is(err, apperr.ErrNotFound) && ctx.Err() == nil {
			w.Log.WarnContext(ctx, "could not claim a task", "err", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-w.signal():
		case <-time.After(poll):
		}
	}
}

func (w *Worker) execute(ctx context.Context, t Task) {
	log := w.Log.With("task", t.ID.String(), "kind", t.Kind)
	tctx, span := observability.Tracer().Start(ctx, "task."+t.Kind)
	defer span.End()
	tctx, stop := context.WithCancelCause(tctx)
	defer stop(nil)
	go w.heartbeat(tctx, t, stop, log)

	var o Outcome
	if t.Attempts > t.MaxAttempts {
		o = Outcome{Status: Failed, Error: "interrupted too many times"}
	} else {
		result, err := w.invoke(tctx, t, log)
		if cause := context.Cause(tctx); errors.Is(cause, apperr.ErrLeaseLost) {
			log.WarnContext(ctx, "task taken over by another worker")
			return
		} else {
			o = w.judge(t, result, err, cause)
		}
	}
	end, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
	defer cancel()
	if err := w.Store.EndTask(end, t.Lease(), o); err != nil {
		log.ErrorContext(ctx, "could not store the end of the task", "err", err)
		return
	}
	w.Metrics.Tasks.Add(end, 1, metric.WithAttributes(attribute.String("kind", t.Kind), attribute.String("status", string(o.Status))))
	log.InfoContext(ctx, "task attempt ended", "status", string(o.Status), "attempt", t.Attempts, "err", o.Error)
}

func (w *Worker) judge(t Task, result string, err, cause error) Outcome {
	var final permanent
	switch {
	case err == nil:
		return Outcome{Status: Succeeded, Result: result}
	case errors.Is(cause, ErrCancelled):
		return Outcome{Status: Cancelled, Result: result}
	case cause != nil: // the process is stopping
		return Outcome{Status: Queued, Voluntary: true}
	case errors.As(err, &final) || t.Attempts >= t.MaxAttempts:
		return Outcome{Status: Failed, Result: result, Error: err.Error()}
	default:
		return Outcome{Status: Queued, Error: err.Error(), Delay: backoff(t.Attempts)}
	}
}

// backoff grows from 30 seconds to an hour, with jitter so that tasks failing together spread out.
func backoff(attempt int) time.Duration {
	d := min(30*time.Second<<min(max(attempt-1, 0), 10), time.Hour)
	return d/2 + rand.N(d/2) //nolint:gosec // jitter needs no secrecy
}

func (w *Worker) invoke(ctx context.Context, t Task, log *slog.Logger) (result string, err error) {
	defer func() {
		if p := recover(); p != nil {
			log.ErrorContext(ctx, "task panicked", "panic", p, "stack", string(debug.Stack()))
			err = Permanent(errors.New("the task failed unexpectedly"))
		}
	}()
	h, ok := w.Handlers[t.Kind]
	if !ok {
		return "", Permanent(fmt.Errorf("no handler for tasks of kind %q", t.Kind))
	}
	return h(ctx, t)
}

func (w *Worker) heartbeat(ctx context.Context, t Task, stop context.CancelCauseFunc, log *slog.Logger) {
	tick := time.NewTicker(min(w.Lease/3, 2*time.Second))
	defer tick.Stop()
	renewed := time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		}
		cancelled, err := w.Store.RenewTask(ctx, t.Lease(), w.Lease)
		switch {
		case ctx.Err() != nil:
			return
		case errors.Is(err, apperr.ErrLeaseLost), err != nil && time.Since(renewed) > w.Lease:
			stop(apperr.ErrLeaseLost)
			return
		case err != nil:
			log.WarnContext(ctx, "heartbeat failed", "err", err)
		case cancelled:
			stop(ErrCancelled)
			return
		default:
			renewed = time.Now()
		}
	}
}
