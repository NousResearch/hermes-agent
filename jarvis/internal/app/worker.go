package app

import (
	"context"
	"sync"
	"time"
)

// Work processes the queues until ctx ends, then waits for the work in progress to be stored.
func (a *App) Work(ctx context.Context) {
	w := a.Config.Worker
	var wg sync.WaitGroup
	defer wg.Wait()
	wg.Go(func() { a.Runner.Work(ctx, w.Concurrency, w.Poll) })
	wg.Go(func() { a.Tasks.Work(ctx, w.Concurrency, w.Poll) })
	wg.Go(func() { a.every(ctx, max(w.Poll, time.Second), "schedules", a.tick) })
	wg.Go(func() { a.every(ctx, 15*time.Second, "expire approvals", a.expireApprovals) })
	wg.Go(func() { a.every(ctx, 10*time.Second, "settle device commands", a.Devices.Sweep) })
	wg.Go(func() { a.every(ctx, 10*time.Second, "embed memories", a.embedMemories) })
	wg.Go(func() { a.every(ctx, time.Hour, "prune", a.prune) })
}

// every runs a job now and then periodically. A failure is logged and tried again at the next turn.
func (a *App) every(ctx context.Context, period time.Duration, name string, job func(context.Context) error) {
	t := time.NewTicker(period)
	defer t.Stop()
	for {
		if err := job(ctx); err != nil && ctx.Err() == nil {
			a.Log.WarnContext(ctx, "maintenance failed", "job", name, "err", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (a *App) expireApprovals(ctx context.Context) error {
	n, err := a.Store.ExpireApprovals(ctx)
	if n > 0 {
		a.Runner.Wake()
	}
	return err
}

func (a *App) tick(ctx context.Context) error {
	n, err := a.Schedules.Tick(ctx)
	if n > 0 {
		a.Tasks.Wake()
	}
	return err
}

func (a *App) embedMemories(ctx context.Context) error {
	_, err := a.Memory.EmbedPending(ctx)
	return err
}

func (a *App) prune(ctx context.Context) error {
	n, err := a.Store.Prune(ctx, a.Config.Worker.Retention)
	if n > 0 {
		a.Log.InfoContext(ctx, "old run events deleted", "count", n)
	}
	return err
}
