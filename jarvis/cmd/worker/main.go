// Command worker executes queued runs, tasks and schedules.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/app"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "jarvis-worker:", err)
		os.Exit(1)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	cfg, err := config.FromEnv()
	if err != nil {
		return err
	}
	log := observability.NewLogger(os.Stdout, cfg.LogLevel)
	flush, err := observability.Setup(ctx, "jarvis-worker", app.Version)
	if err != nil {
		return err
	}
	a, err := app.New(ctx, cfg, log)
	if err != nil {
		return err
	}
	defer a.Close()
	if err := a.Ready(ctx); err != nil {
		return err
	}
	log.InfoContext(ctx, "worker started", "concurrency", cfg.Worker.Concurrency, "version", app.Version)
	a.Work(ctx)
	log.Info("worker stopped")
	end, cancel := context.WithTimeout(context.Background(), cfg.HTTP.ShutdownTimeout)
	defer cancel()
	return errors.Join(a.Runner.Shutdown(end), flush(end))
}
