// Command api serves the HTTP API.
package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/app"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	httptransport "github.com/gustavoz65/hermes-agent/jarvis/internal/transport/http"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "jarvis-api:", err)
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
	flush, err := observability.Setup(ctx, "jarvis-api", app.Version)
	if err != nil {
		return err
	}
	a, err := app.New(ctx, cfg, log)
	if err != nil {
		return err
	}
	defer a.Close()

	srv := httptransport.NewServer(cfg.HTTP.Addr, a.Handler())
	requests, endRequests := context.WithCancel(context.Background())
	defer endRequests()
	srv.BaseContext = func(net.Listener) context.Context { return requests }
	work, stopWork := context.WithCancel(context.Background())
	defer stopWork()
	worked := make(chan struct{})
	go func() {
		defer close(worked)
		if cfg.Worker.Embedded {
			a.Work(work)
		}
	}()
	failed := make(chan error, 1)
	go func() { failed <- srv.ListenAndServe() }()
	log.InfoContext(ctx, "api listening", "addr", cfg.HTTP.Addr, "version", app.Version)

	select {
	case err := <-failed:
		return err
	case <-ctx.Done():
	}
	log.Info("shutting down")
	drain, cancel := context.WithTimeout(context.Background(), cfg.HTTP.ShutdownTimeout)
	defer cancel()
	// Runs go back to the queue first: that ends the streams that follow them. Whatever else is still
	// open after a few seconds, such as a stream of a run of another process, is cut.
	stopWork()
	err = a.Runner.Shutdown(drain)
	time.AfterFunc(5*time.Second, endRequests)
	err = errors.Join(err, srv.Shutdown(drain))
	select {
	case <-worked:
	case <-drain.Done():
	}
	return errors.Join(err, flush(drain))
}
