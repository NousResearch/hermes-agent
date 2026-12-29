// Command api serves the HTTP API.
package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"syscall"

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
	err = srv.Shutdown(drain)
	if errors.Is(err, http.ErrServerClosed) {
		err = nil
	}
	return errors.Join(err, flush(drain))
}
