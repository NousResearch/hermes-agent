// Package app is the composition root: it builds the object graph every binary shares.
package app

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	httptransport "github.com/gustavoz65/hermes-agent/jarvis/internal/transport/http"
	"github.com/gustavoz65/hermes-agent/jarvis/migrations"
)

// Version is set at build time with -ldflags.
var Version = "dev"

// App holds the assembled services.
type App struct {
	Config   config.Config
	Log      *slog.Logger
	Store    *postgres.Store
	Identity *identity.Service
	Service  *api.Service
}

// New connects to the database and builds the services. Close releases them.
func New(ctx context.Context, cfg config.Config, log *slog.Logger) (*App, error) {
	pool, err := postgres.Open(ctx, cfg.Database.URL.Reveal(), cfg.Database.MaxConns)
	if err != nil {
		return nil, err
	}
	a := &App{Config: cfg, Log: log, Store: postgres.New(pool)}
	if err := a.build(ctx); err != nil {
		pool.Close()
		return nil, err
	}
	return a, nil
}

func (a *App) build(ctx context.Context) error {
	if a.Config.Database.AutoMigrate {
		applied, err := postgres.Migrate(ctx, a.Store.Pool(), migrations.FS)
		if err != nil {
			return err
		}
		if len(applied) > 0 {
			a.Log.InfoContext(ctx, "migrations applied", "files", applied)
		}
	}
	metrics, err := observability.NewMetrics()
	if err != nil {
		return fmt.Errorf("metrics: %w", err)
	}
	a.Identity = identity.NewService(a.Store)
	a.Service = api.New(api.Deps{
		Accounts: a.Store,
		Log:      a.Log,
		Metrics:  metrics,
		Limiter:  api.NewLimiter(a.Config.HTTP.RequestsPerMin),
	})
	return nil
}

// Close releases the database pool.
func (a *App) Close() { a.Store.Pool().Close() }

// Ready fails while the database is unreachable or its schema is behind this binary.
func (a *App) Ready(ctx context.Context) error {
	pending, err := postgres.PendingMigrations(ctx, a.Store.Pool(), migrations.FS)
	if err != nil {
		return err
	}
	if len(pending) > 0 {
		return fmt.Errorf("%d pending migrations; run `jarvis migrate`", len(pending))
	}
	return nil
}

// Handler is the HTTP surface, the same on a server and on Vercel.
func (a *App) Handler() http.Handler {
	return httptransport.NewHandler(httptransport.Options{
		Endpoints:    a.Service.Endpoints(),
		Auth:         a.Identity,
		Ready:        a.Ready,
		Log:          a.Log,
		MaxBodyBytes: a.Config.HTTP.MaxBodyBytes,
		ProxyHeader:  a.Config.HTTP.TrustProxyHeader,
	})
}
