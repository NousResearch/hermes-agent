// Package app is the composition root: it builds the object graph every binary shares.
package app

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"slices"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/contextwindow"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/memory"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/skills"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/subagents"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tasks"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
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
	Memory   *memory.Service
	Skills   *skills.Service
	Devices  *devices.Service
	Runner   *agent.Runner
	Tasks    *tasks.Worker
	Service  *api.Service

	Schedules *scheduler.Service

	closers []func()
}

// New connects to the database and builds the services. Close releases them.
func New(ctx context.Context, cfg config.Config, log *slog.Logger) (*App, error) {
	pool, err := postgres.Open(ctx, cfg.Database.URL.Reveal(), cfg.Database.MaxConns)
	if err != nil {
		return nil, err
	}
	a := &App{Config: cfg, Log: log, Store: postgres.New(pool)}
	a.onClose(pool.Close)
	if err := a.build(ctx); err != nil {
		a.Close()
		return nil, err
	}
	return a, nil
}

func (a *App) onClose(f func()) { a.closers = append(a.closers, f) }

// Migrate applies the pending migrations and enables pgvector where the server has it.
func Migrate(ctx context.Context, s *postgres.Store, log *slog.Logger) error {
	applied, err := postgres.Migrate(ctx, s.Pool(), migrations.FS)
	if err != nil {
		return err
	}
	log.InfoContext(ctx, "database schema is up to date", "applied", applied)
	if on, err := s.EnsureVector(ctx); err != nil {
		log.WarnContext(ctx, "semantic memory search is unavailable", "err", err)
	} else if !on {
		log.InfoContext(ctx, "the server has no pgvector; memory search is textual only")
	}
	return nil
}

func (a *App) build(ctx context.Context) error {
	cfg := a.Config
	if cfg.Database.AutoMigrate {
		if err := Migrate(ctx, a.Store, a.Log); err != nil {
			return err
		}
	}
	metrics, err := observability.NewMetrics()
	if err != nil {
		return fmt.Errorf("metrics: %w", err)
	}
	provider, err := newProvider(cfg.LLM, a.Log)
	if err != nil {
		return err
	}
	a.Identity = identity.NewService(a.Store)
	if err := a.buildMemory(ctx); err != nil {
		return err
	}
	library, err := skills.Load(cfg.Tools.SkillDirs, a.Log)
	if err != nil {
		return err
	}
	a.onClose(library.Close)
	a.Skills = skills.NewService(a.Store, library)
	a.Devices = &devices.Service{Store: a.Store}
	a.Schedules = &scheduler.Service{Store: a.Store, Log: a.Log, Now: time.Now}
	registry := tools.NewRegistry() // filled below: delegation needs the engine, which needs the registry
	prompt := &agent.PromptBuilder{Name: cfg.Agent.Name, Now: time.Now, Sections: []agent.PromptSection{a.memorySection, a.skillSection}}
	sessions := &agent.SessionFactory{Registry: registry, Prompt: prompt}
	broker := agent.NewBroker()
	me := owner()
	engine := agent.New(agent.Deps{
		Store: a.Store, Provider: provider, Registry: registry, Prompt: prompt, Recaller: a.Memory, Broker: broker, Log: a.Log, Metrics: metrics,
		Executor:  tools.NewExecutor(registry, a.Store, cfg.Agent.ApprovalTTL, a.Log, metrics),
		Compactor: &contextwindow.Compactor{Provider: provider, Model: cfg.LLM.SummaryModel, Window: cfg.LLM.ContextWindow, Reserve: cfg.LLM.MaxOutputTokens},
	}, agent.Config{Owner: me, Lease: cfg.Worker.Lease, RunTimeout: cfg.Agent.RunTimeout, Slice: cfg.Agent.Slice,
		MaxParallel: cfg.Agent.MaxParallelTools, Effort: llm.Effort(cfg.LLM.ReasoningEffort), MaxTokens: cfg.LLM.MaxOutputTokens})
	delegate := &subagents.Delegate{Store: a.Store, Sessions: sessions, Engine: engine, Limits: subagents.Limits{
		MaxParallel: cfg.Agent.MaxSubagents, MaxDepth: cfg.Agent.MaxDepth, MaxIterations: cfg.Agent.MaxIterations, Timeout: cfg.Agent.RunTimeout}}
	if err := a.registerTools(registry, delegate); err != nil {
		return err
	}
	a.Runner = agent.NewRunner(engine, inlineRuns)
	prompter := &tasks.Prompter{Queue: a.Store, Runs: a.Store, Sessions: sessions, Engine: engine, MaxIterations: cfg.Agent.MaxIterations, TokenBudget: cfg.Agent.TokenBudget}
	a.Tasks = &tasks.Worker{Store: a.Store, Owner: me, Lease: cfg.Worker.Lease, Log: a.Log, Metrics: metrics,
		Handlers: map[string]tasks.Handler{tasks.KindPrompt: prompter.Handle}}
	a.Service = api.New(api.Deps{
		Accounts: a.Store, Conversations: a.Store, Permissions: a.Store, Memory: a.Memory,
		Tasks: a.Store, Schedules: a.Schedules, Skills: a.Skills, Devices: a.Devices, Sessions: sessions, Runner: a.Runner, Broker: broker,
		Limits: api.Limits{MaxIterations: cfg.Agent.MaxIterations, TokenBudget: cfg.Agent.TokenBudget},
		Log:    a.Log, Metrics: metrics, Limiter: api.NewLimiter(cfg.HTTP.RequestsPerMin),
	})
	return nil
}

// inlineRuns bounds the runs an API process executes for clients that stream.
const inlineRuns = 32

// owner names this process in leases.
func owner() string {
	host, _ := os.Hostname()
	return fmt.Sprintf("%s/%d/%s", host, os.Getpid(), uuid.NewString()[:8])
}

func (a *App) buildMemory(ctx context.Context) error {
	embedder, err := newEmbedder(a.Config)
	if err != nil {
		return err
	}
	var vectors memory.VectorStore
	if embedder != nil {
		on, err := a.Store.HasVector(ctx)
		if err != nil {
			return err
		}
		if on {
			vectors = a.Store
		} else {
			a.Log.WarnContext(ctx, "JARVIS_EMBEDDINGS_MODEL is set but the database has no pgvector; memory search stays textual")
		}
	}
	a.Memory = memory.NewService(a.Store, vectors, embedder, a.Log)
	return nil
}

func (a *App) memorySection(ctx context.Context, u identity.User, s conversation.Session) (string, error) {
	// A subagent gets what it needs to know from its parent.
	if s.Kind == conversation.Subagent || !slices.Contains(s.Permissions, permissions.MemoryRead) {
		return "", nil
	}
	return a.Memory.PromptSection(ctx, u.ID)
}

func (a *App) skillSection(ctx context.Context, u identity.User, s conversation.Session) (string, error) {
	if !slices.Contains(s.Tools, "skill.view") {
		return "", nil
	}
	return a.Skills.PromptSection(ctx, u.ID)
}

// Close releases what New opened, in reverse order.
func (a *App) Close() {
	for _, f := range slices.Backward(a.closers) {
		f()
	}
}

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
		Gateways:     a.Devices,
		Ready:        a.Ready,
		Log:          a.Log,
		MaxBodyBytes: a.Config.HTTP.MaxBodyBytes,
		ProxyHeader:  a.Config.HTTP.TrustProxyHeader,
	})
}
