// Package config reads the process configuration from environment variables.
//
// Every variable NAME can also be given as NAME_FILE, the path of a file holding the value, which is
// how Docker and Kubernetes deliver secrets. Invalid values are startup errors, never silent defaults.
package config

import (
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// MaxIterationsCeiling is the hard cap on iterations per run. No configuration can exceed it.
const MaxIterationsCeiling = 500

// Secret holds a credential. It never prints its value.
type Secret string

func (Secret) String() string       { return "[redacted]" }
func (Secret) GoString() string     { return "[redacted]" }
func (Secret) LogValue() slog.Value { return slog.StringValue("[redacted]") }

// Reveal returns the raw credential, for the one place that sends it.
func (s Secret) Reveal() string { return string(s) }

// Config is the whole process configuration.
type Config struct {
	Env      string
	LogLevel slog.Level
	HTTP     HTTP
	Database Database
	LLM      LLM
	Embed    Embeddings
	Agent    Agent
	Tools    Tools
	Worker   Worker
}

// HTTP configures the API server.
type HTTP struct {
	Addr             string
	MaxBodyBytes     int64
	RequestsPerMin   int
	ShutdownTimeout  time.Duration
	TrustProxyHeader string
}

// Database configures PostgreSQL.
type Database struct {
	URL         Secret
	MaxConns    int32
	AutoMigrate bool
}

// Route is one provider and model the agent may use.
type Route struct {
	Provider string // nvidia, ollama or openai
	Model    string
}

// LLM configures inference.
type LLM struct {
	Primary          Route
	Fallbacks        []Route
	SummaryModel     string
	ContextWindow    int
	MaxOutputTokens  int
	ReasoningEffort  string
	MaxAttempts      int
	IdleTimeout      time.Duration
	RequestTimeout   time.Duration
	RedactPII        bool
	NVIDIAKey        Secret
	NVIDIABaseURL    string
	OllamaBaseURL    string
	OpenAICompatKey  Secret
	OpenAICompatBase string
}

// Embeddings configures semantic memory. It is off while Model is empty.
type Embeddings struct {
	Provider string
	Model    string
}

// Agent bounds a run.
type Agent struct {
	Name             string
	MaxIterations    int
	TokenBudget      int64
	RunTimeout       time.Duration
	Slice            time.Duration // zero means no slicing
	MaxParallelTools int
	MaxSubagents     int
	MaxDepth         int
	ApprovalTTL      time.Duration
}

// Tools configures the built-in tools.
type Tools struct {
	Workspace       string
	TerminalEnabled bool
	BrowserEnabled  bool
	ChromePath      string
	SkillDirs       []string
}

// Worker configures background processing.
type Worker struct {
	Embedded    bool
	Concurrency int
	Poll        time.Duration
	Lease       time.Duration
	Retention   time.Duration
}

// Load reads the configuration using lookup, normally os.LookupEnv.
func Load(lookup func(string) (string, bool)) (Config, error) {
	r := reader{lookup: lookup}
	c := Config{
		Env:      r.oneOf("JARVIS_ENV", "development", "development", "production", "test"),
		LogLevel: r.level("JARVIS_LOG_LEVEL", slog.LevelInfo),
		HTTP: HTTP{
			Addr:             r.str("JARVIS_HTTP_ADDR", ":8080"),
			MaxBodyBytes:     int64(r.intRange("JARVIS_HTTP_MAX_BODY_BYTES", 1<<20, 1<<10, 32<<20)),
			RequestsPerMin:   r.intRange("JARVIS_HTTP_REQUESTS_PER_MINUTE", 120, 1, 100_000),
			ShutdownTimeout:  r.duration("JARVIS_HTTP_SHUTDOWN_TIMEOUT", 25*time.Second, time.Second),
			TrustProxyHeader: r.str("JARVIS_HTTP_TRUST_PROXY_HEADER", ""),
		},
		Database: Database{
			URL:         Secret(r.str("DATABASE_URL", "")),
			MaxConns:    int32(r.intRange("JARVIS_DB_MAX_CONNS", 10, 1, 500)), //nolint:gosec // bounded to 500
			AutoMigrate: r.boolean("JARVIS_DB_AUTO_MIGRATE", false),
		},
		LLM: LLM{
			Primary: Route{
				Provider: r.oneOf("JARVIS_LLM_PROVIDER", "nvidia", "nvidia", "ollama", "openai"),
				Model:    r.str("JARVIS_LLM_MODEL", "moonshotai/kimi-k3.1-pro"),
			},
			Fallbacks:        r.routes("JARVIS_LLM_FALLBACKS"),
			SummaryModel:     r.str("JARVIS_LLM_SUMMARY_MODEL", ""),
			ContextWindow:    r.intRange("JARVIS_LLM_CONTEXT_WINDOW", 262_144, 8_192, 10_000_000),
			MaxOutputTokens:  r.intRange("JARVIS_LLM_MAX_OUTPUT_TOKENS", 16_384, 256, 1_000_000),
			ReasoningEffort:  r.oneOf("JARVIS_LLM_REASONING_EFFORT", "", "", "low", "medium", "high", "max"),
			MaxAttempts:      r.intRange("JARVIS_LLM_MAX_ATTEMPTS", 3, 1, 10),
			IdleTimeout:      r.duration("JARVIS_LLM_IDLE_TIMEOUT", 120*time.Second, time.Second),
			RequestTimeout:   r.duration("JARVIS_LLM_REQUEST_TIMEOUT", 15*time.Minute, time.Second),
			RedactPII:        r.boolean("JARVIS_LLM_REDACT_PII", true),
			NVIDIAKey:        Secret(r.str("NVIDIA_API_KEY", "")),
			NVIDIABaseURL:    r.url("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
			OllamaBaseURL:    r.url("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
			OpenAICompatKey:  Secret(r.str("OPENAI_COMPAT_API_KEY", "")),
			OpenAICompatBase: r.url("OPENAI_COMPAT_BASE_URL", ""),
		},
		Embed: Embeddings{
			Provider: r.oneOf("JARVIS_EMBEDDINGS_PROVIDER", "nvidia", "nvidia", "ollama", "openai"),
			Model:    r.str("JARVIS_EMBEDDINGS_MODEL", ""),
		},
		Agent: Agent{
			Name:             r.str("JARVIS_AGENT_NAME", "Jarvis"),
			MaxIterations:    r.intRange("JARVIS_AGENT_MAX_ITERATIONS", 50, 1, MaxIterationsCeiling),
			TokenBudget:      int64(r.intRange("JARVIS_AGENT_TOKEN_BUDGET", 2_000_000, 1_000, 1_000_000_000)),
			RunTimeout:       r.duration("JARVIS_AGENT_RUN_TIMEOUT", 30*time.Minute, time.Second),
			Slice:            r.duration("JARVIS_AGENT_SLICE", 0, 0),
			MaxParallelTools: r.intRange("JARVIS_AGENT_MAX_PARALLEL_TOOLS", 8, 1, 64),
			MaxSubagents:     r.intRange("JARVIS_AGENT_MAX_SUBAGENTS", 4, 1, 32),
			MaxDepth:         r.intRange("JARVIS_AGENT_MAX_DEPTH", 1, 0, 4),
			ApprovalTTL:      r.duration("JARVIS_AGENT_APPROVAL_TTL", 24*time.Hour, time.Minute),
		},
		Tools: Tools{
			Workspace:       r.str("JARVIS_WORKSPACE", ""),
			TerminalEnabled: r.boolean("JARVIS_TERMINAL_ENABLED", false),
			BrowserEnabled:  r.boolean("JARVIS_BROWSER_ENABLED", false),
			ChromePath:      r.str("JARVIS_CHROME_PATH", ""),
			SkillDirs:       r.list("JARVIS_SKILL_DIRS"),
		},
		Worker: Worker{
			Embedded:    r.boolean("JARVIS_EMBEDDED_WORKER", false),
			Concurrency: r.intRange("JARVIS_WORKER_CONCURRENCY", 4, 1, 256),
			Poll:        r.duration("JARVIS_WORKER_POLL", time.Second, 10*time.Millisecond),
			Lease:       r.duration("JARVIS_WORKER_LEASE", time.Minute, time.Second),
			Retention:   r.duration("JARVIS_WORKER_RETENTION", 30*24*time.Hour, time.Hour),
		},
	}
	if c.Database.URL == "" {
		r.fail("DATABASE_URL", errors.New("is required"))
	}
	if c.Tools.TerminalEnabled && c.Tools.Workspace == "" {
		r.fail("JARVIS_TERMINAL_ENABLED", errors.New("requires JARVIS_WORKSPACE"))
	}
	for _, route := range append([]Route{c.LLM.Primary}, c.LLM.Fallbacks...) {
		if route.Provider == "openai" && c.LLM.OpenAICompatBase == "" {
			r.fail("OPENAI_COMPAT_BASE_URL", errors.New("is required by the openai provider"))
			break
		}
	}
	return c, errors.Join(r.errs...)
}

// FromEnv loads the configuration from the process environment.
func FromEnv() (Config, error) { return Load(os.LookupEnv) }

type reader struct {
	lookup func(string) (string, bool)
	errs   []error
}

func (r *reader) fail(name string, err error) {
	r.errs = append(r.errs, fmt.Errorf("%s: %w", name, err))
}

func (r *reader) raw(name string) (string, bool) {
	if v, ok := r.lookup(name); ok && v != "" {
		return v, true
	}
	path, ok := r.lookup(name + "_FILE")
	if !ok || path == "" {
		return "", false
	}
	b, err := os.ReadFile(path)
	if err != nil {
		r.fail(name+"_FILE", err)
		return "", false
	}
	return strings.TrimSpace(string(b)), true
}

func (r *reader) str(name, def string) string {
	if v, ok := r.raw(name); ok {
		return strings.TrimSpace(v)
	}
	return def
}

func (r *reader) oneOf(name, def string, allowed ...string) string {
	v := r.str(name, def)
	for _, a := range allowed {
		if v == a {
			return v
		}
	}
	r.fail(name, fmt.Errorf("%q is not one of %q", v, allowed))
	return def
}

func (r *reader) intRange(name string, def, low, high int) int {
	v, ok := r.raw(name)
	if !ok {
		return def
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		r.fail(name, errors.New("is not an integer"))
		return def
	}
	if n < low || n > high {
		r.fail(name, fmt.Errorf("%d is outside %d..%d", n, low, high))
		return def
	}
	return n
}

func (r *reader) duration(name string, def, low time.Duration) time.Duration {
	v, ok := r.raw(name)
	if !ok {
		return def
	}
	d, err := time.ParseDuration(strings.TrimSpace(v))
	if err != nil {
		r.fail(name, errors.New("is not a duration such as 30s or 5m"))
		return def
	}
	if d < low {
		r.fail(name, fmt.Errorf("%s is below the minimum %s", d, low))
		return def
	}
	return d
}

func (r *reader) boolean(name string, def bool) bool {
	v, ok := r.raw(name)
	if !ok {
		return def
	}
	b, err := strconv.ParseBool(strings.TrimSpace(v))
	if err != nil {
		r.fail(name, errors.New("is not true or false"))
		return def
	}
	return b
}

func (r *reader) level(name string, def slog.Level) slog.Level {
	v, ok := r.raw(name)
	if !ok {
		return def
	}
	var l slog.Level
	if err := l.UnmarshalText([]byte(strings.TrimSpace(v))); err != nil {
		r.fail(name, err)
		return def
	}
	return l
}

func (r *reader) url(name, def string) string {
	v := strings.TrimRight(r.str(name, def), "/")
	if v == "" {
		return ""
	}
	u, err := url.Parse(v)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		r.fail(name, errors.New("is not an http(s) URL"))
		return def
	}
	return v
}

func (r *reader) list(name string) []string {
	var out []string
	for item := range strings.SplitSeq(r.str(name, ""), ",") {
		if item = strings.TrimSpace(item); item != "" {
			out = append(out, item)
		}
	}
	return out
}

// routes parses "provider:model" items, e.g. "nvidia:z-ai/glm-5.3-flash,ollama:qwen3:8b".
func (r *reader) routes(name string) []Route {
	var out []Route
	for _, item := range r.list(name) {
		provider, model, ok := strings.Cut(item, ":")
		if !ok || model == "" {
			r.fail(name, fmt.Errorf("%q is not provider:model", item))
			continue
		}
		switch provider {
		case "nvidia", "ollama", "openai":
			out = append(out, Route{Provider: provider, Model: model})
		default:
			r.fail(name, fmt.Errorf("unknown provider %q", provider))
		}
	}
	return out
}
