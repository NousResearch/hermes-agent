// Package http exposes the API endpoints over HTTP and server-sent events.
package http

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"runtime/debug"
	"strings"
	"time"

	kithttp "github.com/go-kit/kit/transport/http"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
)

// Authenticator resolves bearer tokens.
type Authenticator interface {
	Authenticate(ctx context.Context, secret string) (identity.Caller, error)
}

// GatewayAuthenticator resolves the tokens of device gateways.
type GatewayAuthenticator interface {
	Authenticate(ctx context.Context, secret string) (devices.Gateway, error)
}

// Options configure the handler.
type Options struct {
	Endpoints api.Endpoints
	Auth      Authenticator
	Gateways  GatewayAuthenticator
	// Ready reports why the process cannot serve, or nil.
	Ready        func(context.Context) error
	Log          *slog.Logger
	MaxBodyBytes int64
	// ProxyHeader names the header with the client address, set by a trusted proxy. Empty means the
	// connection address.
	ProxyHeader string
}

type route struct {
	pattern string
	op      api.Operation
	decode  kithttp.DecodeRequestFunc
	encode  kithttp.EncodeResponseFunc
}

var accountRoutes = []route{
	{"GET /v1/me", api.OpMe, decode[api.Empty], encode(200)},
	{"PUT /v1/me/preferences", api.OpSetPreferences, decode[api.PreferencesRequest], encode(200)},
	{"GET /v1/admin/emergency-stop", api.OpEmergencyStatus, decode[api.Empty], encode(200)},
	{"PUT /v1/admin/emergency-stop", api.OpSetEmergencyStop, decode[api.EmergencyStop], encode(200)},
}

var conversationRoutes = []route{
	{"POST /v1/sessions", api.OpCreateSession, decode[api.CreateSessionRequest], encode(201)},
	{"GET /v1/sessions", api.OpListSessions, decode[api.ListSessionsRequest], encode(200)},
	{"GET /v1/sessions/{id}", api.OpGetSession, decode[api.ByID], encode(200)},
	{"DELETE /v1/sessions/{id}", api.OpArchiveSession, decode[api.ByID], encode(204)},
	{"GET /v1/sessions/{id}/messages", api.OpListMessages, decode[api.PageRequest], encode(200)},
	{"GET /v1/sessions/{id}/runs", api.OpListRuns, decode[api.PageRequest], encode(200)},
	{"POST /v1/sessions/{id}/runs", api.OpStartRun, decode[api.StartRunRequest], encodeRun},
	{"GET /v1/runs/{id}", api.OpGetRun, decode[api.ByID], encode(200)},
	{"GET /v1/runs/{id}/calls", api.OpListCalls, decode[api.ByID], encode(200)},
	{"GET /v1/runs/{id}/events", api.OpStreamRun, decode[api.StreamRunRequest], encodeEvents},
	{"POST /v1/runs/{id}/cancel", api.OpCancelRun, decode[api.ByID], encode(200)},
	{"POST /v1/runs/{id}/steer", api.OpSteerRun, decode[api.SteerRequest], encode(202)},
	{"POST /v1/runs/{id}/resume", api.OpResumeRun, decode[api.StreamRunRequest], encodeEvents},
}

var permissionRoutes = []route{
	{"GET /v1/tools", api.OpListTools, decode[api.Empty], encode(200)},
	{"PUT /v1/tools/{id}/policy", api.OpSetToolPolicy, decode[api.ToolPolicyRequest], encode(200)},
	{"DELETE /v1/tools/{id}/policy", api.OpDropToolPolicy, decode[api.ToolPolicyRequest], encode(204)},
	{"GET /v1/audit", api.OpAuditLog, decode[api.AuditRequest], encode(200)},
	{"GET /v1/approvals", api.OpListApprovals, decode[api.ListApprovalsRequest], encode(200)},
	{"POST /v1/approvals/{id}", api.OpDecideApproval, decode[api.DecideApprovalRequest], encode(200)},
}

var memoryRoutes = []route{
	{"GET /v1/memories", api.OpListMemories, decode[api.MemoryQuery], encode(200)},
	{"POST /v1/memories", api.OpCreateMemory, decode[api.MemoryRequest], encode(201)},
	{"GET /v1/memories/search", api.OpSearchMemories, decode[api.MemoryQuery], encode(200)},
	{"PUT /v1/memories/{id}", api.OpUpdateMemory, decode[api.MemoryRequest], encode(200)},
	{"DELETE /v1/memories/{id}", api.OpDeleteMemory, decode[api.ByID], encode(204)},
	{"POST /v1/memories/{id}/confirm", api.OpConfirmMemory, decode[api.ByID], encode(200)},
}

var autonomyRoutes = []route{
	{"POST /v1/tasks", api.OpCreateTask, decode[api.CreateTaskRequest], encode(202)},
	{"GET /v1/tasks", api.OpListTasks, decode[api.TaskQuery], encode(200)},
	{"GET /v1/tasks/{id}", api.OpGetTask, decode[api.ByID], encode(200)},
	{"POST /v1/tasks/{id}/cancel", api.OpCancelTask, decode[api.ByID], encode(200)},
	{"POST /v1/schedules", api.OpCreateSchedule, decode[scheduler.Request], encode(201)},
	{"GET /v1/schedules", api.OpListSchedules, decode[api.Empty], encode(200)},
	{"POST /v1/schedules/{id}/pause", api.OpPauseSchedule, decode[api.ByID], encode(200)},
	{"POST /v1/schedules/{id}/resume", api.OpResumeSchedule, decode[api.ByID], encode(200)},
	{"POST /v1/schedules/{id}/run", api.OpRunSchedule, decode[api.ByID], encode(202)},
	{"DELETE /v1/schedules/{id}", api.OpDeleteSchedule, decode[api.ByID], encode(204)},
	{"GET /v1/skills", api.OpListSkills, decode[api.Empty], encode(200)},
	{"POST /v1/skills", api.OpWriteSkill, decode[api.WriteSkillRequest], encode(201)},
	{"GET /v1/skills/versions", api.OpSkillVersions, decode[api.SkillQuery], encode(200)},
	{"GET /v1/skills/{id}/versions/{version}", api.OpGetSkill, decode[api.SkillVersionRequest], encode(200)},
	{"POST /v1/skills/{id}/versions/{version}", api.OpDecideSkill, decode[api.SkillVersionRequest], encode(200)},
	{"DELETE /v1/skills/{id}", api.OpRetireSkill, decode[api.ByID], encode(204)},
}

var deviceRoutes = []route{
	{"POST /v1/gateways", api.OpCreateGateway, decode[api.CreateGatewayRequest], encode(201)},
	{"GET /v1/gateways", api.OpListGateways, decode[api.Empty], encode(200)},
	{"DELETE /v1/gateways/{id}", api.OpRevokeGateway, decode[api.ByID], encode(204)},
	{"GET /v1/devices", api.OpListDevices, decode[api.Empty], encode(200)},
	{"POST /v1/devices/commands", api.OpSendCommand, decode[api.CommandRequest], encode(202)},
	{"GET /v1/devices/commands", api.OpListCommands, decode[api.CommandQuery], encode(200)},
	{"GET /v1/devices/commands/{id}", api.OpGetCommand, decode[api.ByID], encode(200)},
}

// gatewayRoutes accept only the token of a device gateway.
var gatewayRoutes = []route{
	{"PUT /v1/gateway", api.OpAnnounce, decode[devices.Announcement], encode(204)},
	{"POST /v1/gateway/lease", api.OpLease, decode[api.LeaseRequest], encodeLease},
	{"POST /v1/gateway/commands/{id}/start", api.OpStartCommand, decode[api.StartRequest], encode(204)},
	{"POST /v1/gateway/commands/{id}/result", api.OpFinishCommand, decode[api.FinishRequest], encode(204)},
}

func routes() []route {
	var all []route
	for _, group := range [][]route{accountRoutes, conversationRoutes, permissionRoutes, memoryRoutes, autonomyRoutes, deviceRoutes} {
		all = append(all, group...)
	}
	return all
}

// NewHandler builds the whole HTTP surface.
func NewHandler(o Options) http.Handler {
	failures := api.NewLimiter(60)
	users := authenticate(o, failures, o.Auth.Authenticate, api.WithCaller, mux(o.Endpoints, routes()))
	gateways := authenticate(o, failures, o.Gateways.Authenticate, api.WithGateway, mux(o.Endpoints, gatewayRoutes))

	root := http.NewServeMux()
	root.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		_ = writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	root.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		if err := o.Ready(ctx); err != nil {
			o.Log.WarnContext(ctx, "not ready", "err", err)
			_ = writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "unavailable"})
			return
		}
		_ = writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
	})
	root.Handle("/v1/", users)
	root.Handle("/v1/gateway", gateways)
	root.Handle("/v1/gateway/", gateways)
	return otelhttp.NewHandler(recoverPanics(o.Log, harden(o.MaxBodyBytes, root)), "http",
		otelhttp.WithFilter(func(r *http.Request) bool { return strings.HasPrefix(r.URL.Path, "/v1/") }))
}

func mux(endpoints api.Endpoints, routes []route) http.Handler {
	m := http.NewServeMux()
	for _, r := range routes {
		e, ok := endpoints[r.op]
		if !ok {
			panic("no endpoint for operation " + string(r.op)) // a wiring mistake, caught by any test
		}
		m.Handle(r.pattern, kithttp.NewServer(e, r.decode, r.encode, kithttp.ServerErrorEncoder(encodeError)))
	}
	m.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		encodeError(r.Context(), apperr.NotFoundf("no such route"), w)
	})
	return m
}

// authenticate resolves the bearer token before anything reads the body.
func authenticate[T any](o Options, failures *api.Limiter, resolve func(context.Context, string) (T, error),
	with func(context.Context, T) context.Context, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secret, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		if !ok {
			encodeError(r.Context(), apperr.ErrUnauthorized, w)
			return
		}
		who, err := resolve(r.Context(), strings.TrimSpace(secret))
		if err != nil {
			if api.Code(err) == "unauthorized" && !failures.Allow(clientIP(r, o.ProxyHeader)) {
				err = apperr.ErrRateLimited
			} else if api.Code(err) == "internal" {
				o.Log.ErrorContext(r.Context(), "authentication failed", "err", err)
			}
			encodeError(r.Context(), err, w)
			return
		}
		next.ServeHTTP(w, r.WithContext(with(r.Context(), who)))
	})
}

func clientIP(r *http.Request, header string) string {
	if header != "" {
		if first, _, _ := strings.Cut(r.Header.Get(header), ","); first != "" {
			return strings.TrimSpace(first)
		}
	}
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

func harden(maxBody int64, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, maxBody)
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Cache-Control", "no-store")
		h.Set("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
		next.ServeHTTP(w, r)
	})
}

var errPanic = errors.New("panic in handler")

func recoverPanics(log *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if p := recover(); p != nil {
				if p == http.ErrAbortHandler { //nolint:errorlint // net/http compares the panic value itself
					panic(p)
				}
				log.ErrorContext(r.Context(), "panic in handler", "panic", p, "stack", string(debug.Stack()))
				encodeError(r.Context(), errPanic, w)
			}
		}()
		next.ServeHTTP(w, r)
	})
}

// NewServer returns an http.Server with safe timeouts. Writes have no global limit because event
// streams stay open; each handler bounds its own work.
func NewServer(addr string, h http.Handler) *http.Server {
	return &http.Server{
		Addr: addr, Handler: h,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    64 << 10,
	}
}
