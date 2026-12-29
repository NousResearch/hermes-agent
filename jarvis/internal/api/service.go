package api

import (
	"context"
	"log/slog"

	"github.com/go-kit/kit/endpoint"
	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/memory"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/skills"
)

// AccountStore is what account and administration operations need.
type AccountStore interface {
	User(ctx context.Context, id uuid.UUID) (identity.User, error)
	SetPreferences(ctx context.Context, id uuid.UUID, prefs map[string]string) error
	EmergencyStop(ctx context.Context) (bool, error)
	SetEmergencyStop(ctx context.Context, by uuid.UUID, on bool, reason string) error
}

// Deps are the collaborators of the service.
type Deps struct {
	Accounts      AccountStore
	Conversations ConversationStore
	Permissions   permissions.Store
	Memory        *memory.Service
	Tasks         TaskStore
	Schedules     *scheduler.Service
	Skills        *skills.Service
	Devices       *devices.Service
	Sessions      *agent.SessionFactory
	Runner        *agent.Runner
	Broker        *agent.Broker
	Limits        Limits
	Log           *slog.Logger
	Metrics       *observability.Metrics
	Limiter       *Limiter
}

// Limits apply to every run the API creates.
type Limits struct {
	MaxIterations int
	TokenBudget   int64
}

// Service implements the application operations.
type Service struct{ Deps }

// New builds the service.
func New(d Deps) *Service { return &Service{d} }

// Operation names a use case. Transports map their routes to operations.
type Operation string

// Endpoints is every operation wrapped in the common middlewares.
type Endpoints map[Operation]endpoint.Endpoint

type binding struct {
	scope identity.Scope
	fn    endpoint.Endpoint
}

// Operations of the account group.
const (
	OpMe               Operation = "me"
	OpSetPreferences   Operation = "set_preferences"
	OpEmergencyStatus  Operation = "emergency_status"
	OpSetEmergencyStop Operation = "set_emergency_stop"
)

func (s *Service) accountOperations() map[Operation]binding {
	return map[Operation]binding{
		OpMe:               {identity.ScopeAgent, operation(s.me)},
		OpSetPreferences:   {identity.ScopeManage, operation(s.setPreferences)},
		OpEmergencyStatus:  {identity.ScopeAgent, operation(s.emergencyStatus)},
		OpSetEmergencyStop: {identity.ScopeAdmin, operation(s.setEmergencyStop)},
	}
}

// Endpoints builds the endpoint of every operation. Order, outside in: instrumentation, rate limit,
// scope check, operation.
func (s *Service) Endpoints() Endpoints {
	out := Endpoints{}
	for _, group := range []map[Operation]binding{
		s.accountOperations(), s.conversationOperations(), s.permissionOperations(), s.memoryOperations(), s.autonomyOperations(), s.deviceOperations(),
	} {
		for name, b := range group {
			out[name] = endpoint.Chain(
				instrument(string(name), s.Log, s.Metrics),
				limitPerToken(s.Limiter),
				requireScope(b.scope),
			)(b.fn)
		}
	}
	for name, fn := range s.gatewayOperations() {
		out[name] = endpoint.Chain(instrument(string(name), s.Log, s.Metrics), limitPerGateway(s.Limiter))(fn)
	}
	return out
}

func (s *Service) me(_ context.Context, c identity.Caller, _ Empty) (identity.User, error) {
	return c.User, nil
}

// PreferencesRequest replaces the user's preferences.
type PreferencesRequest struct {
	Preferences map[string]string `json:"preferences"`
}

func (s *Service) setPreferences(ctx context.Context, c identity.Caller, r PreferencesRequest) (identity.User, error) {
	if len(r.Preferences) > 50 {
		return identity.User{}, apperr.Invalidf("at most 50 preferences")
	}
	for k, v := range r.Preferences {
		if k == "" || len(k) > 64 || len(v) > 500 {
			return identity.User{}, apperr.Invalidf("preference %.64q: keys have 1 to 64 characters and values up to 500", k)
		}
	}
	if r.Preferences == nil {
		r.Preferences = map[string]string{}
	}
	if err := s.Accounts.SetPreferences(ctx, c.User.ID, r.Preferences); err != nil {
		return identity.User{}, err
	}
	return s.Accounts.User(ctx, c.User.ID)
}

// EmergencyStop is the state of the global pause.
type EmergencyStop struct {
	Enabled bool   `json:"enabled"`
	Reason  string `json:"reason,omitempty"`
}

func (s *Service) emergencyStatus(ctx context.Context, _ identity.Caller, _ Empty) (EmergencyStop, error) {
	on, err := s.Accounts.EmergencyStop(ctx)
	return EmergencyStop{Enabled: on}, err
}

func (s *Service) setEmergencyStop(ctx context.Context, c identity.Caller, r EmergencyStop) (EmergencyStop, error) {
	return r, s.Accounts.SetEmergencyStop(ctx, c.User.ID, r.Enabled, r.Reason)
}
