package api

import (
	"context"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// ConversationStore is what session and run operations need.
type ConversationStore interface {
	CreateSession(ctx context.Context, s conversation.Session) (conversation.Session, error)
	UserSession(ctx context.Context, user, id uuid.UUID) (conversation.Session, error)
	Sessions(ctx context.Context, user uuid.UUID, kind conversation.SessionKind, limit int) ([]conversation.Session, error)
	ArchiveSession(ctx context.Context, user, id uuid.UUID) error
	History(ctx context.Context, user, session uuid.UUID, after int64, limit int) ([]conversation.Message, error)
	CreateRun(ctx context.Context, n conversation.NewRun) (conversation.Run, bool, error)
	UserRun(ctx context.Context, user, id uuid.UUID) (conversation.Run, error)
	SessionRuns(ctx context.Context, user, session uuid.UUID, limit int) ([]conversation.Run, error)
	CancelRun(ctx context.Context, user, id uuid.UUID) (conversation.Run, error)
	AddInput(ctx context.Context, user, run uuid.UUID, text string) error
	Events(ctx context.Context, run uuid.UUID, after int64, limit int) ([]conversation.Event, error)
	UserExecutions(ctx context.Context, user, run uuid.UUID) ([]tools.Execution, error)
}

// Operations of the conversation group.
const (
	OpCreateSession  Operation = "create_session"
	OpListSessions   Operation = "list_sessions"
	OpGetSession     Operation = "get_session"
	OpArchiveSession Operation = "archive_session"
	OpListMessages   Operation = "list_messages"
	OpListRuns       Operation = "list_runs"
	OpStartRun       Operation = "start_run"
	OpGetRun         Operation = "get_run"
	OpListCalls      Operation = "list_tool_calls"
	OpStreamRun      Operation = "stream_run"
	OpCancelRun      Operation = "cancel_run"
	OpSteerRun       Operation = "steer_run"
	OpResumeRun      Operation = "resume_run"
)

func (s *Service) conversationOperations() map[Operation]binding {
	return map[Operation]binding{
		OpCreateSession:  {identity.ScopeAgent, operation(s.createSession)},
		OpListSessions:   {identity.ScopeAgent, operation(s.listSessions)},
		OpGetSession:     {identity.ScopeAgent, operation(s.getSession)},
		OpArchiveSession: {identity.ScopeAgent, operation(s.archiveSession)},
		OpListMessages:   {identity.ScopeAgent, operation(s.listMessages)},
		OpListRuns:       {identity.ScopeAgent, operation(s.listRuns)},
		OpStartRun:       {identity.ScopeAgent, operation(s.startRun)},
		OpGetRun:         {identity.ScopeAgent, operation(s.getRun)},
		OpListCalls:      {identity.ScopeAgent, operation(s.listCalls)},
		OpStreamRun:      {identity.ScopeAgent, operation(s.streamRun)},
		OpCancelRun:      {identity.ScopeAgent, operation(s.cancelRun)},
		OpSteerRun:       {identity.ScopeAgent, operation(s.steerRun)},
		OpResumeRun:      {identity.ScopeAgent, operation(s.resumeRun)},
	}
}

// List wraps collections, so that fields can be added later without breaking clients.
type List[T any] struct {
	Data []T `json:"data"`
}

func list[T any](items []T, err error) (List[T], error) {
	if items == nil {
		items = []T{}
	}
	return List[T]{items}, err
}

func limitOr(n, def, ceiling int) int {
	if n <= 0 {
		return def
	}
	return min(n, ceiling)
}

// CreateSessionRequest opens a conversation.
type CreateSessionRequest struct {
	Title string `json:"title"`
}

func (s *Service) createSession(ctx context.Context, c identity.Caller, r CreateSessionRequest) (conversation.Session, error) {
	if len(r.Title) > 200 {
		return conversation.Session{}, apperr.Invalidf("the title has at most 200 characters")
	}
	n, err := s.Sessions.New(ctx, c.User, agent.SessionOptions{Kind: conversation.Interactive, Title: strings.TrimSpace(r.Title), Attended: true, Permissions: c.User.Permissions})
	if err != nil {
		return n, err
	}
	return s.Conversations.CreateSession(ctx, n)
}

// ListSessionsRequest filters conversations. Kind defaults to interactive.
type ListSessionsRequest struct {
	Kind  string `query:"kind" json:"-"`
	Limit int    `query:"limit" json:"-"`
}

func (s *Service) listSessions(ctx context.Context, c identity.Caller, r ListSessionsRequest) (List[conversation.Session], error) {
	kind := conversation.SessionKind(r.Kind)
	switch kind {
	case "":
		kind = conversation.Interactive
	case conversation.Interactive, conversation.Background, conversation.Subagent:
	default:
		return List[conversation.Session]{}, apperr.Invalidf("kind must be interactive, background or subagent")
	}
	return list(s.Conversations.Sessions(ctx, c.User.ID, kind, limitOr(r.Limit, 50, 200)))
}

func (s *Service) getSession(ctx context.Context, c identity.Caller, r ByID) (conversation.Session, error) {
	return s.Conversations.UserSession(ctx, c.User.ID, r.ID)
}

func (s *Service) archiveSession(ctx context.Context, c identity.Caller, r ByID) (Empty, error) {
	return Empty{}, s.Conversations.ArchiveSession(ctx, c.User.ID, r.ID)
}

// PageRequest walks a collection of a resource forward.
type PageRequest struct {
	ID    uuid.UUID `path:"id" json:"-"`
	After int64     `query:"after" json:"-"`
	Limit int       `query:"limit" json:"-"`
}

func (s *Service) listMessages(ctx context.Context, c identity.Caller, r PageRequest) (List[conversation.Message], error) {
	if _, err := s.Conversations.UserSession(ctx, c.User.ID, r.ID); err != nil {
		return List[conversation.Message]{}, err
	}
	return list(s.Conversations.History(ctx, c.User.ID, r.ID, r.After, limitOr(r.Limit, 100, 500)))
}

func (s *Service) listRuns(ctx context.Context, c identity.Caller, r PageRequest) (List[conversation.Run], error) {
	if _, err := s.Conversations.UserSession(ctx, c.User.ID, r.ID); err != nil {
		return List[conversation.Run]{}, err
	}
	return list(s.Conversations.SessionRuns(ctx, c.User.ID, r.ID, limitOr(r.Limit, 50, 200)))
}

// StartRunRequest sends a message to the agent.
type StartRunRequest struct {
	Session        uuid.UUID `path:"id" json:"-"`
	IdempotencyKey string    `header:"Idempotency-Key" json:"-"`
	Message        string    `json:"message"`
	// Stream runs the agent in this process and answers with server-sent events. Without it the run is
	// queued for a worker and the answer is the run itself.
	Stream bool `json:"stream"`
}

// maxMessage bounds what a user sends at once, in bytes.
const maxMessage = 200_000

func checkMessage(text string) error {
	if strings.TrimSpace(text) == "" || len(text) > maxMessage {
		return apperr.Invalidf("the message must have 1 to %d bytes", maxMessage)
	}
	return nil
}

func (s *Service) checkRunning(ctx context.Context) error {
	on, err := s.Accounts.EmergencyStop(ctx)
	if err == nil && on {
		err = apperr.Unavailablef("the emergency stop is on; no new work starts until it is released")
	}
	return err
}

func (s *Service) startRun(ctx context.Context, c identity.Caller, r StartRunRequest) (any, error) {
	if err := checkMessage(r.Message); err != nil {
		return nil, err
	}
	if len(r.IdempotencyKey) > 200 {
		return nil, apperr.Invalidf("the idempotency key has at most 200 characters")
	}
	if err := s.checkRunning(ctx); err != nil {
		return nil, err
	}
	if _, err := s.Conversations.UserSession(ctx, c.User.ID, r.Session); err != nil {
		return nil, err
	}
	n := conversation.NewRun{ID: uuid.Must(uuid.NewV7()), SessionID: r.Session, UserID: c.User.ID, Message: r.Message,
		MaxIterations: s.Limits.MaxIterations, TokenBudget: s.Limits.TokenBudget}
	if r.IdempotencyKey != "" {
		n.IdempotencyKey = "api:" + r.IdempotencyKey
	}
	if r.Stream {
		n.Delay = 3 * time.Second
	}
	run, _, err := s.Conversations.CreateRun(ctx, n)
	if err != nil {
		return nil, err
	}
	if !r.Stream {
		s.Runner.Wake()
		return run, nil
	}
	stream := s.newStream(run.ID, 0)
	if err := s.Runner.Start(ctx, run.ID); err != nil {
		stream.Close()
		return nil, err
	}
	return stream, nil
}

func (s *Service) getRun(ctx context.Context, c identity.Caller, r ByID) (conversation.Run, error) {
	return s.Conversations.UserRun(ctx, c.User.ID, r.ID)
}

func (s *Service) listCalls(ctx context.Context, c identity.Caller, r ByID) (List[tools.Execution], error) {
	if _, err := s.Conversations.UserRun(ctx, c.User.ID, r.ID); err != nil {
		return List[tools.Execution]{}, err
	}
	return list(s.Conversations.UserExecutions(ctx, c.User.ID, r.ID))
}

// StreamRunRequest follows a run. LastEventID, sent by browsers that reconnect, wins over After.
type StreamRunRequest struct {
	ID          uuid.UUID `path:"id" json:"-"`
	After       int64     `query:"after" json:"-"`
	LastEventID int64     `header:"Last-Event-ID" json:"-"`
}

func (s *Service) streamRun(ctx context.Context, c identity.Caller, r StreamRunRequest) (*RunStream, error) {
	if _, err := s.Conversations.UserRun(ctx, c.User.ID, r.ID); err != nil {
		return nil, err
	}
	return s.newStream(r.ID, max(r.After, r.LastEventID)), nil
}

func (s *Service) cancelRun(ctx context.Context, c identity.Caller, r ByID) (conversation.Run, error) {
	return s.Conversations.CancelRun(ctx, c.User.ID, r.ID)
}

// SteerRequest adds a message to a run in progress.
type SteerRequest struct {
	ID      uuid.UUID `path:"id" json:"-"`
	Message string    `json:"message"`
}

func (s *Service) steerRun(ctx context.Context, c identity.Caller, r SteerRequest) (Empty, error) {
	if err := checkMessage(r.Message); err != nil {
		return Empty{}, err
	}
	return Empty{}, s.Conversations.AddInput(ctx, c.User.ID, r.ID, r.Message)
}

// resumeRun continues a queued run in this process, for hosts without a worker.
func (s *Service) resumeRun(ctx context.Context, c identity.Caller, r StreamRunRequest) (*RunStream, error) {
	if err := s.checkRunning(ctx); err != nil {
		return nil, err
	}
	run, err := s.Conversations.UserRun(ctx, c.User.ID, r.ID)
	if err != nil {
		return nil, err
	}
	if run.Status.Final() || run.Status == conversation.RunWaitingApproval {
		return nil, apperr.Conflictf("the run is %s", run.Status)
	}
	stream := s.newStream(r.ID, max(r.After, r.LastEventID))
	if err := s.Runner.Start(ctx, r.ID); err != nil {
		stream.Close()
		return nil, err
	}
	return stream, nil
}
