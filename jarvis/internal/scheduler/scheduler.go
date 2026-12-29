package scheduler

import (
	"context"
	"log/slog"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tasks"
)

// Schedule gives the agent a prompt at chosen times.
type Schedule struct {
	ID        uuid.UUID  `json:"id"`
	UserID    uuid.UUID  `json:"-"`
	Name      string     `json:"name"`
	Prompt    string     `json:"prompt"`
	Spec      string     `json:"schedule"`
	Timezone  string     `json:"timezone"`
	Tools     []string   `json:"tools,omitempty"`
	Enabled   bool       `json:"enabled"`
	NextRunAt *time.Time `json:"next_run_at"`
	LastRunAt *time.Time `json:"last_run_at"`
	Note      string     `json:"note,omitempty"`
	CreatedAt time.Time  `json:"created_at"`
}

// Firing is the decision about a due schedule.
type Firing struct {
	Task *tasks.New // nil when the occurrence is skipped
	Next *time.Time // nil ends the schedule
	Note string
}

// Store persists schedules.
type Store interface {
	CreateSchedule(ctx context.Context, s Schedule) (Schedule, error)
	Schedules(ctx context.Context, user uuid.UUID) ([]Schedule, error)
	Schedule(ctx context.Context, user, id uuid.UUID) (Schedule, error)
	SetScheduleEnabled(ctx context.Context, user, id uuid.UUID, enabled bool, next *time.Time) (Schedule, error)
	DeleteSchedule(ctx context.Context, user, id uuid.UUID) error
	// FireSchedules locks what is due, and stores each task with its schedule's next time in one
	// transaction, so an occurrence is neither lost nor repeated.
	FireSchedules(ctx context.Context, decide func(s Schedule, now time.Time) Firing) (int, error)
	EnqueueTask(ctx context.Context, n tasks.New) (tasks.Task, bool, error)
}

// Service manages schedules.
type Service struct {
	Store Store
	Log   *slog.Logger
	Now   func() time.Time
}

const maxSchedules = 100

// Request describes a schedule to create.
type Request struct {
	Name     string   `json:"name"`
	Prompt   string   `json:"prompt"`
	Schedule string   `json:"schedule"`
	Timezone string   `json:"timezone"`
	Tools    []string `json:"tools"`
}

// Create validates and stores a schedule.
func (s *Service) Create(ctx context.Context, user uuid.UUID, r Request) (Schedule, error) {
	r.Name, r.Prompt = strings.TrimSpace(r.Name), strings.TrimSpace(r.Prompt)
	if n := utf8.RuneCountInString(r.Name); n == 0 || n > 100 {
		return Schedule{}, apperr.Invalidf("the name has 1 to 100 characters")
	}
	if len(r.Prompt) == 0 || len(r.Prompt) > 20_000 {
		return Schedule{}, apperr.Invalidf("the prompt has 1 to 20000 bytes")
	}
	if reason, ok := security.CheckPersistent(r.Prompt); !ok {
		return Schedule{}, apperr.Invalidf("this prompt cannot be scheduled: %s", reason)
	}
	if r.Timezone == "" {
		r.Timezone = "UTC"
	}
	now := s.Now()
	spec, err := Parse(r.Schedule, r.Timezone, now)
	if err != nil {
		return Schedule{}, err
	}
	next, ok := spec.First(now)
	if !ok {
		return Schedule{}, apperr.Invalidf("the schedule %q has no time in the future", r.Schedule)
	}
	existing, err := s.Store.Schedules(ctx, user)
	if err != nil {
		return Schedule{}, err
	}
	if len(existing) >= maxSchedules {
		return Schedule{}, apperr.Invalidf("at most %d schedules per user", maxSchedules)
	}
	return s.Store.CreateSchedule(ctx, Schedule{ID: uuid.Must(uuid.NewV7()), UserID: user, Name: r.Name, Prompt: r.Prompt, Spec: spec.String(),
		Timezone: r.Timezone, Tools: r.Tools, Enabled: true, NextRunAt: &next})
}

// Enable pauses or resumes a schedule. Resuming counts from now.
func (s *Service) Enable(ctx context.Context, user, id uuid.UUID, enabled bool) (Schedule, error) {
	sched, err := s.Store.Schedule(ctx, user, id)
	if err != nil || !enabled {
		if err != nil {
			return sched, err
		}
		return s.Store.SetScheduleEnabled(ctx, user, id, false, nil)
	}
	now := s.Now()
	spec, err := Parse(sched.Spec, sched.Timezone, now)
	if err != nil {
		return sched, err
	}
	next, ok := spec.First(now)
	if !ok {
		return sched, apperr.Conflictf("the time of this schedule has passed")
	}
	return s.Store.SetScheduleEnabled(ctx, user, id, true, &next)
}

func prompt(s Schedule, key string) tasks.New {
	return tasks.New{ID: uuid.Must(uuid.NewV7()), UserID: s.UserID, Kind: tasks.KindPrompt, Title: s.Name, MaxAttempts: 3, ScheduleID: &s.ID,
		Payload: tasks.PromptPayload{Prompt: s.Prompt, Tools: s.Tools}, IdempotencyKey: "schedule:" + s.ID.String() + ":" + key}
}

// RunNow starts an extra occurrence.
func (s *Service) RunNow(ctx context.Context, user, id uuid.UUID) (tasks.Task, error) {
	sched, err := s.Store.Schedule(ctx, user, id)
	if err != nil {
		return tasks.Task{}, err
	}
	t, _, err := s.Store.EnqueueTask(ctx, prompt(sched, "manual:"+uuid.NewString()))
	return t, err
}

// Tick enqueues what is due and returns how many schedules it handled.
func (s *Service) Tick(ctx context.Context) (int, error) {
	return s.Store.FireSchedules(ctx, func(sched Schedule, now time.Time) Firing {
		spec, err := Parse(sched.Spec, sched.Timezone, now)
		if err != nil { // validated when it was created; a time zone may have left the database
			s.Log.ErrorContext(ctx, "schedule cannot be read", "schedule", sched.ID.String(), "err", err)
			return Firing{Note: "disabled: " + err.Error()}
		}
		run, next, note := spec.Decide(*sched.NextRunAt, now)
		f := Firing{Next: next, Note: note}
		if run {
			t := prompt(sched, sched.NextRunAt.UTC().Format(time.RFC3339Nano))
			f.Task = &t
		}
		return f
	})
}
