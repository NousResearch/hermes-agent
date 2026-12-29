package api

import (
	"context"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/skills"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tasks"
)

// TaskStore is what task operations need.
type TaskStore interface {
	EnqueueTask(ctx context.Context, n tasks.New) (tasks.Task, bool, error)
	Tasks(ctx context.Context, user uuid.UUID, status tasks.Status, limit int) ([]tasks.Task, error)
	UserTask(ctx context.Context, user, id uuid.UUID) (tasks.Task, error)
	CancelTask(ctx context.Context, user, id uuid.UUID) (tasks.Task, error)
}

// Operations of the autonomy group.
const (
	OpCreateTask     Operation = "create_task"
	OpListTasks      Operation = "list_tasks"
	OpGetTask        Operation = "get_task"
	OpCancelTask     Operation = "cancel_task"
	OpCreateSchedule Operation = "create_schedule"
	OpListSchedules  Operation = "list_schedules"
	OpPauseSchedule  Operation = "pause_schedule"
	OpResumeSchedule Operation = "resume_schedule"
	OpRunSchedule    Operation = "run_schedule"
	OpDeleteSchedule Operation = "delete_schedule"
	OpListSkills     Operation = "list_skills"
	OpSkillVersions  Operation = "list_skill_versions"
	OpGetSkill       Operation = "get_skill_version"
	OpWriteSkill     Operation = "write_skill"
	OpDecideSkill    Operation = "decide_skill_version"
	OpRetireSkill    Operation = "retire_skill"
)

func (s *Service) autonomyOperations() map[Operation]binding {
	return map[Operation]binding{
		OpCreateTask:     {identity.ScopeAgent, operation(s.createTask)},
		OpListTasks:      {identity.ScopeAgent, operation(s.listTasks)},
		OpGetTask:        {identity.ScopeAgent, operation(s.getTask)},
		OpCancelTask:     {identity.ScopeAgent, operation(s.cancelTask)},
		OpCreateSchedule: {identity.ScopeManage, operation(s.createSchedule)},
		OpListSchedules:  {identity.ScopeAgent, operation(s.listSchedules)},
		OpPauseSchedule:  {identity.ScopeManage, operation(s.pauseSchedule)},
		OpResumeSchedule: {identity.ScopeManage, operation(s.resumeSchedule)},
		OpRunSchedule:    {identity.ScopeManage, operation(s.runSchedule)},
		OpDeleteSchedule: {identity.ScopeManage, operation(s.deleteSchedule)},
		OpListSkills:     {identity.ScopeAgent, operation(s.listSkills)},
		OpSkillVersions:  {identity.ScopeAgent, operation(s.skillVersions)},
		OpGetSkill:       {identity.ScopeAgent, operation(s.getSkill)},
		OpWriteSkill:     {identity.ScopeManage, operation(s.writeSkill)},
		OpDecideSkill:    {identity.ScopeManage, operation(s.decideSkill)},
		OpRetireSkill:    {identity.ScopeManage, operation(s.retireSkill)},
	}
}

// CreateTaskRequest gives the agent something to do in the background.
type CreateTaskRequest struct {
	IdempotencyKey string    `header:"Idempotency-Key" json:"-"`
	Title          string    `json:"title"`
	Prompt         string    `json:"prompt"`
	Tools          []string  `json:"tools"`
	RunAt          time.Time `json:"run_at"`
}

func (s *Service) createTask(ctx context.Context, c identity.Caller, r CreateTaskRequest) (tasks.Task, error) {
	if err := checkMessage(r.Prompt); err != nil {
		return tasks.Task{}, err
	}
	if r.Title = strings.TrimSpace(r.Title); r.Title == "" {
		r.Title = "Background task"
	}
	if len(r.Title) > 200 || len(r.IdempotencyKey) > 200 {
		return tasks.Task{}, apperr.Invalidf("the title and the idempotency key have at most 200 characters")
	}
	if err := s.checkRunning(ctx); err != nil {
		return tasks.Task{}, err
	}
	n := tasks.New{ID: uuid.Must(uuid.NewV7()), UserID: c.User.ID, Kind: tasks.KindPrompt, Title: r.Title, MaxAttempts: 3, AvailableAt: r.RunAt,
		Payload: tasks.PromptPayload{Prompt: r.Prompt, Tools: r.Tools}}
	if r.IdempotencyKey != "" {
		n.IdempotencyKey = "api:" + r.IdempotencyKey
	}
	t, _, err := s.Tasks.EnqueueTask(ctx, n)
	return t, err
}

// TaskQuery filters tasks.
type TaskQuery struct {
	Status string `query:"status" json:"-"`
	Limit  int    `query:"limit" json:"-"`
}

func (s *Service) listTasks(ctx context.Context, c identity.Caller, r TaskQuery) (List[tasks.Task], error) {
	return list(s.Tasks.Tasks(ctx, c.User.ID, tasks.Status(r.Status), limitOr(r.Limit, 50, 200)))
}

func (s *Service) getTask(ctx context.Context, c identity.Caller, r ByID) (tasks.Task, error) {
	return s.Tasks.UserTask(ctx, c.User.ID, r.ID)
}

func (s *Service) cancelTask(ctx context.Context, c identity.Caller, r ByID) (tasks.Task, error) {
	return s.Tasks.CancelTask(ctx, c.User.ID, r.ID)
}

func (s *Service) createSchedule(ctx context.Context, c identity.Caller, r scheduler.Request) (scheduler.Schedule, error) {
	return s.Schedules.Create(ctx, c.User.ID, r)
}

func (s *Service) listSchedules(ctx context.Context, c identity.Caller, _ Empty) (List[scheduler.Schedule], error) {
	return list(s.Schedules.Store.Schedules(ctx, c.User.ID))
}

func (s *Service) pauseSchedule(ctx context.Context, c identity.Caller, r ByID) (scheduler.Schedule, error) {
	return s.Schedules.Enable(ctx, c.User.ID, r.ID, false)
}

func (s *Service) resumeSchedule(ctx context.Context, c identity.Caller, r ByID) (scheduler.Schedule, error) {
	return s.Schedules.Enable(ctx, c.User.ID, r.ID, true)
}

func (s *Service) runSchedule(ctx context.Context, c identity.Caller, r ByID) (tasks.Task, error) {
	return s.Schedules.RunNow(ctx, c.User.ID, r.ID)
}

func (s *Service) deleteSchedule(ctx context.Context, c identity.Caller, r ByID) (Empty, error) {
	return Empty{}, s.Schedules.Store.DeleteSchedule(ctx, c.User.ID, r.ID)
}

func (s *Service) listSkills(ctx context.Context, c identity.Caller, _ Empty) (List[skills.Summary], error) {
	return list(s.Skills.Available(ctx, c.User.ID))
}

// SkillQuery filters versions by status.
type SkillQuery struct {
	Status string `query:"status" json:"-"`
}

func (s *Service) skillVersions(ctx context.Context, c identity.Caller, r SkillQuery) (List[skills.Version], error) {
	return list(s.Skills.Versions(ctx, c.User.ID, skills.Status(r.Status)))
}

// SkillVersionRequest names a version, and for a decision says what to do with it.
type SkillVersionRequest struct {
	Skill    uuid.UUID `path:"id" json:"-"`
	Version  int       `path:"version" json:"-"`
	Decision string    `json:"decision"` // approve or reject
}

func (s *Service) getSkill(ctx context.Context, c identity.Caller, r SkillVersionRequest) (skills.Version, error) {
	return s.Skills.Version(ctx, c.User.ID, r.Skill, r.Version)
}

func (s *Service) decideSkill(ctx context.Context, c identity.Caller, r SkillVersionRequest) (skills.Version, error) {
	if r.Decision != "approve" && r.Decision != "reject" {
		return skills.Version{}, apperr.Invalidf("decision must be approve or reject")
	}
	return s.Skills.Decide(ctx, c.User.ID, r.Skill, r.Version, r.Decision == "approve")
}

// WriteSkillRequest stores a skill written by the user.
type WriteSkillRequest struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Content     string `json:"content"`
	Draft       bool   `json:"draft"`
}

func (s *Service) writeSkill(ctx context.Context, c identity.Caller, r WriteSkillRequest) (skills.Version, error) {
	return s.Skills.Write(ctx, c.User.ID, r.Name, r.Description, r.Content, r.Draft)
}

func (s *Service) retireSkill(ctx context.Context, c identity.Caller, r ByID) (Empty, error) {
	return Empty{}, s.Skills.Retire(ctx, c.User.ID, r.ID)
}
