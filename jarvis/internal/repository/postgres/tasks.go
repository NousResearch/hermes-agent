package postgres

import (
	"context"
	"errors"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/scheduler"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tasks"
)

const taskCols = `t.id, t.user_id, t.kind, t.title, t.payload, t.status, t.attempts, t.max_attempts, t.available_at, t.schedule_id, t.run_id, t.result, t.error, t.created_at, t.finished_at, t.lease_token`

func scanTask(row pgx.CollectableRow) (tasks.Task, error) {
	var t tasks.Task
	err := row.Scan(&t.ID, &t.UserID, &t.Kind, &t.Title, &t.Payload, &t.Status, &t.Attempts, &t.MaxAttempts, &t.AvailableAt, &t.ScheduleID, &t.RunID, &t.Result, &t.Error, &t.CreatedAt, &t.FinishedAt, &t.LeaseToken)
	return t, err
}

// EnqueueTask implements tasks.Store.
func (s *Store) EnqueueTask(ctx context.Context, n tasks.New) (t tasks.Task, created bool, err error) {
	return enqueueTask(ctx, s.pool, n)
}

func enqueueTask(ctx context.Context, q querier, n tasks.New) (tasks.Task, bool, error) {
	var key *string
	if n.IdempotencyKey != "" {
		key = &n.IdempotencyKey
	}
	var at *time.Time
	if !n.AvailableAt.IsZero() {
		at = &n.AvailableAt
	}
	t, err := one(ctx, q, "task", scanTask, `INSERT INTO tasks AS t (id, user_id, kind, title, payload, idempotency_key, max_attempts, available_at, schedule_id)
		VALUES ($1, $2, $3, $4, $5, $6, $7, coalesce($8, now()), $9) ON CONFLICT (user_id, idempotency_key) DO NOTHING RETURNING `+taskCols,
		n.ID, n.UserID, n.Kind, clean(n.Title), n.Payload, key, n.MaxAttempts, at, n.ScheduleID)
	if !errors.Is(err, apperr.ErrNotFound) {
		return t, err == nil, err
	}
	t, err = one(ctx, q, "task", scanTask, `SELECT `+taskCols+` FROM tasks t WHERE t.user_id = $1 AND t.idempotency_key = $2`, n.UserID, key)
	return t, false, err
}

// ClaimTask implements tasks.Store.
func (s *Store) ClaimTask(ctx context.Context, owner string, lease time.Duration, kinds []string) (tasks.Task, error) {
	return one(ctx, s.pool, "task", scanTask, `UPDATE tasks t SET status = 'running', attempts = t.attempts + 1, lease_token = t.lease_token + 1, lease_owner = $1,
			lease_until = now() + $2::bigint * interval '1 millisecond'
		WHERE t.id = (SELECT id FROM tasks WHERE kind = ANY($3) AND available_at <= now() AND (status = 'queued' OR (status = 'running' AND lease_until < now()))
				AND NOT `+stopped+` ORDER BY available_at FOR UPDATE SKIP LOCKED LIMIT 1)
		RETURNING `+taskCols, owner, lease.Milliseconds(), kinds)
}

const taskLease = ` WHERE id = $1 AND lease_token = $2 AND status = 'running'`

// RenewTask implements tasks.Store.
func (s *Store) RenewTask(ctx context.Context, l tasks.Lease, lease time.Duration) (cancel bool, err error) {
	err = s.pool.QueryRow(ctx, `UPDATE tasks SET lease_until = now() + $3::bigint * interval '1 millisecond'`+taskLease+` RETURNING cancel_requested`,
		l.TaskID, l.Token, lease.Milliseconds()).Scan(&cancel)
	if errors.Is(err, pgx.ErrNoRows) {
		return false, apperr.ErrLeaseLost
	}
	return cancel, err
}

// SetTaskRun implements tasks.Store.
func (s *Store) SetTaskRun(ctx context.Context, l tasks.Lease, run uuid.UUID) error {
	tag, err := s.pool.Exec(ctx, `UPDATE tasks SET run_id = $3`+taskLease, l.TaskID, l.Token, run)
	return mustAffect(tag, err, apperr.ErrLeaseLost)
}

// EndTask implements tasks.Store.
func (s *Store) EndTask(ctx context.Context, l tasks.Lease, o tasks.Outcome) error {
	tag, err := s.pool.Exec(ctx, `UPDATE tasks SET status = $3, result = $4, error = $5, lease_until = NULL,
		attempts = CASE WHEN $7 THEN greatest(attempts - 1, 0) ELSE attempts END,
		available_at = now() + $6::bigint * interval '1 millisecond',
		finished_at = CASE WHEN $3 IN ('succeeded', 'failed', 'cancelled') THEN now() END`+taskLease,
		l.TaskID, l.Token, o.Status, clean(o.Result), clean(o.Error), o.Delay.Milliseconds(), o.Voluntary)
	return mustAffect(tag, err, apperr.ErrLeaseLost)
}

// Tasks lists the tasks of a user, newest first. An empty status lists all.
func (s *Store) Tasks(ctx context.Context, user uuid.UUID, status tasks.Status, limit int) ([]tasks.Task, error) {
	return many(ctx, s.pool, "tasks", scanTask, `SELECT `+taskCols+` FROM tasks t WHERE t.user_id = $1 AND ($2 = '' OR t.status = $2) ORDER BY t.created_at DESC LIMIT $3`, user, status, limit)
}

// UserTask returns a task of a user.
func (s *Store) UserTask(ctx context.Context, user, id uuid.UUID) (tasks.Task, error) {
	return one(ctx, s.pool, "task", scanTask, `SELECT `+taskCols+` FROM tasks t WHERE t.id = $1 AND t.user_id = $2`, id, user)
}

// CancelTask stops a task. A running one stops at its next heartbeat.
func (s *Store) CancelTask(ctx context.Context, user, id uuid.UUID) (tasks.Task, error) {
	t, err := one(ctx, s.pool, "task", scanTask, `UPDATE tasks t SET cancel_requested = true,
			status = CASE WHEN t.status = 'queued' THEN 'cancelled' ELSE t.status END,
			finished_at = CASE WHEN t.status = 'queued' THEN now() END
		WHERE t.id = $1 AND t.user_id = $2 AND t.status IN ('queued', 'running') RETURNING `+taskCols, id, user)
	if !errors.Is(err, apperr.ErrNotFound) {
		return t, err
	}
	if t, err = s.UserTask(ctx, user, id); err != nil {
		return t, err
	}
	return t, apperr.Conflictf("the task already ended as %s", t.Status)
}

const scheduleCols = `s.id, s.user_id, s.name, s.prompt, s.spec, s.timezone, s.tools, s.enabled, s.next_run_at, s.last_run_at, s.note, s.created_at`

func scanSchedule(row pgx.CollectableRow) (scheduler.Schedule, error) {
	var v scheduler.Schedule
	err := row.Scan(&v.ID, &v.UserID, &v.Name, &v.Prompt, &v.Spec, &v.Timezone, &v.Tools, &v.Enabled, &v.NextRunAt, &v.LastRunAt, &v.Note, &v.CreatedAt)
	return v, err
}

// CreateSchedule implements scheduler.Store.
func (s *Store) CreateSchedule(ctx context.Context, n scheduler.Schedule) (scheduler.Schedule, error) {
	v, err := one(ctx, s.pool, "schedule", scanSchedule, `INSERT INTO schedules AS s (id, user_id, name, prompt, spec, timezone, tools, enabled, next_run_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING `+scheduleCols, n.ID, n.UserID, clean(n.Name), clean(n.Prompt), n.Spec, n.Timezone, n.Tools, n.Enabled, n.NextRunAt)
	if err != nil && violates(err, "schedules_user_id_name_key") {
		return v, apperr.Conflictf("there is already a schedule named %q", n.Name)
	}
	return v, err
}

// Schedules implements scheduler.Store.
func (s *Store) Schedules(ctx context.Context, user uuid.UUID) ([]scheduler.Schedule, error) {
	return many(ctx, s.pool, "schedules", scanSchedule, `SELECT `+scheduleCols+` FROM schedules s WHERE s.user_id = $1 ORDER BY s.created_at`, user)
}

// Schedule implements scheduler.Store.
func (s *Store) Schedule(ctx context.Context, user, id uuid.UUID) (scheduler.Schedule, error) {
	return one(ctx, s.pool, "schedule", scanSchedule, `SELECT `+scheduleCols+` FROM schedules s WHERE s.id = $1 AND s.user_id = $2`, id, user)
}

// SetScheduleEnabled implements scheduler.Store.
func (s *Store) SetScheduleEnabled(ctx context.Context, user, id uuid.UUID, enabled bool, next *time.Time) (scheduler.Schedule, error) {
	return one(ctx, s.pool, "schedule", scanSchedule, `UPDATE schedules s SET enabled = $3, next_run_at = $4, note = '', updated_at = now()
		WHERE s.id = $1 AND s.user_id = $2 RETURNING `+scheduleCols, id, user, enabled, next)
}

// DeleteSchedule implements scheduler.Store.
func (s *Store) DeleteSchedule(ctx context.Context, user, id uuid.UUID) error {
	tag, err := s.pool.Exec(ctx, `DELETE FROM schedules WHERE id = $1 AND user_id = $2`, id, user)
	return mustAffect(tag, err, apperr.NotFoundf("schedule not found"))
}

// FireSchedules implements scheduler.Store. SKIP LOCKED lets several workers tick at once.
func (s *Store) FireSchedules(ctx context.Context, decide func(scheduler.Schedule, time.Time) scheduler.Firing) (int, error) {
	n := 0
	err := s.tx(ctx, func(tx pgx.Tx) error {
		var now time.Time
		if err := tx.QueryRow(ctx, `SELECT now()`).Scan(&now); err != nil {
			return err
		}
		due, err := many(ctx, tx, "schedules", scanSchedule, `SELECT `+scheduleCols+` FROM schedules s
			WHERE s.enabled AND s.next_run_at <= now() AND NOT `+stopped+` ORDER BY s.next_run_at FOR UPDATE SKIP LOCKED LIMIT 50`)
		if err != nil {
			return err
		}
		for _, sched := range due {
			f := decide(sched, now)
			if f.Task != nil {
				if _, _, err := enqueueTask(ctx, tx, *f.Task); err != nil {
					return err
				}
			}
			if _, err := tx.Exec(ctx, `UPDATE schedules SET next_run_at = $2, enabled = $2::timestamptz IS NOT NULL, note = $3,
				last_run_at = CASE WHEN $4 THEN now() ELSE last_run_at END, updated_at = now() WHERE id = $1`, sched.ID, f.Next, f.Note, f.Task != nil); err != nil {
				return err
			}
		}
		n = len(due)
		return nil
	})
	return n, err
}
