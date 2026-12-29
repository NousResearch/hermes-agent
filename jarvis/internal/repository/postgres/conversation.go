package postgres

import (
	"context"
	"encoding/json"
	"errors"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

const sessionColumns = `s.id, s.user_id, s.kind, s.title, s.system_prompt, s.tools, s.permissions, s.attended, s.depth, s.created_at, s.updated_at`

func scanSession(row pgx.CollectableRow) (conversation.Session, error) {
	var s conversation.Session
	err := row.Scan(&s.ID, &s.UserID, &s.Kind, &s.Title, &s.SystemPrompt, &s.Tools, &s.Permissions, &s.Attended, &s.Depth, &s.CreatedAt, &s.UpdatedAt)
	return s, err
}

// CreateSession stores a new session.
func (s *Store) CreateSession(ctx context.Context, n conversation.Session) (conversation.Session, error) {
	return createSession(ctx, s.pool, n)
}

func createSession(ctx context.Context, q querier, n conversation.Session) (conversation.Session, error) {
	return one(ctx, q, "session", scanSession, `INSERT INTO sessions AS s (id, user_id, kind, title, system_prompt, tools, permissions, attended, depth)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING `+sessionColumns,
		n.ID, n.UserID, n.Kind, n.Title, n.SystemPrompt, n.Tools, n.Permissions, n.Attended, n.Depth)
}

// Session returns a session by ID. The engine uses it; API operations use UserSession.
func (s *Store) Session(ctx context.Context, id uuid.UUID) (conversation.Session, error) {
	return one(ctx, s.pool, "session", scanSession, `SELECT `+sessionColumns+` FROM sessions s WHERE s.id = $1`, id)
}

// UserSession returns a session only to its owner.
func (s *Store) UserSession(ctx context.Context, user, id uuid.UUID) (conversation.Session, error) {
	return one(ctx, s.pool, "session", scanSession,
		`SELECT `+sessionColumns+` FROM sessions s WHERE s.id = $1 AND s.user_id = $2 AND s.archived_at IS NULL`, id, user)
}

// Sessions lists the user's own conversations, the most recent first.
func (s *Store) Sessions(ctx context.Context, user uuid.UUID, kind conversation.SessionKind, limit int) ([]conversation.Session, error) {
	return many(ctx, s.pool, "sessions", scanSession, `SELECT `+sessionColumns+` FROM sessions s
		WHERE s.user_id = $1 AND s.kind = $2 AND s.archived_at IS NULL ORDER BY s.updated_at DESC LIMIT $3`, user, kind, limit)
}

// ArchiveSession hides a session. An active run must end first.
func (s *Store) ArchiveSession(ctx context.Context, user, id uuid.UUID) error {
	if _, err := s.UserSession(ctx, user, id); err != nil {
		return err
	}
	tag, err := s.pool.Exec(ctx, `UPDATE sessions SET archived_at = now() WHERE id = $1 AND NOT EXISTS (
		SELECT 1 FROM runs WHERE session_id = $1 AND status IN ('queued', 'running', 'waiting_approval'))`, id)
	return mustAffect(tag, err, apperr.Conflictf("the session has a run in progress"))
}

const messageColumns = `m.id, m.session_id, coalesce(m.run_id, '00000000-0000-0000-0000-000000000000'), m.seq, m.role, m.kind, m.content, m.context, m.reasoning, m.tool_calls, m.tool_call_id, m.tool_name, m.compacted, m.created_at`

func scanMessage(row pgx.CollectableRow) (conversation.Message, error) {
	var m conversation.Message
	err := row.Scan(&m.ID, &m.SessionID, &m.RunID, &m.Seq, &m.Role, &m.Kind, &m.Content, &m.Context, &m.Reasoning, &m.ToolCalls, &m.ToolCallID, &m.ToolName, &m.Compacted, &m.CreatedAt)
	return m, err
}

// ActiveMessages returns what the model sees of a session, in order.
func (s *Store) ActiveMessages(ctx context.Context, session uuid.UUID) ([]conversation.Message, error) {
	return many(ctx, s.pool, "messages", scanMessage, `SELECT `+messageColumns+` FROM messages m
		WHERE m.session_id = $1 AND NOT m.compacted ORDER BY m.seq`, session)
}

// History returns what was said in a session, including what compaction took out of the context.
func (s *Store) History(ctx context.Context, user, session uuid.UUID, after int64, limit int) ([]conversation.Message, error) {
	return many(ctx, s.pool, "messages", scanMessage, `SELECT `+messageColumns+` FROM messages m JOIN sessions s ON s.id = m.session_id
		WHERE m.session_id = $1 AND s.user_id = $2 AND m.kind NOT IN ('summary', 'pruned', 'notice') AND m.id > $3 ORDER BY m.id LIMIT $4`, session, user, after, limit)
}

func insertMessage(ctx context.Context, q querier, m conversation.Message) (conversation.Message, error) {
	if m.Kind == "" {
		m.Kind = conversation.KindMessage
	}
	var calls any
	if len(m.ToolCalls) > 0 {
		calls = m.ToolCalls
	}
	var run *uuid.UUID
	if m.RunID != uuid.Nil {
		run = &m.RunID
	}
	// A zero Seq appends; a compaction names the place it fills.
	return one(ctx, q, "message", scanMessage, `INSERT INTO messages AS m (session_id, run_id, seq, role, kind, content, context, reasoning, tool_calls, tool_call_id, tool_name)
		VALUES ($1, $2, CASE WHEN $3::int > 0 THEN $3::int ELSE (SELECT coalesce(max(seq), 0) + 1 FROM messages WHERE session_id = $1) END,
			$4, $5, $6, $7, $8, $9, $10, $11) RETURNING `+messageColumns,
		m.SessionID, run, m.Seq, m.Role, m.Kind, clean(m.Content), m.Context, clean(m.Reasoning), calls, m.ToolCallID, m.ToolName)
}

const runColumns = `r.id, r.session_id, r.user_id, r.parent_run_id, r.status, r.stop_reason, r.error, r.iterations, r.max_iterations, r.input_tokens, r.output_tokens, r.token_budget, r.active_ms, r.attempts, r.cancel_requested, r.created_at, r.started_at, r.finished_at, r.lease_token`

func scanRun(row pgx.CollectableRow) (conversation.Run, error) {
	var r conversation.Run
	var ms int64
	err := row.Scan(&r.ID, &r.SessionID, &r.UserID, &r.ParentID, &r.Status, &r.StopReason, &r.Error, &r.Iterations, &r.MaxIterations, &r.InputTokens, &r.OutputTokens,
		&r.TokenBudget, &ms, &r.Attempts, &r.CancelRequested, &r.CreatedAt, &r.StartedAt, &r.FinishedAt, &r.LeaseToken)
	r.Active = time.Duration(ms) * time.Millisecond
	return r, err
}

// CreateRun stores the message and the run in one transaction. With an idempotency key already used
// by the user it returns the existing run and created=false.
func (s *Store) CreateRun(ctx context.Context, n conversation.NewRun) (run conversation.Run, created bool, err error) {
	err = s.tx(ctx, func(tx pgx.Tx) error {
		run, created, err = createRun(ctx, tx, n)
		return err
	})
	if err != nil && violates(err, "runs_one_active_per_session") {
		return run, false, apperr.Conflictf("the session already has a run in progress; steer or cancel it, or wait")
	}
	return run, created, err
}

func createRun(ctx context.Context, tx pgx.Tx, n conversation.NewRun) (conversation.Run, bool, error) {
	if n.IdempotencyKey != "" {
		// Serialises concurrent requests with the same key before either looks for the run.
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1, 0))`, n.UserID.String()+n.IdempotencyKey); err != nil {
			return conversation.Run{}, false, err
		}
		prev, err := one(ctx, tx, "run", scanRun, `SELECT `+runColumns+` FROM runs r WHERE r.user_id = $1 AND r.idempotency_key = $2`, n.UserID, n.IdempotencyKey)
		if !errors.Is(err, apperr.ErrNotFound) {
			return prev, false, err
		}
	}
	if n.Session != nil {
		if _, err := createSession(ctx, tx, *n.Session); err != nil {
			return conversation.Run{}, false, err
		}
	}
	var key *string
	if n.IdempotencyKey != "" {
		key = &n.IdempotencyKey
	}
	run, err := one(ctx, tx, "run", scanRun, `INSERT INTO runs AS r (id, session_id, user_id, parent_run_id, status, idempotency_key, max_iterations, token_budget, available_at)
		VALUES ($1, $2, $3, $4, 'queued', $5, $6, $7, now() + $8::bigint * interval '1 millisecond') RETURNING `+runColumns,
		n.ID, n.SessionID, n.UserID, n.ParentID, key, n.MaxIterations, n.TokenBudget, n.Delay.Milliseconds())
	if err != nil {
		return run, false, err
	}
	if _, err := insertMessage(ctx, tx, conversation.Message{SessionID: n.SessionID, RunID: n.ID, Role: llm.RoleUser, Content: n.Message}); err != nil {
		return run, false, err
	}
	_, err = tx.Exec(ctx, `UPDATE sessions SET updated_at = now(), title = CASE WHEN title = '' THEN $2 ELSE title END WHERE id = $1`, n.SessionID, title(n.Message))
	return run, true, err
}

func title(message string) string {
	r := []rune(message)
	for i, c := range r {
		if c == '\n' || i == 80 {
			return string(r[:i])
		}
	}
	return message
}

// Run returns a run by ID.
func (s *Store) Run(ctx context.Context, id uuid.UUID) (conversation.Run, error) {
	return one(ctx, s.pool, "run", scanRun, `SELECT `+runColumns+` FROM runs r WHERE r.id = $1`, id)
}

// UserRun returns a run only to its owner.
func (s *Store) UserRun(ctx context.Context, user, id uuid.UUID) (conversation.Run, error) {
	return one(ctx, s.pool, "run", scanRun, `SELECT `+runColumns+` FROM runs r WHERE r.id = $1 AND r.user_id = $2`, id, user)
}

// SessionRuns lists the runs of a session, the most recent first.
func (s *Store) SessionRuns(ctx context.Context, user, session uuid.UUID, limit int) ([]conversation.Run, error) {
	return many(ctx, s.pool, "runs", scanRun, `SELECT `+runColumns+` FROM runs r WHERE r.session_id = $1 AND r.user_id = $2 ORDER BY r.created_at DESC LIMIT $3`, session, user, limit)
}

const takeRun = `UPDATE runs r SET status = 'running', lease_token = r.lease_token + 1, lease_owner = $1, lease_until = now() + $2::bigint * interval '1 millisecond',
	attempts = r.attempts + 1, started_at = coalesce(r.started_at, now()) `

// AcquireRun takes ownership of a run that is queued or whose owner died. It returns
// apperr.ErrConflict when the run belongs to a live process, waits for approval or is finished, or
// when the emergency stop is on.
func (s *Store) AcquireRun(ctx context.Context, id uuid.UUID, owner string, lease time.Duration) (conversation.Run, error) {
	run, err := one(ctx, s.pool, "run", scanRun, takeRun+`WHERE r.id = $3 AND (r.status = 'queued' OR (r.status = 'running' AND r.lease_until < now())) AND NOT `+stopped+` RETURNING `+runColumns,
		owner, lease.Milliseconds(), id)
	if errors.Is(err, apperr.ErrNotFound) {
		if _, err := s.Run(ctx, id); err != nil {
			return run, err
		}
		return run, apperr.Conflictf("the run cannot start now")
	}
	return run, err
}

// ClaimRun takes the next run that is waiting for a process, or returns apperr.ErrNotFound. It
// claims nothing during an emergency stop.
func (s *Store) ClaimRun(ctx context.Context, owner string, lease time.Duration) (conversation.Run, error) {
	return one(ctx, s.pool, "run", scanRun, takeRun+`WHERE r.id = (
			SELECT id FROM runs WHERE available_at <= now() AND (status = 'queued' OR (status = 'running' AND lease_until < now()))
				AND NOT `+stopped+`
			ORDER BY available_at FOR UPDATE SKIP LOCKED LIMIT 1)
		RETURNING `+runColumns, owner, lease.Milliseconds())
}

// RenewRun extends the lease and reports what happened to the run meanwhile.
func (s *Store) RenewRun(ctx context.Context, l conversation.Lease, lease time.Duration) (conversation.Signal, error) {
	var cancel, pause bool
	err := s.pool.QueryRow(ctx, `UPDATE runs SET lease_until = now() + $3::bigint * interval '1 millisecond'
		WHERE id = $1 AND lease_token = $2 AND status = 'running' RETURNING cancel_requested, `+stopped, l.RunID, l.Token, lease.Milliseconds()).Scan(&cancel, &pause)
	switch {
	case errors.Is(err, pgx.ErrNoRows):
		return conversation.SignalNone, apperr.ErrLeaseLost
	case err != nil:
		return conversation.SignalNone, err
	case cancel:
		return conversation.SignalCancel, nil
	case pause:
		return conversation.SignalPause, nil
	default:
		return conversation.SignalNone, nil
	}
}

// stopped is true during an emergency stop.
const stopped = `EXISTS (SELECT 1 FROM control_flags WHERE name = 'emergency_stop' AND enabled)`

// FinalAnswer returns the last thing the agent said in a run, or "".
func (s *Store) FinalAnswer(ctx context.Context, run uuid.UUID) (string, error) {
	var text string
	err := s.pool.QueryRow(ctx, `SELECT content FROM messages WHERE run_id = $1 AND role = 'assistant' ORDER BY id DESC LIMIT 1`, run).Scan(&text)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", nil
	}
	return text, err
}

// ChildTokens adds up what the subagents of a run used, at any depth.
func (s *Store) ChildTokens(ctx context.Context, run uuid.UUID) (int64, error) {
	var n int64
	err := s.pool.QueryRow(ctx, `WITH RECURSIVE tree AS (
			SELECT id, input_tokens + output_tokens AS used FROM runs WHERE parent_run_id = $1
			UNION ALL SELECT r.id, r.input_tokens + r.output_tokens FROM runs r JOIN tree t ON r.parent_run_id = t.id)
		SELECT coalesce(sum(used), 0) FROM tree`, run).Scan(&n)
	return n, err
}

// fenced runs f in a transaction that holds the run and fails if the lease has moved on.
func (s *Store) fenced(ctx context.Context, l conversation.Lease, f func(pgx.Tx) error) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		var one int
		err := tx.QueryRow(ctx, `SELECT 1 FROM runs WHERE id = $1 AND lease_token = $2 AND status = 'running' FOR NO KEY UPDATE`, l.RunID, l.Token).Scan(&one)
		if errors.Is(err, pgx.ErrNoRows) {
			return apperr.ErrLeaseLost
		}
		if err != nil {
			return err
		}
		return f(tx)
	})
}

// AppendMessages adds messages to the end of the transcript.
func (s *Store) AppendMessages(ctx context.Context, l conversation.Lease, msgs []conversation.Message) ([]conversation.Message, error) {
	out := make([]conversation.Message, 0, len(msgs))
	err := s.fenced(ctx, l, func(tx pgx.Tx) error {
		for _, m := range msgs {
			saved, err := insertMessage(ctx, tx, m)
			if err != nil {
				return err
			}
			out = append(out, saved)
		}
		return nil
	})
	return out, err
}

// SaveProgress stores the counters after an inference together with the messages it produced.
// Progress also clears the count of attempts.
func (s *Store) SaveProgress(ctx context.Context, l conversation.Lease, p conversation.Progress) ([]conversation.Message, error) {
	var out []conversation.Message
	err := s.fenced(ctx, l, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `UPDATE runs SET iterations = $2, input_tokens = $3, output_tokens = $4, active_ms = $5, attempts = 0 WHERE id = $1`,
			l.RunID, p.Iterations, p.InputTokens, p.OutputTokens, p.Active.Milliseconds()); err != nil {
			return err
		}
		for _, m := range p.Messages {
			saved, err := insertMessage(ctx, tx, m)
			if err != nil {
				return err
			}
			out = append(out, saved)
		}
		return nil
	})
	return out, err
}

// SetMessageContext attaches recalled memories to a user message.
func (s *Store) SetMessageContext(ctx context.Context, l conversation.Lease, id int64, text string) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error {
		_, err := tx.Exec(ctx, `UPDATE messages SET context = $2 WHERE id = $1`, id, text)
		return err
	})
}

// TakeInputs moves the messages the user sent during the run into the transcript.
func (s *Store) TakeInputs(ctx context.Context, l conversation.Lease) ([]conversation.Message, error) {
	var out []conversation.Message
	err := s.fenced(ctx, l, func(tx pgx.Tx) error {
		inputs, err := many(ctx, tx, "inputs", pgx.RowTo[string], `WITH taken AS (
			UPDATE run_inputs SET applied_at = now() WHERE run_id = $1 AND applied_at IS NULL RETURNING id, content)
			SELECT content FROM taken ORDER BY id`, l.RunID)
		if err != nil || len(inputs) == 0 {
			return err
		}
		var session uuid.UUID
		if err := tx.QueryRow(ctx, `SELECT session_id FROM runs WHERE id = $1`, l.RunID).Scan(&session); err != nil {
			return err
		}
		for _, text := range inputs {
			m, err := insertMessage(ctx, tx, conversation.Message{SessionID: session, RunID: l.RunID, Role: llm.RoleUser, Kind: conversation.KindSteer, Content: text})
			if err != nil {
				return err
			}
			out = append(out, m)
		}
		return nil
	})
	return out, err
}

// Compact replaces messages with shorter ones and updates the session prompt, all or nothing. The
// replaced messages stay in the history.
func (s *Store) Compact(ctx context.Context, l conversation.Lease, c conversation.Compaction) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE messages SET compacted = true WHERE id = ANY($1) AND session_id = $2 AND NOT compacted`, c.Remove, c.SessionID)
		if err != nil {
			return err
		}
		if int(tag.RowsAffected()) != len(c.Remove) {
			return apperr.Conflictf("the transcript changed during compaction")
		}
		for _, m := range c.Insert {
			if _, err := insertMessage(ctx, tx, m); err != nil {
				return err
			}
		}
		if c.SystemPrompt != "" {
			_, err = tx.Exec(ctx, `UPDATE sessions SET system_prompt = $2 WHERE id = $1`, c.SessionID, c.SystemPrompt)
		}
		return err
	})
}

// EndPass releases the run into its next state: finished, waiting or back to the queue. It returns
// the stored run.
func (s *Store) EndPass(ctx context.Context, l conversation.Lease, e conversation.PassEnd) (conversation.Run, error) {
	var run conversation.Run
	err := s.fenced(ctx, l, func(tx pgx.Tx) error {
		status, err := nextStatus(ctx, tx, l.RunID, e.Status)
		if err != nil {
			return err
		}
		run, err = one(ctx, tx, "run", scanRun, `UPDATE runs r SET status = $2, stop_reason = $3, error = $4, active_ms = $5, lease_until = NULL, available_at = now(),
			attempts = CASE WHEN $6 THEN greatest(r.attempts - 1, 0) ELSE r.attempts END,
			finished_at = CASE WHEN $2 IN ('succeeded', 'failed', 'cancelled') THEN now() END
			WHERE r.id = $1 RETURNING `+runColumns, l.RunID, status, e.StopReason, clean(e.Error), e.Active.Milliseconds(), e.Voluntary)
		if err != nil {
			return err
		}
		if err := appendEvent(ctx, tx, l.RunID, "run_status", map[string]any{"status": run.Status, "stop_reason": run.StopReason, "error": run.Error}); err != nil {
			return err
		}
		if !status.Final() {
			return nil
		}
		if err := closeRun(ctx, tx, l.RunID); err != nil {
			return err
		}
		_, err = tx.Exec(ctx, `UPDATE sessions SET updated_at = now() WHERE id = $1`, run.SessionID)
		return err
	})
	return run, err
}

// nextStatus corrects a pass end that something overtook: an approval decided, or a message sent,
// while the engine was already leaving. Without this nobody would wake the run.
func nextStatus(ctx context.Context, tx pgx.Tx, run uuid.UUID, want conversation.RunStatus) (conversation.RunStatus, error) {
	var requeue bool
	var err error
	switch want {
	case conversation.RunWaitingApproval:
		err = tx.QueryRow(ctx, `SELECT NOT EXISTS (SELECT 1 FROM approvals WHERE run_id = $1 AND status = 'pending')`, run).Scan(&requeue)
	case conversation.RunSucceeded:
		err = tx.QueryRow(ctx, `SELECT EXISTS (SELECT 1 FROM run_inputs WHERE run_id = $1 AND applied_at IS NULL)`, run).Scan(&requeue)
	case conversation.RunQueued, conversation.RunRunning, conversation.RunFailed, conversation.RunCancelled:
	}
	if requeue {
		return conversation.RunQueued, err
	}
	return want, err
}

// closeRun settles what a finished run leaves behind, including its subagents.
func closeRun(ctx context.Context, tx pgx.Tx, run uuid.UUID) error {
	for _, sql := range []string{
		`UPDATE approvals SET status = 'expired', decided_at = now() WHERE run_id = $1 AND status = 'pending'`,
		`UPDATE tool_executions SET status = CASE WHEN status = 'running' THEN 'unknown' ELSE 'denied' END, finished_at = now(), error_kind = 'cancelled'
			WHERE run_id = $1 AND finished_at IS NULL`,
		`UPDATE runs SET cancel_requested = true WHERE parent_run_id = $1 AND status IN ('queued', 'running', 'waiting_approval')`,
	} {
		if _, err := tx.Exec(ctx, sql, run); err != nil {
			return err
		}
	}
	return nil
}

// CancelRun stops a run. A running one stops at its next heartbeat; the others stop now.
func (s *Store) CancelRun(ctx context.Context, user, id uuid.UUID) (conversation.Run, error) {
	var run conversation.Run
	err := s.tx(ctx, func(tx pgx.Tx) error {
		var err error
		run, err = one(ctx, tx, "run", scanRun, `SELECT `+runColumns+` FROM runs r WHERE r.id = $1 AND r.user_id = $2 FOR UPDATE`, id, user)
		if err != nil {
			return err
		}
		if run.Status.Final() {
			return apperr.Conflictf("the run already ended as %s", run.Status)
		}
		idle := run.Status != conversation.RunRunning
		run, err = one(ctx, tx, "run", scanRun, `UPDATE runs r SET cancel_requested = true,
			status = CASE WHEN $2 THEN 'cancelled' ELSE r.status END, stop_reason = CASE WHEN $2 THEN 'cancelled' ELSE r.stop_reason END,
			finished_at = CASE WHEN $2 THEN now() END WHERE r.id = $1 RETURNING `+runColumns, id, idle)
		if err != nil || !idle {
			return err
		}
		if err := closeRun(ctx, tx, id); err != nil {
			return err
		}
		return appendEvent(ctx, tx, id, "run_status", map[string]any{"status": run.Status, "stop_reason": run.StopReason})
	})
	return run, err
}

// AddInput queues a user message for a run in progress.
func (s *Store) AddInput(ctx context.Context, user, run uuid.UUID, text string) error {
	if _, err := s.UserRun(ctx, user, run); err != nil {
		return err
	}
	tag, err := s.pool.Exec(ctx, `INSERT INTO run_inputs (run_id, content)
		SELECT id, $2 FROM runs WHERE id = $1 AND status IN ('queued', 'running', 'waiting_approval')`, run, text)
	return mustAffect(tag, err, apperr.Conflictf("the run already ended; send a new message instead"))
}

// AppendEvent stores a durable event of a run.
func (s *Store) AppendEvent(ctx context.Context, run uuid.UUID, kind string, data any) error {
	return s.tx(ctx, func(tx pgx.Tx) error { return appendEvent(ctx, tx, run, kind, data) })
}

func appendEvent(ctx context.Context, tx pgx.Tx, run uuid.UUID, kind string, data any) error {
	// Parallel tools write events of the same run; the row lock keeps the sequence without gaps.
	if _, err := tx.Exec(ctx, `SELECT 1 FROM runs WHERE id = $1 FOR NO KEY UPDATE`, run); err != nil {
		return err
	}
	_, err := tx.Exec(ctx, `INSERT INTO run_events (run_id, seq, type, data)
		VALUES ($1, (SELECT coalesce(max(seq), 0) + 1 FROM run_events WHERE run_id = $1), $2, $3)`, run, kind, data)
	return translate(err)
}

// Events lists the durable events of a run after a sequence number.
func (s *Store) Events(ctx context.Context, run uuid.UUID, after int64, limit int) ([]conversation.Event, error) {
	return many(ctx, s.pool, "events", func(row pgx.CollectableRow) (conversation.Event, error) {
		var e conversation.Event
		var data json.RawMessage
		err := row.Scan(&e.Seq, &e.Type, &data, &e.CreatedAt)
		e.Data = data
		return e, err
	}, `SELECT seq, type, data, created_at FROM run_events WHERE run_id = $1 AND seq > $2 ORDER BY seq LIMIT $3`, run, after, limit)
}
