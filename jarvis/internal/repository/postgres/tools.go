package postgres

import (
	"context"
	"errors"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

const executionColumns = `e.id, e.run_id, e.user_id, e.tool_call_id, e.tool_id, e.arguments, e.args_digest, e.status, e.result, e.error_kind, e.created_at, e.started_at, e.finished_at`

func scanExecution(row pgx.CollectableRow) (tools.Execution, error) {
	var e tools.Execution
	err := row.Scan(&e.ID, &e.RunID, &e.UserID, &e.CallID, &e.ToolID, &e.Args, &e.ArgsDigest, &e.Status, &e.Result, &e.ErrorKind, &e.CreatedAt, &e.StartedAt, &e.FinishedAt)
	return e, err
}

// Execution implements tools.ExecutionStore.
func (s *Store) Execution(ctx context.Context, run uuid.UUID, callID string) (tools.Execution, error) {
	return one(ctx, s.pool, "tool execution", scanExecution, `SELECT `+executionColumns+` FROM tool_executions e WHERE e.run_id = $1 AND e.tool_call_id = $2`, run, callID)
}

// Executions lists the calls of a run in the order they were recorded.
func (s *Store) Executions(ctx context.Context, run uuid.UUID) ([]tools.Execution, error) {
	return many(ctx, s.pool, "tool executions", scanExecution, `SELECT `+executionColumns+` FROM tool_executions e WHERE e.run_id = $1 ORDER BY e.created_at, e.id`, run)
}

// UserExecutions lists the calls of a run to its owner.
func (s *Store) UserExecutions(ctx context.Context, user, run uuid.UUID) ([]tools.Execution, error) {
	return many(ctx, s.pool, "tool executions", scanExecution, `SELECT `+executionColumns+` FROM tool_executions e WHERE e.run_id = $1 AND e.user_id = $2 ORDER BY e.created_at, e.id`, run, user)
}

// CreateExecution implements tools.ExecutionStore.
func (s *Store) CreateExecution(ctx context.Context, l conversation.Lease, e tools.Execution) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error { return insertExecution(ctx, tx, e) })
}

func insertExecution(ctx context.Context, tx pgx.Tx, e tools.Execution) error {
	_, err := tx.Exec(ctx, `INSERT INTO tool_executions (id, run_id, user_id, tool_call_id, tool_id, arguments, args_digest, status, started_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, CASE WHEN $8 = 'running' THEN now() END)`,
		e.ID, e.RunID, e.UserID, e.CallID, e.ToolID, jsonText(e.Args), e.ArgsDigest, e.Status)
	return translate(err)
}

// StartExecution implements tools.ExecutionStore.
func (s *Store) StartExecution(ctx context.Context, l conversation.Lease, id uuid.UUID) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE tool_executions SET status = 'running', started_at = now() WHERE id = $1 AND status = 'waiting_approval'`, id)
		return mustAffect(tag, err, apperr.Conflictf("the execution already started"))
	})
}

// FinishExecution implements tools.ExecutionStore.
func (s *Store) FinishExecution(ctx context.Context, l conversation.Lease, e tools.Execution) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE tool_executions SET status = $2, result = $3, full_output = $4, error_kind = $5, finished_at = now()
			WHERE id = $1 AND finished_at IS NULL`, e.ID, e.Status, e.Result, e.FullOutput, e.ErrorKind)
		return mustAffect(tag, err, apperr.Conflictf("the execution already finished"))
	})
}

// FullOutput returns the complete output of a call to a run of the same session.
func (s *Store) FullOutput(ctx context.Context, user, session uuid.UUID, callID string) (string, error) {
	return one(ctx, s.pool, "tool output", pgx.RowTo[string], `SELECT coalesce(e.full_output, e.result) FROM tool_executions e JOIN runs r ON r.id = e.run_id
		WHERE e.user_id = $1 AND r.session_id = $2 AND e.tool_call_id = $3 AND e.finished_at IS NOT NULL ORDER BY e.created_at DESC LIMIT 1`, user, session, callID)
}

const approvalColumns = `a.id, a.execution_id, a.run_id, a.user_id, a.tool_id, a.arguments, a.args_digest, a.reason, a.status, a.note, a.created_at, a.expires_at, a.decided_at`

func scanApproval(row pgx.CollectableRow) (permissions.Approval, error) {
	var a permissions.Approval
	err := row.Scan(&a.ID, &a.ExecutionID, &a.RunID, &a.UserID, &a.ToolID, &a.Arguments, &a.ArgsDigest, &a.Reason, &a.Status, &a.Note, &a.CreatedAt, &a.ExpiresAt, &a.DecidedAt)
	return a, err
}

// RequestApproval implements tools.ExecutionStore.
func (s *Store) RequestApproval(ctx context.Context, l conversation.Lease, e tools.Execution, a permissions.Approval) error {
	return s.fenced(ctx, l, func(tx pgx.Tx) error {
		if err := insertExecution(ctx, tx, e); err != nil {
			return err
		}
		_, err := tx.Exec(ctx, `INSERT INTO approvals (id, execution_id, run_id, user_id, tool_id, arguments, args_digest, reason, expires_at)
			VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)`, a.ID, a.ExecutionID, a.RunID, a.UserID, a.ToolID, jsonText(a.Arguments), a.ArgsDigest, a.Reason, a.ExpiresAt)
		return translate(err)
	})
}

// ApprovalFor implements tools.ExecutionStore.
func (s *Store) ApprovalFor(ctx context.Context, execution uuid.UUID) (permissions.Approval, error) {
	return one(ctx, s.pool, "approval", scanApproval, `SELECT `+approvalColumns+` FROM approvals a WHERE a.execution_id = $1`, execution)
}

// Approvals implements permissions.Store.
func (s *Store) Approvals(ctx context.Context, user uuid.UUID, status permissions.ApprovalStatus) ([]permissions.Approval, error) {
	return many(ctx, s.pool, "approvals", scanApproval, `SELECT `+approvalColumns+` FROM approvals a
		WHERE a.user_id = $1 AND ($2 = '' OR a.status = $2) ORDER BY a.created_at DESC LIMIT 100`, user, string(status))
}

// DecideApproval implements permissions.Store.
func (s *Store) DecideApproval(ctx context.Context, user, id uuid.UUID, status permissions.ApprovalStatus, note string) (permissions.Approval, error) {
	var a permissions.Approval
	err := s.tx(ctx, func(tx pgx.Tx) error {
		var err error
		a, err = one(ctx, tx, "approval", scanApproval, `UPDATE approvals a SET status = $3, note = $4, decided_at = now()
			WHERE a.id = $1 AND a.user_id = $2 AND a.status = 'pending' AND a.expires_at > now() RETURNING `+approvalColumns, id, user, status, note)
		if errors.Is(err, apperr.ErrNotFound) {
			if _, err := one(ctx, tx, "approval", scanApproval, `SELECT `+approvalColumns+` FROM approvals a WHERE a.id = $1 AND a.user_id = $2`, id, user); err != nil {
				return err
			}
			return apperr.Conflictf("the approval was already decided or has expired")
		}
		if err != nil {
			return err
		}
		if err := wakeRun(ctx, tx, a.RunID); err != nil {
			return err
		}
		return audit(ctx, tx, user, "user", "approval_"+string(status), a.ToolID, map[string]any{"approval": a.ID, "note": note})
	})
	return a, err
}

// wakeRun requeues a run once none of its approvals is pending.
func wakeRun(ctx context.Context, tx pgx.Tx, run uuid.UUID) error {
	_, err := tx.Exec(ctx, `UPDATE runs SET status = 'queued', available_at = now() WHERE id = $1 AND status = 'waiting_approval'
		AND NOT EXISTS (SELECT 1 FROM approvals WHERE run_id = $1 AND status = 'pending')`, run)
	return err
}

// ExpireApprovals settles overdue approvals and wakes their runs. It returns how many expired.
func (s *Store) ExpireApprovals(ctx context.Context) (int, error) {
	n := 0
	err := s.tx(ctx, func(tx pgx.Tx) error {
		runs, err := many(ctx, tx, "approvals", pgx.RowTo[uuid.UUID], `UPDATE approvals SET status = 'expired', decided_at = now()
			WHERE status = 'pending' AND expires_at <= now() RETURNING run_id`)
		if err != nil {
			return err
		}
		n = len(runs)
		for _, r := range runs {
			if err := wakeRun(ctx, tx, r); err != nil {
				return err
			}
		}
		return nil
	})
	return n, err
}

// Rule implements tools.ExecutionStore.
func (s *Store) Rule(ctx context.Context, user uuid.UUID, tool string) (permissions.Verdict, error) {
	var v string
	err := s.pool.QueryRow(ctx, `SELECT coalesce((SELECT verdict FROM tool_policies WHERE user_id = $1 AND tool_id = $2), '')`, user, tool).Scan(&v)
	return permissions.Verdict(v), err
}

// Rules implements permissions.Store.
func (s *Store) Rules(ctx context.Context, user uuid.UUID) ([]permissions.Rule, error) {
	return many(ctx, s.pool, "tool policies", func(row pgx.CollectableRow) (permissions.Rule, error) {
		var r permissions.Rule
		err := row.Scan(&r.ToolID, &r.Verdict)
		return r, err
	}, `SELECT tool_id, verdict FROM tool_policies WHERE user_id = $1 ORDER BY tool_id`, user)
}

// SetRule implements permissions.Store.
func (s *Store) SetRule(ctx context.Context, user uuid.UUID, r permissions.Rule) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `INSERT INTO tool_policies (user_id, tool_id, verdict) VALUES ($1, $2, $3)
			ON CONFLICT (user_id, tool_id) DO UPDATE SET verdict = excluded.verdict, updated_at = now()`, user, r.ToolID, r.Verdict); err != nil {
			return translate(err)
		}
		return audit(ctx, tx, user, "user", "tool_policy_set", r.ToolID, map[string]any{"verdict": r.Verdict})
	})
}

// DeleteRule implements permissions.Store.
func (s *Store) DeleteRule(ctx context.Context, user uuid.UUID, tool string) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `DELETE FROM tool_policies WHERE user_id = $1 AND tool_id = $2`, user, tool)
		if err := mustAffect(tag, err, apperr.NotFoundf("no policy for this tool")); err != nil {
			return err
		}
		return audit(ctx, tx, user, "user", "tool_policy_removed", tool, nil)
	})
}

// jsonText removes the escaped NUL, which is valid JSON and invalid jsonb.
func jsonText(raw []byte) string { return replaceNUL(string(raw)) }
