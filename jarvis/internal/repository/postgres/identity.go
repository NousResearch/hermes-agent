package postgres

import (
	"context"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
)

const userColumns = `u.id, u.name, u.permissions, u.preferences, u.created_at`

func scanUser(row pgx.CollectableRow) (identity.User, error) {
	var u identity.User
	err := row.Scan(&u.ID, &u.Name, &u.Permissions, &u.Preferences, &u.CreatedAt)
	return u, err
}

// CreateUser implements identity.Store.
func (s *Store) CreateUser(ctx context.Context, u identity.User) (identity.User, error) {
	if u.Permissions == nil {
		u.Permissions = []string{}
	}
	return one(ctx, s.pool, "user", scanUser,
		`INSERT INTO users AS u (id, name, permissions) VALUES ($1, $2, $3) RETURNING `+userColumns, u.ID, u.Name, u.Permissions)
}

// User returns one user.
func (s *Store) User(ctx context.Context, id uuid.UUID) (identity.User, error) {
	return one(ctx, s.pool, "user", scanUser, `SELECT `+userColumns+` FROM users u WHERE u.id = $1`, id)
}

// Users lists every user. Only the administrative CLI uses it.
func (s *Store) Users(ctx context.Context) ([]identity.User, error) {
	return many(ctx, s.pool, "users", scanUser, `SELECT `+userColumns+` FROM users u ORDER BY u.created_at`)
}

// SetUserPermissions replaces the tool permissions of a user.
func (s *Store) SetUserPermissions(ctx context.Context, id uuid.UUID, permissions []string) error {
	tag, err := s.pool.Exec(ctx, `UPDATE users SET permissions = $2 WHERE id = $1`, id, permissions)
	return mustAffect(tag, err, apperr.NotFoundf("user not found"))
}

// SetPreferences replaces the preferences of a user.
func (s *Store) SetPreferences(ctx context.Context, id uuid.UUID, prefs map[string]string) error {
	tag, err := s.pool.Exec(ctx, `UPDATE users SET preferences = $2 WHERE id = $1`, id, prefs)
	return mustAffect(tag, err, apperr.NotFoundf("user not found"))
}

// CreateToken implements identity.Store.
func (s *Store) CreateToken(ctx context.Context, t identity.Token, hash []byte) (identity.Token, error) {
	err := s.pool.QueryRow(ctx, `INSERT INTO api_tokens (id, user_id, name, token_hash, scopes, expires_at)
		VALUES ($1, $2, $3, $4, $5, $6) RETURNING created_at`,
		t.ID, t.UserID, t.Name, hash, scopeStrings(t.Scopes), t.ExpiresAt).Scan(&t.CreatedAt)
	return t, translate(err)
}

// CallerByTokenHash implements identity.Store. It records the last use at most once a minute.
func (s *Store) CallerByTokenHash(ctx context.Context, hash []byte) (identity.Caller, error) {
	return one(ctx, s.pool, "token", func(row pgx.CollectableRow) (identity.Caller, error) {
		var c identity.Caller
		var scopes []string
		err := row.Scan(&c.User.ID, &c.User.Name, &c.User.Permissions, &c.User.Preferences, &c.User.CreatedAt,
			&c.Token.ID, &c.Token.Name, &scopes, &c.Token.CreatedAt, &c.Token.ExpiresAt, &c.Token.LastUsedAt)
		c.Token.UserID = c.User.ID
		for _, sc := range scopes {
			c.Token.Scopes = append(c.Token.Scopes, identity.Scope(sc))
		}
		return c, err
	}, `WITH hit AS (
			SELECT * FROM api_tokens WHERE token_hash = $1 AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > now())
		), touch AS (
			UPDATE api_tokens a SET last_used_at = now() FROM hit
			WHERE a.id = hit.id AND (hit.last_used_at IS NULL OR hit.last_used_at < now() - interval '1 minute')
		)
		SELECT `+userColumns+`, t.id, t.name, t.scopes, t.created_at, t.expires_at, t.last_used_at
		FROM hit t JOIN users u ON u.id = t.user_id`, hash)
}

// RevokeToken disables a token.
func (s *Store) RevokeToken(ctx context.Context, id uuid.UUID) error {
	tag, err := s.pool.Exec(ctx, `UPDATE api_tokens SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL`, id)
	return mustAffect(tag, err, apperr.NotFoundf("token not found"))
}

func scopeStrings(in []identity.Scope) []string {
	out := make([]string, len(in))
	for i, s := range in {
		out[i] = string(s)
	}
	return out
}

// AuditLog lists what happened on behalf of a user, newest first. before pages by ID; zero starts at
// the end.
func (s *Store) AuditLog(ctx context.Context, user uuid.UUID, before int64, limit int) ([]permissions.AuditEntry, error) {
	return many(ctx, s.pool, "audit log", pgx.RowToStructByPos[permissions.AuditEntry], `SELECT id, actor, action, target, detail, created_at FROM audit_log
		WHERE user_id = $1 AND ($2 = 0 OR id < $2) ORDER BY id DESC LIMIT $3`, user, before, limit)
}

// Audit appends to the audit log. A nil user means the system itself.
func (s *Store) Audit(ctx context.Context, user uuid.UUID, actor, action, target string, detail any) error {
	return audit(ctx, s.pool, user, actor, action, target, detail)
}

func audit(ctx context.Context, q querier, user uuid.UUID, actor, action, target string, detail any) error {
	if detail == nil {
		detail = struct{}{}
	}
	var uid *uuid.UUID
	if user != uuid.Nil {
		uid = &user
	}
	_, err := q.Exec(ctx, `INSERT INTO audit_log (user_id, actor, action, target, detail) VALUES ($1, $2, $3, $4, $5)`,
		uid, actor, action, target, detail)
	return translate(err)
}

// EmergencyStop reports whether new work is paused.
func (s *Store) EmergencyStop(ctx context.Context) (bool, error) {
	var on bool
	err := s.pool.QueryRow(ctx, `SELECT coalesce((SELECT enabled FROM control_flags WHERE name = 'emergency_stop'), false)`).Scan(&on)
	return on, err
}

// SetEmergencyStop pauses or releases new work in every process.
func (s *Store) SetEmergencyStop(ctx context.Context, by uuid.UUID, on bool, reason string) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `INSERT INTO control_flags (name, enabled, reason) VALUES ('emergency_stop', $1, $2)
			ON CONFLICT (name) DO UPDATE SET enabled = excluded.enabled, reason = excluded.reason, updated_at = now()`, on, reason); err != nil {
			return err
		}
		return audit(ctx, tx, by, "user", "emergency_stop", "", map[string]any{"enabled": on, "reason": reason})
	})
}
