package postgres

import (
	"context"
	"errors"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

const gatewayCols = `g.id, g.user_id, g.name, g.version, g.last_seen_at, g.created_at`

func scanGateway(row pgx.CollectableRow) (devices.Gateway, error) {
	var g devices.Gateway
	err := row.Scan(&g.ID, &g.UserID, &g.Name, &g.Version, &g.LastSeenAt, &g.CreatedAt)
	return g, err
}

// CreateGateway implements devices.Store.
func (s *Store) CreateGateway(ctx context.Context, n devices.Gateway, hash []byte) (devices.Gateway, error) {
	var g devices.Gateway
	err := s.tx(ctx, func(tx pgx.Tx) (err error) {
		if g, err = one(ctx, tx, "gateway", scanGateway, `INSERT INTO gateways AS g (id, user_id, name, token_hash) VALUES ($1, $2, $3, $4) RETURNING `+gatewayCols, n.ID, n.UserID, clean(n.Name), hash); err != nil {
			return err
		}
		return audit(ctx, tx, n.UserID, "user", "gateway_created", g.ID.String(), map[string]any{"name": g.Name})
	})
	if err != nil && violates(err, "gateways_name") {
		return g, apperr.Conflictf("there is already a gateway named %q", n.Name)
	}
	return g, err
}

// Gateways implements devices.Store.
func (s *Store) Gateways(ctx context.Context, user uuid.UUID) ([]devices.Gateway, error) {
	return many(ctx, s.pool, "gateways", scanGateway, `SELECT `+gatewayCols+` FROM gateways g WHERE g.user_id = $1 AND g.revoked_at IS NULL ORDER BY g.name`, user)
}

// RevokeGateway implements devices.Store. Its devices go away with it.
func (s *Store) RevokeGateway(ctx context.Context, user, id uuid.UUID) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE gateways SET revoked_at = now() WHERE id = $1 AND user_id = $2 AND revoked_at IS NULL`, id, user)
		if err := mustAffect(tag, err, apperr.NotFoundf("gateway not found")); err != nil {
			return err
		}
		if _, err = tx.Exec(ctx, `DELETE FROM devices WHERE gateway_id = $1`, id); err != nil {
			return err
		}
		return audit(ctx, tx, user, "user", "gateway_revoked", id.String(), nil)
	})
}

// GatewayByTokenHash implements devices.Store.
func (s *Store) GatewayByTokenHash(ctx context.Context, hash []byte) (devices.Gateway, error) {
	return one(ctx, s.pool, "gateway", scanGateway, `SELECT `+gatewayCols+` FROM gateways g WHERE g.token_hash = $1 AND g.revoked_at IS NULL`, hash)
}

// Announce implements devices.Store.
func (s *Store) Announce(ctx context.Context, gateway uuid.UUID, a devices.Announcement) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		var user uuid.UUID
		var instance, boot string
		if err := tx.QueryRow(ctx, `SELECT user_id, instance_id, boot_id FROM gateways WHERE id = $1 FOR UPDATE`, gateway).Scan(&user, &instance, &boot); err != nil {
			return err
		}
		if instance != a.Instance {
			if err := settle(ctx, tx, gateway, boot != "" && a.Boot != "" && boot != a.Boot); err != nil {
				return err
			}
		}
		names := make([]string, len(a.Devices))
		for i, d := range a.Devices {
			names[i] = clean(d.Name)
			if _, err := tx.Exec(ctx, `INSERT INTO devices (id, user_id, gateway_id, name, kind, actions, is_host) VALUES ($1, $2, $3, $4, $5, $6, $7)
				ON CONFLICT (gateway_id, name) DO UPDATE SET kind = excluded.kind, actions = excluded.actions, is_host = excluded.is_host`,
				uuid.Must(uuid.NewV7()), user, gateway, names[i], d.Kind, d.Actions, d.Host); err != nil {
				return err
			}
		}
		if _, err := tx.Exec(ctx, `DELETE FROM devices WHERE gateway_id = $1 AND name <> ALL($2)`, gateway, names); err != nil {
			return err
		}
		_, err := tx.Exec(ctx, `UPDATE gateways SET instance_id = $2, boot_id = $3, version = $4, last_seen_at = now() WHERE id = $1`, gateway, clean(a.Instance), clean(a.Boot), clean(a.Version))
		return err
	})
}

// settle closes what the previous instance of a gateway had in hands.
func settle(ctx context.Context, tx pgx.Tx, gateway uuid.UUID, rebooted bool) error {
	// The machine started again after it was told to: that is the observation.
	if _, err := tx.Exec(ctx, `UPDATE device_commands c SET status = 'succeeded', state = 'on', detail = 'the computer came back after restarting', finished_at = now()
		FROM devices d WHERE d.id = c.device_id AND c.gateway_id = $1 AND c.status = 'executing' AND c.action = 'restart' AND d.is_host AND $2`, gateway, rebooted); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, `UPDATE device_commands SET status = 'unknown', detail = 'the gateway restarted while executing it', finished_at = now()
		WHERE gateway_id = $1 AND status = 'executing' AND NOT repeatable`, gateway); err != nil {
		return err
	}
	_, err := tx.Exec(ctx, `UPDATE device_commands SET status = 'queued', lease_until = NULL WHERE gateway_id = $1 AND status IN ('leased', 'executing')`, gateway)
	return err
}

// Devices implements devices.Store.
func (s *Store) Devices(ctx context.Context, user uuid.UUID) ([]devices.Device, error) {
	return many(ctx, s.pool, "devices", func(row pgx.CollectableRow) (d devices.Device, err error) {
		err = row.Scan(&d.ID, &d.GatewayID, &d.Name, &d.Kind, &d.Actions, &d.Host, &d.State, &d.ObservedAt, &d.SeenAt)
		return d, err
	}, `SELECT d.id, d.gateway_id, d.name, d.kind, d.actions, d.is_host, d.state, d.observed_at, g.last_seen_at
		FROM devices d JOIN gateways g ON g.id = d.gateway_id WHERE d.user_id = $1 AND g.revoked_at IS NULL ORDER BY d.name, d.id`, user)
}

const (
	commandCols = `c.id, c.user_id, c.gateway_id, c.device_id, d.name, c.action, c.repeatable, c.idempotency_key, c.status, c.state, c.detail, c.expires_at, c.created_at, c.finished_at, c.lease_token`
	commandFrom = ` FROM device_commands c JOIN devices d ON d.id = c.device_id `
)

func scanCommand(row pgx.CollectableRow) (devices.Command, error) {
	var c devices.Command
	err := row.Scan(&c.ID, &c.UserID, &c.GatewayID, &c.DeviceID, &c.Device, &c.Action, &c.Repeatable, &c.Key, &c.Status, &c.State, &c.Detail, &c.ExpiresAt, &c.CreatedAt, &c.FinishedAt, &c.LeaseToken)
	return c, err
}

// EnqueueCommand implements devices.Store.
func (s *Store) EnqueueCommand(ctx context.Context, c devices.Command) (devices.Command, error) {
	if _, err := s.pool.Exec(ctx, `INSERT INTO device_commands (id, user_id, gateway_id, device_id, action, repeatable, idempotency_key, expires_at)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8) ON CONFLICT (user_id, idempotency_key) DO NOTHING`,
		c.ID, c.UserID, c.GatewayID, c.DeviceID, c.Action, c.Repeatable, c.Key, c.ExpiresAt); err != nil {
		return c, translate(err)
	}
	return one(ctx, s.pool, "command", scanCommand, `SELECT `+commandCols+commandFrom+`WHERE c.user_id = $1 AND c.idempotency_key = $2`, c.UserID, c.Key)
}

// Command implements devices.Store.
func (s *Store) Command(ctx context.Context, user, id uuid.UUID) (devices.Command, error) {
	return one(ctx, s.pool, "command", scanCommand, `SELECT `+commandCols+commandFrom+`WHERE c.id = $1 AND c.user_id = $2`, id, user)
}

// Commands implements devices.Store.
func (s *Store) Commands(ctx context.Context, user uuid.UUID, limit int) ([]devices.Command, error) {
	return many(ctx, s.pool, "commands", scanCommand, `SELECT `+commandCols+commandFrom+`WHERE c.user_id = $1 ORDER BY c.created_at DESC LIMIT $2`, user, limit)
}

// LeaseCommand implements devices.Store. An old instance that still polls gets nothing, and commands
// of the same device are handed out one at a time, in order.
func (s *Store) LeaseCommand(ctx context.Context, gateway uuid.UUID, instance string, lease time.Duration) (devices.Command, error) {
	var c devices.Command
	err := s.tx(ctx, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE gateways SET last_seen_at = now() WHERE id = $1 AND instance_id = $2 AND revoked_at IS NULL`, gateway, instance)
		if err := mustAffect(tag, err, apperr.Conflictf("another instance of this gateway announced itself; announce again")); err != nil {
			return err
		}
		id, err := one(ctx, tx, "command", pgx.RowTo[uuid.UUID], `SELECT c.id FROM device_commands c WHERE c.gateway_id = $1 AND c.expires_at > now()
				AND (c.status = 'queued' OR (c.status = 'leased' AND c.lease_until < now())) AND NOT `+stopped+`
				AND NOT EXISTS (SELECT 1 FROM device_commands o WHERE o.device_id = c.device_id AND o.id <> c.id AND o.status IN ('leased', 'executing') AND o.lease_until > now())
			ORDER BY c.created_at FOR UPDATE OF c SKIP LOCKED LIMIT 1`, gateway)
		if err != nil {
			return err
		}
		c, err = one(ctx, tx, "command", scanCommand, `UPDATE device_commands c SET status = 'leased', lease_token = c.lease_token + 1, lease_until = now() + $2::bigint * interval '1 millisecond'
			FROM devices d WHERE d.id = c.device_id AND c.id = $1 RETURNING `+commandCols, id, lease.Milliseconds())
		return err
	})
	if err != nil && !errors.Is(err, apperr.ErrNotFound) {
		return c, err
	}
	if err != nil { // the heartbeat of the gateway counts even when there is nothing to do
		_, herr := s.pool.Exec(ctx, `UPDATE gateways SET last_seen_at = now() WHERE id = $1 AND (last_seen_at IS NULL OR last_seen_at < now() - interval '5 seconds')`, gateway)
		if herr != nil {
			return c, herr
		}
	}
	return c, err
}

// StartCommand implements devices.Store.
func (s *Store) StartCommand(ctx context.Context, gateway, id uuid.UUID, token int64, lease time.Duration) error {
	tag, err := s.pool.Exec(ctx, `UPDATE device_commands SET status = 'executing', started_at = now(), lease_until = now() + $4::bigint * interval '1 millisecond'
		WHERE id = $1 AND gateway_id = $2 AND lease_token = $3 AND status = 'leased' AND lease_until > now() AND expires_at > now()`, id, gateway, token, lease.Milliseconds())
	return mustAffect(tag, err, apperr.ErrLeaseLost)
}

// FinishCommand implements devices.Store. A late report still counts when the command was only given
// up as unknown: knowing is better than not knowing.
func (s *Store) FinishCommand(ctx context.Context, gateway, id uuid.UUID, token int64, r devices.Report) error {
	return s.tx(ctx, func(tx pgx.Tx) error {
		device, err := one(ctx, tx, "command", pgx.RowTo[uuid.UUID], `UPDATE device_commands SET status = $4, state = $5, detail = $6, finished_at = now()
			WHERE id = $1 AND gateway_id = $2 AND lease_token = $3 AND status IN ('leased', 'executing', 'unknown') RETURNING device_id`, id, gateway, token, r.Status, r.State, clean(r.Detail))
		if errors.Is(err, apperr.ErrNotFound) {
			return apperr.ErrLeaseLost
		}
		if err != nil || r.State == devices.Unknown {
			return err
		}
		_, err = tx.Exec(ctx, `UPDATE devices SET state = $2, observed_at = now() WHERE id = $1`, device, r.State)
		return err
	})
}

// SweepCommands implements devices.Store.
func (s *Store) SweepCommands(ctx context.Context, silence time.Duration) error {
	for _, q := range []struct {
		sql  string
		args []any
	}{
		{`UPDATE device_commands SET status = 'expired', finished_at = now(), detail = 'no gateway took it in time'
			WHERE expires_at < now() AND (status = 'queued' OR (status = 'leased' AND lease_until < now()))`, nil},
		// A machine that turns itself off cannot report it: the gateway just goes quiet.
		{`UPDATE device_commands c SET status = 'unknown', finished_at = now(), detail = 'the gateway went silent after starting, which is expected when its own computer turns off but is not proof'
			FROM gateways g, devices d WHERE g.id = c.gateway_id AND d.id = c.device_id AND c.status = 'executing' AND c.action = 'shutdown' AND d.is_host
				AND g.last_seen_at < now() - make_interval(secs => $1)`, []any{silence.Seconds()}},
		{`UPDATE device_commands SET status = 'unknown', finished_at = now(), detail = 'the gateway started it and did not report the result' WHERE status = 'executing' AND lease_until < now()`, nil},
	} {
		if _, err := s.pool.Exec(ctx, q.sql, q.args...); err != nil {
			return err
		}
	}
	return nil
}
