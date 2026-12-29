// Package postgres implements every storage port on PostgreSQL with pgx.
package postgres

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
)

// Store is the PostgreSQL adapter. Each file of this package implements the ports of one domain.
type Store struct {
	pool *pgxpool.Pool
}

// New wraps a pool.
func New(pool *pgxpool.Pool) *Store { return &Store{pool: pool} }

// Pool exposes the pool to the composition root, for migrations and shutdown.
func (s *Store) Pool() *pgxpool.Pool { return s.pool }

// Open connects to url and checks the connection.
func Open(ctx context.Context, url string, maxConns int32) (*pgxpool.Pool, error) {
	cfg, err := pgxpool.ParseConfig(url)
	if err != nil {
		// The pgx error may quote the URL, password included.
		return nil, errors.New("DATABASE_URL is not a valid PostgreSQL connection string")
	}
	cfg.MaxConns = maxConns
	cfg.MaxConnIdleTime = 5 * time.Minute
	cfg.ConnConfig.ConnectTimeout = 10 * time.Second
	// Named prepared statements break behind transaction-mode poolers such as Neon's. This mode caches
	// the statement description on the client and leaves no state on the server.
	cfg.ConnConfig.DefaultQueryExecMode = pgx.QueryExecModeCacheDescribe
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("open database pool: %w", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		return nil, fmt.Errorf("connect to the database: %w", err)
	}
	return pool, nil
}

// Ping checks the connection.
func (s *Store) Ping(ctx context.Context) error { return s.pool.Ping(ctx) }

func (s *Store) tx(ctx context.Context, f func(pgx.Tx) error) error {
	return pgx.BeginFunc(ctx, s.pool, f)
}

// querier is what pools and transactions share.
type querier interface {
	Exec(ctx context.Context, sql string, args ...any) (pgconn.CommandTag, error)
	Query(ctx context.Context, sql string, args ...any) (pgx.Rows, error)
	QueryRow(ctx context.Context, sql string, args ...any) pgx.Row
}

// one collects exactly one row by column position; no row becomes a not-found error naming what.
func one[T any](ctx context.Context, q querier, what string, scan pgx.RowToFunc[T], sql string, args ...any) (T, error) {
	var zero T
	rows, err := q.Query(ctx, sql, args...)
	if err != nil {
		return zero, fmt.Errorf("%s: %w", what, translate(err))
	}
	v, err := pgx.CollectExactlyOneRow(rows, scan)
	if errors.Is(err, pgx.ErrNoRows) {
		return zero, apperr.NotFoundf("%s not found", what)
	}
	if err != nil {
		return zero, fmt.Errorf("%s: %w", what, translate(err))
	}
	return v, nil
}

func many[T any](ctx context.Context, q querier, what string, scan pgx.RowToFunc[T], sql string, args ...any) ([]T, error) {
	rows, err := q.Query(ctx, sql, args...)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", what, translate(err))
	}
	v, err := pgx.CollectRows(rows, scan)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", what, translate(err))
	}
	return v, nil
}

// mustAffect turns "no row matched" into err.
func mustAffect(tag pgconn.CommandTag, err, none error) error {
	if err != nil {
		return translate(err)
	}
	if tag.RowsAffected() == 0 {
		return none
	}
	return nil
}

// translate maps constraint violations to domain errors.
func translate(err error) error {
	var pg *pgconn.PgError
	if !errors.As(err, &pg) {
		return err
	}
	switch pg.Code {
	case "23505":
		return &constraintError{apperr.ErrConflict, pg}
	case "23503":
		return &constraintError{apperr.ErrNotFound, pg}
	default:
		return err
	}
}

// constraintError keeps the database error for violates and hides its text, which may hold data.
type constraintError struct {
	kind error
	pg   *pgconn.PgError
}

func (e *constraintError) Error() string   { return e.kind.Error() + ": " + e.pg.ConstraintName }
func (e *constraintError) Unwrap() []error { return []error{e.kind, e.pg} }

// violates reports whether err breaks the named constraint.
func violates(err error, constraint string) bool {
	var pg *pgconn.PgError
	return errors.As(err, &pg) && pg.ConstraintName == constraint
}

// clean drops NUL bytes, which PostgreSQL text cannot hold.
func clean(s string) string { return strings.ReplaceAll(s, "\x00", "") }

// replaceNUL removes \u0000 escapes from JSON text. A backslash that is itself escaped is kept.
func replaceNUL(s string) string {
	if !strings.Contains(s, `\u0000`) {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) {
			if strings.HasPrefix(s[i:], `\u0000`) {
				i += 5
				continue
			}
			b.WriteByte(s[i])
			i++
		}
		b.WriteByte(s[i])
	}
	return b.String()
}
