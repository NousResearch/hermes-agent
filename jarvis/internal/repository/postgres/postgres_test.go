package postgres_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/testdb"
)

func TestMain(m *testing.M) { testdb.Main(m) }

func TestMigrateIsConcurrentSafeAndDetectsEdits(t *testing.T) {
	t.Parallel()
	pool := testdb.New(t).Pool()
	ctx := t.Context()
	files := fstest.MapFS{"9001_x.sql": {Data: []byte(`CREATE TABLE probe (id int)`)}}
	var wg sync.WaitGroup
	total := make(chan int, 4)
	for range 4 {
		wg.Go(func() {
			names, err := postgres.Migrate(ctx, pool, files)
			if err != nil {
				t.Error(err)
			}
			total <- len(names)
		})
	}
	wg.Wait()
	close(total)
	sum := 0
	for n := range total {
		sum += n
	}
	if sum != 1 {
		t.Errorf("migration ran %d times", sum)
	}
	files["9001_x.sql"].Data = []byte(`CREATE TABLE probe (id bigint)`)
	if _, err := postgres.Migrate(ctx, pool, files); err == nil || !strings.Contains(err.Error(), "edited") {
		t.Errorf("edited migration was accepted: %v", err)
	}
	files = fstest.MapFS{"9002_bad.sql": {Data: []byte(`CREATE TABLE half (id int); SELECT nonsense`)}}
	if _, err := postgres.Migrate(ctx, pool, files); err == nil {
		t.Fatal("broken migration succeeded")
	}
	var exists bool
	if err := pool.QueryRow(ctx, `SELECT to_regclass('half') IS NOT NULL`).Scan(&exists); err != nil || exists {
		t.Errorf("a failed migration left objects behind (err %v)", err)
	}
}

func TestTokenLifecycle(t *testing.T) {
	t.Parallel()
	store := testdb.New(t)
	ctx := t.Context()
	svc := identity.NewService(store)
	user, err := svc.CreateUser(ctx, "Ana", []string{"fs:read"})
	if err != nil {
		t.Fatal(err)
	}
	tok, secret, err := svc.IssueToken(ctx, user.ID, "cli", []identity.Scope{identity.ScopeAgent}, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c, err := svc.Authenticate(ctx, secret)
	if err != nil || c.User.ID != user.ID || !c.Has(identity.ScopeAgent) || c.Has(identity.ScopeAdmin) {
		t.Fatalf("caller = %+v, err = %v", c, err)
	}
	var leaked int
	if err := store.Pool().QueryRow(ctx, `SELECT count(*) FROM api_tokens t WHERE t::text LIKE '%' || $1 || '%'`, secret[4:20]).Scan(&leaked); err != nil || leaked != 0 {
		t.Errorf("the raw token is stored (rows %d, err %v)", leaked, err)
	}
	if err := store.RevokeToken(ctx, tok.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Authenticate(ctx, secret); !errors.Is(err, apperr.ErrUnauthorized) {
		t.Errorf("revoked token: %v", err)
	}
	if _, err := store.CreateToken(ctx, identity.Token{ID: uuid.New(), UserID: uuid.New(), Name: "x"}, []byte("h")); !errors.Is(err, apperr.ErrNotFound) {
		t.Errorf("token for a missing user: %v", err)
	}
	expired, secret2, err := svc.IssueToken(ctx, user.ID, "short", []identity.Scope{identity.ScopeAgent}, time.Nanosecond)
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * time.Millisecond)
	if _, err := svc.Authenticate(ctx, secret2); !errors.Is(err, apperr.ErrUnauthorized) {
		t.Errorf("expired token %s: %v", expired.ID, err)
	}
}

func TestOpenDoesNotLeakThePassword(t *testing.T) {
	t.Parallel()
	_, err := postgres.Open(context.Background(), "postgres://u:hunter2pw@:bad:port/db", 1)
	if err == nil || strings.Contains(err.Error(), "hunter2pw") {
		t.Errorf("error = %v", err)
	}
}
