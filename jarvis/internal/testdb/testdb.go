// Package testdb gives each test its own migrated PostgreSQL database.
package testdb

import (
	"context"
	"fmt"
	"net/url"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	"github.com/gustavoz65/hermes-agent/jarvis/migrations"
)

// EnvURL names a server where the tests may create databases.
const EnvURL = "JARVIS_TEST_DATABASE_URL"

var template struct {
	sync.Mutex
	name string
}

// New returns a store on a fresh database, dropped when the test ends. Without a server the test is
// skipped, except in CI, where that would hide missing coverage.
func New(t testing.TB) *postgres.Store {
	t.Helper()
	store, _ := NewWithURL(t)
	return store
}

// NewWithURL is New for tests that also start processes of their own.
func NewWithURL(t testing.TB) (*postgres.Store, string) {
	t.Helper()
	dsn := create(t, migratedTemplate)
	pool, err := postgres.Open(t.Context(), dsn, 8)
	if err != nil {
		t.Fatalf("test database: %v", err)
	}
	t.Cleanup(pool.Close)
	return postgres.New(pool), dsn
}

// Empty returns the URL of a database without tables.
func Empty(t testing.TB) string {
	t.Helper()
	return create(t, func(context.Context, string) (string, error) { return "template0", nil })
}

func create(t testing.TB, template func(ctx context.Context, base string) (string, error)) string {
	t.Helper()
	base := os.Getenv(EnvURL)
	if base == "" {
		if os.Getenv("CI") != "" {
			t.Fatalf("%s is required in CI", EnvURL)
		}
		t.Skipf("%s is not set", EnvURL)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	tmpl, err := template(ctx, base)
	if err != nil {
		t.Fatalf("test database: %v", err)
	}
	name := "jt_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	if err := admin(ctx, base, fmt.Sprintf(`CREATE DATABASE %s TEMPLATE %s`, name, tmpl)); err != nil {
		t.Fatalf("test database: %v", err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := admin(ctx, base, fmt.Sprintf(`DROP DATABASE IF EXISTS %s WITH (FORCE)`, name)); err != nil {
			t.Logf("drop %s: %v", name, err)
		}
	})
	return withDatabase(base, name)
}

// migratedTemplate builds one template per test process. Its name carries the process ID, so
// parallel packages do not collide. Main drops it.
func migratedTemplate(ctx context.Context, base string) (string, error) {
	template.Lock()
	defer template.Unlock()
	if template.name != "" {
		return template.name, nil
	}
	name := fmt.Sprintf("jt_template_%d_%d", os.Getpid(), time.Now().UnixNano())
	if err := admin(ctx, base, `CREATE DATABASE `+name); err != nil {
		return "", err
	}
	pool, err := postgres.Open(ctx, withDatabase(base, name), 2)
	if err != nil {
		return "", err
	}
	if _, err = postgres.Migrate(ctx, pool, migrations.FS); err == nil {
		_, err = postgres.New(pool).EnsureVector(ctx)
	}
	pool.Close()
	if err != nil {
		return "", err
	}
	template.name = name
	return name, nil
}

// Main runs the tests of a package and drops its template database.
func Main(m *testing.M) {
	code := m.Run()
	if template.name != "" {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		if err := admin(ctx, os.Getenv(EnvURL), `DROP DATABASE IF EXISTS `+template.name+` WITH (FORCE)`); err != nil {
			fmt.Fprintln(os.Stderr, "drop template:", err)
		}
		cancel()
	}
	os.Exit(code)
}

func admin(ctx context.Context, base, sql string) error {
	conn, err := pgx.Connect(ctx, base)
	if err != nil {
		return err
	}
	defer conn.Close(context.WithoutCancel(ctx))
	_, err = conn.Exec(ctx, sql)
	return err
}

func withDatabase(base, name string) string {
	u, err := url.Parse(base)
	if err != nil {
		panic(err)
	}
	u.Path = "/" + name
	return u.String()
}
