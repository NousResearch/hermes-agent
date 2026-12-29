package http_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/app"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/testdb"
)

func TestMain(m *testing.M) { testdb.Main(m) }

type client struct {
	t     *testing.T
	base  string
	token string
}

// do sends a request, checks the status and decodes the response into out.
func (c client) do(method, path string, body any, want int, out any) {
	c.t.Helper()
	var r io.Reader
	if s, ok := body.(string); ok {
		r = strings.NewReader(s)
	} else if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			c.t.Fatal(err)
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(c.t.Context(), method, c.base+path, r)
	if err != nil {
		c.t.Fatal(err)
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		c.t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != want {
		c.t.Fatalf("%s %s = %d, want %d: %s", method, path, resp.StatusCode, want, raw)
	}
	if out != nil {
		if err := json.Unmarshal(raw, out); err != nil {
			c.t.Fatalf("%s %s: %v in %s", method, path, err, raw)
		}
	}
}

func newServer(t *testing.T, env map[string]string) (*app.App, *httptest.Server) {
	t.Helper()
	_, dsn := testdb.NewWithURL(t)
	cfg, err := config.Load(func(k string) (string, bool) {
		if k == "DATABASE_URL" {
			return dsn, true
		}
		v, ok := env[k]
		return v, ok
	})
	if err != nil {
		t.Fatal(err)
	}
	a, err := app.New(t.Context(), cfg, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(a.Close)
	srv := httptest.NewServer(a.Handler())
	t.Cleanup(srv.Close)
	return a, srv
}

func login(t *testing.T, a *app.App, base, name string, scopes ...identity.Scope) (client, identity.User) {
	t.Helper()
	u, err := a.Identity.CreateUser(t.Context(), name, permissions.Defaults())
	if err != nil {
		t.Fatal(err)
	}
	if len(scopes) == 0 {
		scopes = identity.AllScopes
	}
	_, secret, err := a.Identity.IssueToken(t.Context(), u.ID, "test", scopes, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	return client{t, base, secret}, u
}

type apiError struct {
	Error struct{ Code, Message string }
}

func TestAuthenticationAndScopes(t *testing.T) {
	t.Parallel()
	a, srv := newServer(t, nil)
	anon := client{t, srv.URL, ""}
	anon.do("GET", "/healthz", nil, 200, nil)
	anon.do("GET", "/readyz", nil, 200, nil)
	anon.do("GET", "/v1/me", nil, 401, nil)
	client{t, srv.URL, "jvu_nope"}.do("GET", "/v1/me", nil, 401, nil)

	limited, u := login(t, a, srv.URL, "Bia", identity.ScopeAgent)
	var me identity.User
	limited.do("GET", "/v1/me", nil, 200, &me)
	if me.ID != u.ID || me.Name != "Bia" {
		t.Errorf("me = %+v", me)
	}
	var e apiError
	limited.do("PUT", "/v1/admin/emergency-stop", map[string]any{"enabled": true}, 403, &e)
	if e.Error.Code != "forbidden" {
		t.Errorf("error = %+v", e)
	}
	if on, err := a.Store.EmergencyStop(t.Context()); err != nil || on {
		t.Errorf("a token without the admin scope changed the emergency stop (%v, %v)", on, err)
	}
	limited.do("GET", "/v1/nope", nil, 404, nil)
}

func TestStrictBodies(t *testing.T) {
	t.Parallel()
	a, srv := newServer(t, map[string]string{"JARVIS_HTTP_MAX_BODY_BYTES": "1024"})
	c, _ := login(t, a, srv.URL, "Caio")
	c.do("PUT", "/v1/me/preferences", `{"preferences":{"language":"pt-BR"}}`, 200, nil)
	c.do("PUT", "/v1/me/preferences", `{"prefs":{}}`, 400, nil)
	c.do("PUT", "/v1/me/preferences", `{"preferences":{}} {}`, 400, nil)
	c.do("PUT", "/v1/me/preferences", `{"preferences":{"a":"`+strings.Repeat("x", 2000)+`"}}`, 400, nil)
	var me identity.User
	c.do("GET", "/v1/me", nil, 200, &me)
	if me.Preferences["language"] != "pt-BR" {
		t.Errorf("a rejected request changed the preferences: %v", me.Preferences)
	}
}

func TestRateLimitIsPerToken(t *testing.T) {
	t.Parallel()
	a, srv := newServer(t, map[string]string{"JARVIS_HTTP_REQUESTS_PER_MINUTE": "8"})
	noisy, _ := login(t, a, srv.URL, "Davi")
	quiet, _ := login(t, a, srv.URL, "Eva")
	noisy.do("GET", "/v1/me", nil, 200, nil)
	noisy.do("GET", "/v1/me", nil, 200, nil)
	noisy.do("GET", "/v1/me", nil, 429, nil)
	quiet.do("GET", "/v1/me", nil, 200, nil)
}

func TestReadinessFollowsTheSchema(t *testing.T) {
	t.Parallel()
	a, srv := newServer(t, nil)
	if _, err := a.Store.Pool().Exec(t.Context(), `DELETE FROM schema_migrations`); err != nil {
		t.Fatal(err)
	}
	client{t, srv.URL, ""}.do("GET", "/readyz", nil, 503, nil)
	if err := a.Ready(t.Context()); err == nil || errors.Is(err, io.EOF) {
		t.Errorf("Ready = %v", err)
	}
}
