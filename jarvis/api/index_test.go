package handler

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/testdb"
)

func TestMain(m *testing.M) { testdb.Main(m) }

func TestHandler(t *testing.T) {
	get := func(path string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		Handler(w, httptest.NewRequestWithContext(t.Context(), "GET", path, nil))
		return w
	}
	t.Setenv("DATABASE_URL", "")
	if w := get("/healthz"); w.Code != 503 || strings.Contains(w.Body.String(), "DATABASE_URL") {
		t.Errorf("without configuration: %d %s", w.Code, w.Body)
	}
	_, dsn := testdb.NewWithURL(t)
	t.Setenv("DATABASE_URL", dsn)
	t.Setenv("NVIDIA_API_KEY", "nvapi-test")
	for path, want := range map[string]int{"/healthz": 200, "/readyz": 200, "/v1/me": 401} {
		if w := get(path); w.Code != want {
			t.Errorf("%s = %d, want %d: %s", path, w.Code, want, w.Body)
		}
	}
}
