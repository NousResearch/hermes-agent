// Package handler serves the API as a Vercel function. It is the same handler as cmd/api.
//
// Functions are cut after a limit, so a run is executed in slices: it goes back to the queue before
// the limit and continues in another request or in a worker.
package handler

import (
	"context"
	"net/http"
	"os"
	"sync"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/app"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/config"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
)

// defaults fit a function: below the maxDuration of vercel.json, and few connections per instance.
var defaults = map[string]string{
	"JARVIS_AGENT_SLICE":             "50s",
	"JARVIS_DB_MAX_CONNS":            "3",
	"JARVIS_HTTP_TRUST_PROXY_HEADER": "X-Forwarded-For",
	"JARVIS_ENV":                     "production",
}

var instance struct {
	sync.Mutex
	handler http.Handler
}

func load(ctx context.Context) (http.Handler, error) {
	instance.Lock()
	defer instance.Unlock()
	if instance.handler != nil {
		return instance.handler, nil
	}
	cfg, err := config.Load(func(name string) (string, bool) {
		if v, ok := os.LookupEnv(name); ok {
			return v, true
		}
		v, ok := defaults[name]
		return v, ok
	})
	if err != nil {
		return nil, err
	}
	a, err := app.New(ctx, cfg, observability.NewLogger(os.Stdout, cfg.LogLevel))
	if err != nil {
		return nil, err
	}
	instance.handler = a.Handler() // the app lives as long as the instance of the function
	return instance.handler, nil
}

// Handler is the entry point Vercel looks for. A failed start is tried again by the next request.
func Handler(w http.ResponseWriter, r *http.Request) {
	h, err := load(context.WithoutCancel(r.Context()))
	if err != nil {
		observability.NewLogger(os.Stderr, 0).Error("the function did not start", "err", err)
		http.Error(w, `{"error":{"code":"unavailable","message":"the service did not start"}}`, http.StatusServiceUnavailable)
		return
	}
	h.ServeHTTP(w, r)
}
