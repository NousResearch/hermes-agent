// Package api is the application service behind every transport, exposed as Go kit endpoints.
package api

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"time"

	"github.com/go-kit/kit/endpoint"
	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/metric"
	"golang.org/x/time/rate"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
)

type callerKey struct{}

// WithCaller stores the authenticated caller. Transports call it after checking the credential.
func WithCaller(ctx context.Context, c identity.Caller) context.Context {
	return context.WithValue(ctx, callerKey{}, c)
}

// CallerFrom returns the authenticated caller.
func CallerFrom(ctx context.Context) (identity.Caller, bool) {
	c, ok := ctx.Value(callerKey{}).(identity.Caller)
	return c, ok
}

// Empty is the request or response of operations without one.
type Empty struct{}

// operation adapts a typed service method to a Go kit endpoint.
func operation[Req, Resp any](f func(context.Context, identity.Caller, Req) (Resp, error)) endpoint.Endpoint {
	return func(ctx context.Context, request any) (any, error) {
		caller, ok := CallerFrom(ctx)
		if !ok {
			return nil, apperr.ErrUnauthorized
		}
		req, ok := request.(Req)
		if !ok {
			return nil, apperr.Invalidf("unexpected request type %T", request)
		}
		return f(ctx, caller, req)
	}
}

// requireScope rejects tokens without the scope.
func requireScope(s identity.Scope) endpoint.Middleware {
	return func(next endpoint.Endpoint) endpoint.Endpoint {
		return func(ctx context.Context, request any) (any, error) {
			if c, ok := CallerFrom(ctx); !ok || !c.Has(s) {
				return nil, apperr.Forbiddenf("this token lacks the %q scope", s)
			}
			return next(ctx, request)
		}
	}
}

// limitPerToken applies a token bucket to each credential.
func limitPerToken(l *Limiter) endpoint.Middleware {
	return func(next endpoint.Endpoint) endpoint.Endpoint {
		return func(ctx context.Context, request any) (any, error) {
			if c, ok := CallerFrom(ctx); ok && !l.Allow(c.Token.ID.String()) {
				return nil, apperr.ErrRateLimited
			}
			return next(ctx, request)
		}
	}
}

// instrument traces, measures and logs an operation.
func instrument(name string, log *slog.Logger, m *observability.Metrics) endpoint.Middleware {
	return func(next endpoint.Endpoint) endpoint.Endpoint {
		return func(ctx context.Context, request any) (resp any, err error) {
			ctx, span := observability.Tracer().Start(ctx, "api."+name)
			start := time.Now()
			defer func() {
				outcome := Code(err)
				attrs := metric.WithAttributes(attribute.String("operation", name), attribute.String("outcome", outcome))
				m.Requests.Add(ctx, 1, attrs)
				m.RequestTime.Record(ctx, time.Since(start).Seconds(), attrs)
				if outcome == "internal" {
					span.RecordError(err)
					span.SetStatus(codes.Error, "internal")
					log.ErrorContext(ctx, "operation failed", "operation", name, "err", err)
				}
				span.End()
			}()
			return next(ctx, request)
		}
	}
}

// Code names the category of err for clients, metrics and logs.
func Code(err error) string {
	switch {
	case err == nil:
		return "ok"
	case errors.Is(err, apperr.ErrInvalid):
		return "invalid_request"
	case errors.Is(err, apperr.ErrUnauthorized):
		return "unauthorized"
	case errors.Is(err, apperr.ErrForbidden):
		return "forbidden"
	case errors.Is(err, apperr.ErrNotFound):
		return "not_found"
	case errors.Is(err, apperr.ErrConflict), errors.Is(err, apperr.ErrLeaseLost):
		return "conflict"
	case errors.Is(err, apperr.ErrRateLimited):
		return "rate_limited"
	case errors.Is(err, apperr.ErrUnavailable):
		return "unavailable"
	case errors.Is(err, context.Canceled):
		return "cancelled"
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	default:
		return "internal"
	}
}

// Limiter keeps one token bucket per key in this process.
type Limiter struct {
	mu      sync.Mutex
	buckets map[string]*bucket
	every   rate.Limit
	burst   int
	swept   time.Time
}

type bucket struct {
	*rate.Limiter
	used time.Time
}

// NewLimiter allows perMinute events per key, with bursts of a quarter of that.
func NewLimiter(perMinute int) *Limiter {
	return &Limiter{buckets: map[string]*bucket{}, every: rate.Limit(float64(perMinute) / 60), burst: max(1, perMinute/4), swept: time.Now()}
}

// Allow consumes one event of key.
func (l *Limiter) Allow(key string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := time.Now()
	if now.Sub(l.swept) > time.Minute {
		// A bucket idle for ten minutes is full again, so dropping it changes nothing.
		for k, b := range l.buckets {
			if now.Sub(b.used) > 10*time.Minute {
				delete(l.buckets, k)
			}
		}
		l.swept = now
	}
	b := l.buckets[key]
	if b == nil {
		b = &bucket{Limiter: rate.NewLimiter(l.every, l.burst)}
		l.buckets[key] = b
	}
	b.used = now
	return b.AllowN(now, 1)
}

// ByID is the request of operations that only name a resource.
type ByID struct {
	ID uuid.UUID `path:"id" json:"-"`
}
