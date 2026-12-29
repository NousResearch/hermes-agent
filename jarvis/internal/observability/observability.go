// Package observability wires structured logs, traces and metrics.
package observability

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/propagation"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
)

const scope = "github.com/gustavoz65/hermes-agent/jarvis"

// Tracer returns the application tracer. Without Setup it is a no-op.
func Tracer() trace.Tracer { return otel.Tracer(scope) }

// Setup exports traces and metrics over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT is set. Without
// it nothing is exported. The returned function flushes and stops the exporters.
func Setup(ctx context.Context, service, version string) (func(context.Context) error, error) {
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	if os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT") == "" {
		return func(context.Context) error { return nil }, nil
	}
	res, err := resource.New(ctx,
		resource.WithAttributes(attribute.String("service.name", service), attribute.String("service.version", version)),
		resource.WithFromEnv(), resource.WithTelemetrySDK())
	if err != nil {
		return nil, fmt.Errorf("telemetry resource: %w", err)
	}
	spans, err := otlptracehttp.New(ctx)
	if err != nil {
		return nil, fmt.Errorf("trace exporter: %w", err)
	}
	metrics, err := otlpmetrichttp.New(ctx)
	if err != nil {
		return nil, fmt.Errorf("metric exporter: %w", err)
	}
	tp := sdktrace.NewTracerProvider(sdktrace.WithBatcher(spans), sdktrace.WithResource(res))
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(sdkmetric.NewPeriodicReader(metrics)), sdkmetric.WithResource(res))
	otel.SetTracerProvider(tp)
	otel.SetMeterProvider(mp)
	return func(ctx context.Context) error { return errors.Join(tp.Shutdown(ctx), mp.Shutdown(ctx)) }, nil
}

// NewLogger writes JSON lines. Every string attribute goes through secret redaction.
func NewLogger(w io.Writer, level slog.Level) *slog.Logger {
	h := slog.NewJSONHandler(w, &slog.HandlerOptions{Level: level, ReplaceAttr: func(_ []string, a slog.Attr) slog.Attr {
		switch v := a.Value.Any().(type) {
		case string:
			a.Value = slog.StringValue(security.RedactSecrets(v))
		case error:
			a.Value = slog.StringValue(security.RedactSecrets(v.Error()))
		}
		return a
	}})
	return slog.New(traceHandler{h})
}

// traceHandler adds the current trace and span IDs to each record.
type traceHandler struct{ slog.Handler }

func (h traceHandler) Handle(ctx context.Context, r slog.Record) error {
	if sc := trace.SpanContextFromContext(ctx); sc.IsValid() {
		r.AddAttrs(slog.String("trace_id", sc.TraceID().String()), slog.String("span_id", sc.SpanID().String()))
	}
	return h.Handler.Handle(ctx, r)
}

func (h traceHandler) WithAttrs(a []slog.Attr) slog.Handler {
	return traceHandler{h.Handler.WithAttrs(a)}
}
func (h traceHandler) WithGroup(n string) slog.Handler { return traceHandler{h.Handler.WithGroup(n)} }

// Metrics are the application instruments.
type Metrics struct {
	Requests     metric.Int64Counter
	RequestTime  metric.Float64Histogram
	Runs         metric.Int64Counter
	Tokens       metric.Int64Counter
	InferenceSec metric.Float64Histogram
	ToolCalls    metric.Int64Counter
	ToolTime     metric.Float64Histogram
	Tasks        metric.Int64Counter
}

// NewMetrics creates the instruments on the global meter provider.
func NewMetrics() (*Metrics, error) {
	m := otel.Meter(scope)
	var out Metrics
	var errs [8]error
	out.Requests, errs[0] = m.Int64Counter("jarvis.api.requests")
	out.RequestTime, errs[1] = m.Float64Histogram("jarvis.api.duration", metric.WithUnit("s"))
	out.Runs, errs[2] = m.Int64Counter("jarvis.runs", metric.WithDescription("Finished passes of a run, by resulting status"))
	out.Tokens, errs[3] = m.Int64Counter("jarvis.llm.tokens")
	out.InferenceSec, errs[4] = m.Float64Histogram("jarvis.llm.duration", metric.WithUnit("s"))
	out.ToolCalls, errs[5] = m.Int64Counter("jarvis.tool.calls")
	out.ToolTime, errs[6] = m.Float64Histogram("jarvis.tool.duration", metric.WithUnit("s"))
	out.Tasks, errs[7] = m.Int64Counter("jarvis.tasks")
	return &out, errors.Join(errs[:]...)
}
