package tools

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"runtime/debug"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	"golang.org/x/text/language"
	"golang.org/x/text/message"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
)

var printer = message.NewPrinter(language.English)

// Status is the state of an execution record.
type Status string

// Execution states. An execution left as StatusRunning by a dead process has an unknown outcome.
const (
	StatusWaiting   Status = "waiting_approval"
	StatusRunning   Status = "running"
	StatusSucceeded Status = "succeeded"
	StatusFailed    Status = "failed"
	StatusDenied    Status = "denied"
	StatusUnknown   Status = "unknown"
)

// Execution is the durable record of a call. It exists before the handler runs.
type Execution struct {
	ID         uuid.UUID       `json:"id"`
	RunID      uuid.UUID       `json:"run_id"`
	UserID     uuid.UUID       `json:"-"`
	CallID     string          `json:"tool_call_id"`
	ToolID     string          `json:"tool"`
	Args       json.RawMessage `json:"arguments"`
	ArgsDigest string          `json:"-"`
	Status     Status          `json:"status"`
	Result     string          `json:"result"`
	FullOutput *string         `json:"-"`
	ErrorKind  string          `json:"error_kind,omitempty"`
	CreatedAt  time.Time       `json:"created_at"`
	StartedAt  *time.Time      `json:"started_at,omitempty"`
	FinishedAt *time.Time      `json:"finished_at,omitempty"`
}

// ExecutionStore persists executions. Every write carries the lease of the run and fails with
// apperr.ErrLeaseLost when the run has another owner.
type ExecutionStore interface {
	// Execution returns apperr.ErrNotFound when the call never started.
	Execution(ctx context.Context, run uuid.UUID, callID string) (Execution, error)
	CreateExecution(ctx context.Context, lease conversation.Lease, e Execution) error
	// StartExecution moves an existing record to StatusRunning.
	StartExecution(ctx context.Context, lease conversation.Lease, id uuid.UUID) error
	FinishExecution(ctx context.Context, lease conversation.Lease, e Execution) error
	// RequestApproval records the execution as waiting together with its approval.
	RequestApproval(ctx context.Context, lease conversation.Lease, e Execution, a permissions.Approval) error
	ApprovalFor(ctx context.Context, execution uuid.UUID) (permissions.Approval, error)
	Rule(ctx context.Context, user uuid.UUID, tool string) (permissions.Verdict, error)
	Audit(ctx context.Context, user uuid.UUID, actor, action, target string, detail any) error
}

// ApprovalRequired is returned when a call waits for the user. The run pauses; no goroutine waits.
type ApprovalRequired struct{ Approval permissions.Approval }

func (e *ApprovalRequired) Error() string { return "waiting for approval of " + e.Approval.ToolID }

// Request is a tool call as the model wrote it.
type Request struct {
	Call      llm.ToolCall
	Allowed   []string // tool IDs of the session
	Principal permissions.Principal
	Lease     conversation.Lease
}

// Outcome is the answer to a call, ready to enter the transcript.
type Outcome struct {
	ToolID string
	Status Status
	Kind   string // error kind, or ""
	Text   string
	Digest string // digest of tool and arguments, for loop detection
}

// Failed reports whether the call did not do what was asked.
func (o Outcome) Failed() bool { return o.Status != StatusSucceeded }

// Executor validates, authorises, runs and records calls.
type Executor struct {
	registry    *Registry
	store       ExecutionStore
	approvalTTL time.Duration
	log         *slog.Logger
	metrics     *observability.Metrics
}

// NewExecutor builds an executor.
func NewExecutor(r *Registry, s ExecutionStore, approvalTTL time.Duration, log *slog.Logger, m *observability.Metrics) *Executor {
	return &Executor{r, s, approvalTTL, log, m}
}

// Plan is what the engine needs to schedule a call next to others.
type Plan struct {
	Valid       bool
	Concurrency Concurrency
	Scope       Scope
	ToolID      string
	Digest      string
	Err         error // why the call is not valid
}

// Plan inspects a call without running it.
func (x *Executor) Plan(r Request) Plan {
	e, args, err := x.parse(r)
	if err != nil {
		return Plan{Err: err, ToolID: r.Call.Name, Digest: digest(r.Call.Name, []byte(r.Call.Arguments))}
	}
	p := Plan{Valid: true, Concurrency: e.def.Concurrency, ToolID: e.def.ID, Digest: digest(e.def.ID, args)}
	if s, ok := e.tool.(Scoper); ok && p.Concurrency == Scoped {
		p.Scope = s.Scope(Call{ID: r.Call.ID, Args: args, Principal: r.Principal})
	}
	return p
}

func (x *Executor) parse(r Request) (*entry, json.RawMessage, error) {
	e, err := x.registry.resolve(r.Call.Name, r.Allowed)
	if err != nil {
		return nil, nil, err
	}
	args, err := e.parse(r.Call.Arguments)
	return e, args, err
}

func digest(tool string, args []byte) string {
	h := sha256.New()
	h.Write([]byte(tool + "\x00"))
	h.Write(args)
	return hex.EncodeToString(h.Sum(nil))
}

// Run answers a call. Failures of the tool are outcomes, not errors: the model reads them. An error
// means the run itself must stop: *ApprovalRequired, a lost lease, or a storage failure.
func (x *Executor) Run(ctx context.Context, r Request) (Outcome, error) {
	ctx, span := observability.Tracer().Start(ctx, "tool.call")
	defer span.End()
	start := time.Now()
	out, err := x.run(ctx, r)
	if err == nil {
		attrs := metric.WithAttributes(attribute.String("tool", out.ToolID), attribute.String("status", string(out.Status)))
		x.metrics.ToolCalls.Add(ctx, 1, attrs)
		x.metrics.ToolTime.Record(ctx, time.Since(start).Seconds(), attrs)
		span.SetAttributes(attribute.String("tool.id", out.ToolID), attribute.String("tool.status", string(out.Status)))
	}
	return out, err
}

func (x *Executor) run(ctx context.Context, r Request) (Outcome, error) {
	prev, err := x.store.Execution(ctx, r.Lease.RunID, r.Call.ID)
	seen := err == nil
	if err != nil && !errors.Is(err, apperr.ErrNotFound) {
		return Outcome{}, err
	}
	if seen && prev.FinishedAt != nil {
		return x.outcome(prev), nil // answered before an interruption; only the message was missing
	}
	e, args, err := x.parse(r)
	if err != nil {
		return x.reject(r, err), nil
	}
	exec := Execution{ID: uuid.Must(uuid.NewV7()), RunID: r.Lease.RunID, UserID: r.Principal.UserID, CallID: r.Call.ID,
		ToolID: e.def.ID, Args: args, ArgsDigest: digest(e.def.ID, args)}
	if seen {
		if prev.ArgsDigest != exec.ArgsDigest {
			return Outcome{}, fmt.Errorf("call %s changed its arguments since it was recorded", r.Call.ID)
		}
		exec = prev
	}
	call := Call{ID: r.Call.ID, Args: args, Principal: r.Principal}

	if seen && prev.Status == StatusRunning {
		if !e.def.Idempotent && !assess(e, call).ReadOnly {
			return x.finish(ctx, r.Lease, e, exec, StatusUnknown, "", Failf(KindUnknownOutcome,
				"the process stopped while this call was running, so it may or may not have taken effect. Check the current state before trying it again"))
		}
		return x.execute(ctx, r.Lease, e, exec, call)
	}
	if seen { // waiting for approval
		return x.afterApproval(ctx, r, e, exec, call)
	}
	decision, err := x.decide(ctx, e, call)
	if err != nil {
		return Outcome{}, err
	}
	switch decision.Verdict {
	case permissions.Deny:
		exec.Status = StatusDenied
		if err := x.store.CreateExecution(ctx, r.Lease, exec); err != nil {
			return Outcome{}, err
		}
		x.audit(ctx, r, "tool_denied", e.def.ID, map[string]any{"reason": decision.Reason, "call": r.Call.ID})
		return x.finish(ctx, r.Lease, e, exec, StatusDenied, "", Failf(KindDenied,
			"not allowed: %s. Do not look for another way to do the same; tell the user what is needed", decision.Reason))
	case permissions.Ask:
		return Outcome{}, x.ask(ctx, r, e, exec, decision.Reason)
	case permissions.Allow:
	}
	exec.Status = StatusRunning
	if err := x.store.CreateExecution(ctx, r.Lease, exec); err != nil {
		return Outcome{}, err
	}
	return x.execute(ctx, r.Lease, e, exec, call)
}

func assess(e *entry, c Call) Assessment {
	if a, ok := e.tool.(Assessor); ok {
		return a.Assess(c)
	}
	return Assessment{}
}

func (x *Executor) decide(ctx context.Context, e *entry, call Call) (permissions.Decision, error) {
	rule, err := x.store.Rule(ctx, call.Principal.UserID, e.def.ID)
	if err != nil {
		return permissions.Decision{}, err
	}
	a := assess(e, call)
	return permissions.Decide(permissions.Request{Principal: call.Principal, Required: e.def.Permissions, Effect: e.def.Effect,
		Rule: rule, Risk: a.Verdict, RiskFree: a.ReadOnly, Reason: a.Reason}), nil
}

func (x *Executor) ask(ctx context.Context, r Request, e *entry, exec Execution, reason string) error {
	exec.Status = StatusWaiting
	a := permissions.Approval{ID: uuid.Must(uuid.NewV7()), ExecutionID: exec.ID, RunID: exec.RunID, UserID: exec.UserID, ToolID: e.def.ID,
		Arguments: exec.Args, ArgsDigest: exec.ArgsDigest, Reason: reason, Status: permissions.Pending, ExpiresAt: time.Now().Add(x.approvalTTL)}
	if err := x.store.RequestApproval(ctx, r.Lease, exec, a); err != nil {
		return err
	}
	x.audit(ctx, r, "approval_requested", e.def.ID, map[string]any{"approval": a.ID, "reason": reason})
	return &ApprovalRequired{a}
}

func (x *Executor) afterApproval(ctx context.Context, r Request, e *entry, exec Execution, call Call) (Outcome, error) {
	a, err := x.store.ApprovalFor(ctx, exec.ID)
	if err != nil {
		return Outcome{}, err
	}
	if a.ArgsDigest != exec.ArgsDigest {
		return Outcome{}, fmt.Errorf("approval %s belongs to other arguments", a.ID)
	}
	switch {
	case a.Status == permissions.Approved:
		// The approval answers "ask". Everything else is judged again with today's rules.
		d, err := x.decide(ctx, e, call)
		if err != nil {
			return Outcome{}, err
		}
		if d.Verdict == permissions.Deny {
			return x.finish(ctx, r.Lease, e, exec, StatusDenied, "", Failf(KindDenied, "no longer allowed: %s", d.Reason))
		}
		if err := x.store.StartExecution(ctx, r.Lease, exec.ID); err != nil {
			return Outcome{}, err
		}
		return x.execute(ctx, r.Lease, e, exec, call)
	case a.Status == permissions.Denied:
		msg := "the user denied this action"
		if a.Note != "" {
			msg += " and said: " + a.Note
		}
		return x.finish(ctx, r.Lease, e, exec, StatusDenied, "", Failf(KindDenied, "%s. Do not look for another way to do the same", msg))
	case a.Status == permissions.Expired || time.Now().After(a.ExpiresAt):
		return x.finish(ctx, r.Lease, e, exec, StatusDenied, "", Failf(KindDenied, "the approval request expired without an answer"))
	default:
		return Outcome{}, &ApprovalRequired{a}
	}
}

// execute runs the handler. The record is already StatusRunning.
func (x *Executor) execute(ctx context.Context, lease conversation.Lease, e *entry, exec Execution, call Call) (Outcome, error) {
	tctx, cancel := context.WithTimeoutCause(ctx, e.def.Timeout, ErrTimeout)
	defer cancel()
	res, err := x.invoke(tctx, e, call)
	cause := context.Cause(ctx)
	if cause != nil && (errors.Is(cause, apperr.ErrLeaseLost) || (e.def.Idempotent && err != nil)) {
		return Outcome{}, cause // left as running: the next owner of the run repeats it
	}
	if err != nil {
		status := StatusFailed
		switch {
		case errors.Is(context.Cause(tctx), ErrTimeout):
			err = Failf(KindTimeout, "stopped after %s", e.def.Timeout)
		case cause != nil && e.def.Effect != permissions.Read:
			status = StatusUnknown
			err = Failf(KindUnknownOutcome, "interrupted while running, so it may have partly taken effect. Check the current state before trying it again")
		case cause != nil:
			err = Failf(KindCancelled, "cancelled while running")
		}
		return x.finish(ctx, lease, e, exec, status, res.Text, err)
	}
	text, err := res.render()
	if err != nil {
		return x.finish(ctx, lease, e, exec, StatusFailed, "", err)
	}
	return x.finish(ctx, lease, e, exec, StatusSucceeded, text, nil)
}

// ErrTimeout is the cause of a context whose tool used up its time.
var ErrTimeout = errors.New("tool timeout")

func (x *Executor) invoke(ctx context.Context, e *entry, call Call) (res Result, err error) {
	defer func() {
		if p := recover(); p != nil {
			x.log.ErrorContext(ctx, "tool panicked", "tool", e.def.ID, "panic", p, "stack", string(debug.Stack()))
			err = Failf(KindFailed, "the tool failed unexpectedly")
		}
	}()
	return e.tool.Execute(ctx, call)
}

// finish redacts, frames and bounds the output, then records it.
func (x *Executor) finish(ctx context.Context, lease conversation.Lease, e *entry, exec Execution, status Status, text string, failure error) (Outcome, error) {
	text = strings.ToValidUTF8(strings.ReplaceAll(text, "\x00", ""), "\uFFFD")
	exec.Status = status
	if failure != nil {
		exec.ErrorKind, text = describe(failure, text)
	}
	text = security.RedactSecrets(text)
	if e.def.Untrusted && text != "" && failure == nil {
		if found := security.ScanThreats(text); len(found) > 0 {
			x.log.WarnContext(ctx, "possible prompt injection in a tool result", "tool", exec.ToolID, "rule", found[0].Rule)
			if err := x.store.Audit(ctx, exec.UserID, "system", "injection_suspected", exec.ToolID, map[string]any{"call": exec.CallID, "findings": found}); err != nil {
				return Outcome{}, err
			}
		}
	}
	if short, cut := clip(text, e.def.MaxResultBytes); cut {
		exec.FullOutput = &text
		exec.Result = short + fmt.Sprintf("\n\n[output truncated: %d bytes in total. Read the rest with tool_output_read, call_id %q]", len(text), exec.CallID)
	} else {
		exec.Result = text
	}
	if e.def.Untrusted && failure == nil {
		exec.Result = security.WrapUntrusted(exec.ToolID, exec.Result)
	}
	// A cancelled run must still learn how its last calls ended.
	wctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	if err := x.store.FinishExecution(wctx, lease, exec); err != nil {
		return Outcome{}, err
	}
	return x.outcome(exec), nil
}

func (x *Executor) outcome(e Execution) Outcome {
	return Outcome{ToolID: e.ToolID, Status: e.Status, Kind: e.ErrorKind, Text: e.Result, Digest: e.ArgsDigest}
}

// reject answers a call that never became an execution.
func (x *Executor) reject(r Request, err error) Outcome {
	kind, text := describe(err, "")
	return Outcome{ToolID: r.Call.Name, Status: StatusFailed, Kind: kind, Text: text, Digest: digest(r.Call.Name, []byte(r.Call.Arguments))}
}

// describe renders an error as the JSON object the model reads.
func describe(err error, output string) (kind, text string) {
	kind = KindFailed
	var f *Failure
	switch {
	case errors.As(err, &f):
		kind = f.Kind
	case errors.Is(err, apperr.ErrNotFound):
		kind = KindNotFound
	case errors.Is(err, apperr.ErrConflict):
		kind = KindConflict
	case errors.Is(err, apperr.ErrInvalid):
		kind = KindInvalidArguments
	case errors.Is(err, apperr.ErrForbidden):
		kind = KindDenied
	case errors.Is(err, apperr.ErrUnavailable):
		kind = KindUnavailable
	}
	body := map[string]string{"error": err.Error(), "kind": kind}
	if output != "" {
		body["output"] = output
	}
	b, _ := json.Marshal(body) // a map of strings always encodes
	return kind, string(b)
}

// clip keeps the start and the end of a long text, cutting at line breaks when one is near.
func clip(s string, limit int) (string, bool) {
	if len(s) <= limit {
		return s, false
	}
	head, tail := limit*2/3, limit/3
	for head > 0 && !utf8.RuneStart(s[head]) {
		head--
	}
	from := len(s) - tail
	for from < len(s) && !utf8.RuneStart(s[from]) {
		from++
	}
	if i := strings.LastIndexByte(s[:head], '\n'); i > head*3/4 {
		head = i
	}
	return s[:head] + fmt.Sprintf("\n\n[… %d bytes omitted …]\n\n", from-head) + s[from:], true
}

func (x *Executor) audit(ctx context.Context, r Request, action, target string, detail any) {
	if err := x.store.Audit(ctx, r.Principal.UserID, "agent", action, target, detail); err != nil {
		x.log.ErrorContext(ctx, "audit failed", "action", action, "err", err)
	}
}
