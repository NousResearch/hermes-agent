package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/contextwindow"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// pass is the state of one execution pass.
type pass struct {
	engine    *Engine
	run       conversation.Run
	lease     conversation.Lease
	session   conversation.Session
	principal permissions.Principal
	messages  []conversation.Message
	specs     []llm.ToolDef
	guard     *guard
	recorded  map[string]bool // calls known to the executor before this pass; true when finished
	callIDs   map[string]bool
	started   time.Time
	log       *slog.Logger

	invalid      int // consecutive answers whose calls were all invalid
	recoveries   int // consecutive notices asking the model to go on
	overflows    int
	noCompaction int // context size below which compaction is not worth another try
	// What the provider counted for the first known messages; the rest is estimated.
	knownTokens, knownMessages int
}

func (p *pass) active() time.Duration { return p.run.Active + time.Since(p.started) }

func (p *pass) execute(ctx context.Context) (conversation.PassEnd, error) {
	if p.run.CancelRequested {
		return conversation.PassEnd{Status: conversation.RunCancelled, StopReason: StopCancelled}, nil
	}
	if p.run.Attempts > p.engine.cfg.MaxAttempts {
		return failed(StopAttempts, "the run was interrupted too many times without progress"), nil
	}
	ctx, cancel := context.WithTimeoutCause(ctx, max(0, p.engine.cfg.RunTimeout-p.run.Active), errTimeout)
	defer cancel()
	end, err := p.steps(ctx)
	if cause := context.Cause(ctx); cause != nil && !end.Status.Final() {
		switch {
		case errors.Is(cause, errCancelled):
			return conversation.PassEnd{Status: conversation.RunCancelled, StopReason: StopCancelled}, nil
		case errors.Is(cause, errTimeout):
			return failed(StopTimeout, fmt.Sprintf("stopped after %s of work", p.engine.cfg.RunTimeout)), nil
		case errors.Is(cause, apperr.ErrLeaseLost):
			return end, cause
		default: // the process is shutting down
			return requeued(), nil
		}
	}
	if errors.Is(err, errSlice) {
		return requeued(), nil
	}
	return end, err
}

func requeued() conversation.PassEnd {
	return conversation.PassEnd{Status: conversation.RunQueued, StopReason: StopSlice, Voluntary: true}
}

func failed(reason, message string) conversation.PassEnd {
	return conversation.PassEnd{Status: conversation.RunFailed, StopReason: reason, Error: message}
}

func (p *pass) load(ctx context.Context) error {
	st := p.engine.Store
	var err error
	if p.session, err = st.Session(ctx, p.run.SessionID); err != nil {
		return err
	}
	user, err := st.User(ctx, p.run.UserID)
	if err != nil {
		return err
	}
	p.principal = permissions.Principal{UserID: p.run.UserID, SessionID: p.session.ID, RunID: p.run.ID, Attended: p.session.Attended, Depth: p.session.Depth,
		// The session keeps what it was given; a permission revoked since then is gone anyway.
		Permissions: permissions.Intersect(p.session.Permissions, user.Permissions)}
	if p.messages, err = st.ActiveMessages(ctx, p.session.ID); err != nil {
		return err
	}
	executions, err := st.Executions(ctx, p.run.ID)
	if err != nil {
		return err
	}
	p.specs = p.engine.Registry.Specs(p.session.Tools)
	p.guard = newGuard(func(id string) permissions.Effect {
		d, _ := p.engine.Registry.Definition(id)
		return d.Effect
	})
	p.recorded, p.callIDs = map[string]bool{}, map[string]bool{}
	for _, x := range executions {
		p.callIDs[x.CallID] = true
		p.recorded[x.CallID] = x.FinishedAt != nil
		if x.FinishedAt != nil {
			p.guard.record(tools.Outcome{ToolID: x.ToolID, Status: x.Status, Text: x.Result, Digest: x.ArgsDigest})
		}
	}
	for _, m := range p.messages {
		for _, c := range m.ToolCalls {
			p.callIDs[c.ID] = true
		}
	}
	return nil
}

// steps drives the run until it ends or pauses.
func (p *pass) steps(ctx context.Context) (conversation.PassEnd, error) {
	if err := p.load(ctx); err != nil {
		return conversation.PassEnd{}, err
	}
	p.event(ctx, "run_status", map[string]any{"status": conversation.RunRunning})
	for {
		if err := context.Cause(ctx); err != nil {
			return conversation.PassEnd{}, err
		}
		if s := p.engine.cfg.Slice; s > 0 && time.Since(p.started) >= s {
			return conversation.PassEnd{}, errSlice
		}
		if calls := p.pending(); len(calls) > 0 {
			end, err := p.answer(ctx, calls)
			if err != nil || end.Status != "" {
				return end, err
			}
			continue
		}
		inputs, err := p.engine.Store.TakeInputs(ctx, p.lease)
		if err != nil {
			return conversation.PassEnd{}, err
		}
		p.messages = append(p.messages, inputs...)
		if last := p.last(); last.Role == llm.RoleAssistant && last.RunID == p.run.ID {
			if reason := p.closedBy(); reason != "" {
				return limitReached(reason), nil
			}
			return conversation.PassEnd{Status: conversation.RunSucceeded, StopReason: StopCompleted}, nil
		}
		if reason := p.exhausted(); reason != "" {
			return p.close(ctx, reason)
		}
		if err := p.recall(ctx); err != nil {
			return conversation.PassEnd{}, err
		}
		if end, err := p.think(ctx); err != nil || end.Status != "" {
			return end, err
		}
	}
}

func (p *pass) last() conversation.Message { return p.messages[len(p.messages)-1] }

// pending returns the calls of the last answer when they have no results yet. Results are stored
// together, so either all are there or none.
func (p *pass) pending() []llm.ToolCall {
	if last := p.last(); last.Role == llm.RoleAssistant {
		return last.ToolCalls
	}
	return nil
}

func (p *pass) exhausted() string {
	switch {
	case p.run.Iterations >= p.run.MaxIterations:
		return StopIterations
	case p.run.InputTokens+p.run.OutputTokens >= p.run.TokenBudget:
		return StopTokens
	default:
		return ""
	}
}

// recall attaches relevant memories to the message that started the run, once.
func (p *pass) recall(ctx context.Context) error {
	last := &p.messages[len(p.messages)-1]
	if p.engine.Recaller == nil || !slices.Contains(p.principal.Permissions, permissions.MemoryRead) || p.run.Iterations > 0 || last.Role != llm.RoleUser || last.Kind != conversation.KindMessage || last.Context != "" {
		return nil
	}
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	text, err := p.engine.Recaller.Recall(rctx, p.run.UserID, last.Content)
	if err != nil {
		p.log.WarnContext(ctx, "memory recall failed; going on without it", "err", err)
		return nil
	}
	if text == "" {
		return nil
	}
	if err := p.engine.Store.SetMessageContext(ctx, p.lease, last.ID, text); err != nil {
		return err
	}
	last.Context = text
	return nil
}

// think runs one inference and stores its answer. A set status ends the run.
func (p *pass) think(ctx context.Context) (conversation.PassEnd, error) {
	if err := p.fit(ctx, false); err != nil {
		return conversation.PassEnd{}, err
	}
	resp, err := p.infer(ctx, llm.ToolAuto)
	if llm.KindOf(err) == llm.ErrContextOverflow && p.overflows < 2 {
		p.overflows++
		p.log.InfoContext(ctx, "the provider refused the context size; compacting")
		if err := p.fit(ctx, true); err != nil {
			return conversation.PassEnd{}, err
		}
		return conversation.PassEnd{}, nil
	}
	if err != nil {
		return providerFailure(ctx, err)
	}
	p.overflows = 0
	return p.accept(ctx, resp)
}

func providerFailure(ctx context.Context, err error) (conversation.PassEnd, error) {
	if cause := context.Cause(ctx); cause != nil {
		return conversation.PassEnd{}, cause
	}
	switch kind := llm.KindOf(err); kind {
	case "":
		return conversation.PassEnd{}, err
	case llm.ErrContextOverflow:
		return failed(StopOverflow, "the conversation does not fit in the model's context, even compacted"), nil
	default:
		return failed(StopProvider+":"+string(kind), security.RedactSecrets(err.Error())), nil
	}
}

func (p *pass) infer(ctx context.Context, choice llm.ToolChoice) (*llm.Response, error) {
	req := llm.Request{System: p.session.SystemPrompt, Tools: p.specs, ToolChoice: choice, Effort: p.engine.cfg.Effort, MaxTokens: p.engine.cfg.MaxTokens}
	for _, m := range p.messages {
		req.Messages = append(req.Messages, m.ForModel())
	}
	ctx, span := observability.Tracer().Start(ctx, "llm.inference")
	defer span.End()
	if s := p.engine.cfg.Slice; s > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeoutCause(ctx, time.Until(p.started.Add(s)), errSlice)
		defer cancel()
	}
	start := time.Now()
	resp, err := p.engine.Provider.Complete(ctx, req, func(ev llm.StreamEvent) {
		p.engine.Broker.Publish(p.run.ID, Delta{Type: deltaTypes[ev.Kind], Text: ev.Text})
	})
	if err != nil {
		if errors.Is(context.Cause(ctx), errSlice) {
			return nil, errSlice
		}
		return nil, err
	}
	p.engine.Metrics.InferenceSec.Record(ctx, time.Since(start).Seconds(), metric.WithAttributes(attribute.String("provider", resp.Provider), attribute.String("model", resp.Model)))
	if resp.Usage.Total() == 0 { // the budget must hold even when the provider does not count
		resp.Usage.Input = int64(contextwindow.Estimate(p.session.SystemPrompt) + p.specTokens() + contextwindow.EstimateMessages(p.messages))
		resp.Usage.Output = int64(contextwindow.Estimate(resp.Message.Content) + contextwindow.Estimate(resp.Message.Reasoning))
	}
	p.count(ctx, resp.Usage)
	span.SetAttributes(attribute.String("llm.provider", resp.Provider), attribute.String("llm.model", resp.Model), attribute.Int64("llm.input_tokens", resp.Usage.Input), attribute.Int64("llm.output_tokens", resp.Usage.Output))
	return resp, nil
}

func (p *pass) count(ctx context.Context, u llm.Usage) {
	p.run.InputTokens += u.Input
	p.run.OutputTokens += u.Output
	p.engine.Metrics.Tokens.Add(ctx, u.Input, metric.WithAttributes(attribute.String("kind", "input")))
	p.engine.Metrics.Tokens.Add(ctx, u.Output, metric.WithAttributes(attribute.String("kind", "output")))
}

// accept stores an answer and decides what an unusual one means.
func (p *pass) accept(ctx context.Context, resp *llm.Response) (conversation.PassEnd, error) {
	p.run.Iterations++
	m := conversation.Message{SessionID: p.session.ID, RunID: p.run.ID, Role: llm.RoleAssistant, Content: resp.Message.Content, Reasoning: resp.Message.Reasoning}
	notice := ""
	switch {
	case resp.Finish == llm.FinishFilter:
		if err := p.save(ctx); err != nil {
			return conversation.PassEnd{}, err
		}
		return failed(StopFiltered, "the provider's content filter stopped the answer"), nil
	case resp.Finish == llm.FinishLength && len(resp.Message.ToolCalls) > 0:
		// The arguments may be cut in a way that still parses. Nothing of this answer runs.
		notice = "[system notice] Your answer reached the output limit before its tool calls were complete, so none of them ran. Do the work in smaller steps, for example by writing a long file in parts."
	case resp.Finish == llm.FinishLength:
		notice = "[system notice] Your answer reached the output limit. Continue exactly where it stopped, without repeating anything."
	case len(resp.Message.ToolCalls) == 0 && strings.TrimSpace(m.Content) == "":
		notice = "[system notice] Your last answer was empty. Give the user your answer now, or call a tool."
	default:
		m.ToolCalls = p.normalise(resp.Message.ToolCalls)
	}
	if notice != "" && strings.TrimSpace(m.Content) == "" {
		m.Content = "(no visible answer)"
	}
	stored := []conversation.Message{m}
	if notice != "" {
		stored = append(stored, p.notice(notice))
	}
	if err := p.save(ctx, stored...); err != nil {
		return conversation.PassEnd{}, err
	}
	p.knownTokens, p.knownMessages = int(resp.Usage.Input+resp.Usage.Output-resp.Usage.Reasoning), len(p.messages)
	if notice == "" {
		p.recoveries = 0
	} else if p.recoveries++; p.recoveries > maxRecoveryNotices {
		return failed(StopEmpty, "the model kept returning empty or cut answers"), nil
	}
	return conversation.PassEnd{}, nil
}

func (p *pass) notice(text string) conversation.Message {
	return conversation.Message{SessionID: p.session.ID, RunID: p.run.ID, Role: llm.RoleUser, Kind: conversation.KindNotice, Content: text}
}

// normalise gives every call an ID that is unique in the conversation. Some providers restart their
// numbering on each answer, and the ID is the key that prevents a call from running twice.
func (p *pass) normalise(calls []llm.ToolCall) []llm.ToolCall {
	for i, c := range calls {
		if c.ID == "" || p.callIDs[c.ID] {
			calls[i].ID = "call_" + strings.ReplaceAll(uuid.NewString(), "-", "")[:24]
		}
		p.callIDs[calls[i].ID] = true
		calls[i].Arguments = strings.ReplaceAll(c.Arguments, "\x00", "")
	}
	return calls
}

// save stores the counters and the messages the inference produced.
func (p *pass) save(ctx context.Context, msgs ...conversation.Message) error {
	saved, err := p.engine.Store.SaveProgress(ctx, p.lease, conversation.Progress{Iterations: p.run.Iterations, InputTokens: p.run.InputTokens,
		OutputTokens: p.run.OutputTokens, Active: p.active(), Messages: msgs})
	if err != nil {
		return err
	}
	p.messages = append(p.messages, saved...)
	for _, m := range saved {
		if m.Role == llm.RoleAssistant {
			p.event(ctx, "message", map[string]any{"message_id": m.ID, "content": m.Content, "tool_calls": len(m.ToolCalls)})
		}
	}
	return nil
}

func (p *pass) append(ctx context.Context, msgs ...conversation.Message) error {
	saved, err := p.engine.Store.AppendMessages(ctx, p.lease, msgs)
	p.messages = append(p.messages, saved...)
	return err
}

// close asks for a final report, without tools, when the run is out of budget.
func (p *pass) close(ctx context.Context, reason string) (conversation.PassEnd, error) {
	text := closingNotice(reason)
	if p.last().Kind != conversation.KindNotice || p.last().Content != text {
		if err := p.append(ctx, p.notice(text)); err != nil {
			return conversation.PassEnd{}, err
		}
	}
	resp, err := p.infer(ctx, llm.ToolNone)
	if err != nil {
		if context.Cause(ctx) != nil || errors.Is(err, errSlice) {
			return conversation.PassEnd{}, err
		}
		p.log.WarnContext(ctx, "no closing report", "err", err)
		return limitReached(reason), nil
	}
	content := strings.TrimSpace(resp.Message.Content)
	if content == "" {
		content = "I reached the " + limitNames[reason] + " limit of this run before finishing."
	}
	p.run.Iterations++
	if err := p.save(ctx, conversation.Message{SessionID: p.session.ID, RunID: p.run.ID, Role: llm.RoleAssistant, Content: content}); err != nil {
		return conversation.PassEnd{}, err
	}
	return limitReached(reason), nil
}

var limitNames = map[string]string{StopIterations: "step", StopTokens: "token"}

func limitReached(reason string) conversation.PassEnd {
	return failed(reason, "the "+limitNames[reason]+" limit was reached")
}

func closingNotice(reason string) string {
	return fmt.Sprintf("[system notice] The %s limit of this run was reached and tools are off. Tell the user what was done, what was found and what is still missing.", limitNames[reason])
}

// closedBy tells a closing report from an ordinary answer, for a run interrupted right after it.
func (p *pass) closedBy() string {
	if len(p.messages) < 2 {
		return ""
	}
	before := p.messages[len(p.messages)-2]
	for reason := range limitNames {
		if before.RunID == p.run.ID && before.Kind == conversation.KindNotice && before.Content == closingNotice(reason) {
			return reason
		}
	}
	return ""
}

func (p *pass) specTokens() int {
	n := 0
	for _, s := range p.specs {
		n += contextwindow.Estimate(s.Description) + contextwindow.Estimate(string(s.Parameters)) + 8
	}
	return n
}

// contextTokens is the size of the next request: what the provider counted, plus an estimate of what
// came after.
func (p *pass) contextTokens() int {
	if p.knownTokens > 0 && p.knownMessages <= len(p.messages) {
		return p.knownTokens + contextwindow.EstimateMessages(p.messages[p.knownMessages:])
	}
	return contextwindow.Estimate(p.session.SystemPrompt) + p.specTokens() + contextwindow.EstimateMessages(p.messages)
}

// fit compacts the transcript when it is close to the limit. A failed summary leaves everything as
// it was: there is still room, and the provider has the last word.
func (p *pass) fit(ctx context.Context, force bool) error {
	size, limit := p.contextTokens(), p.engine.Compactor.Threshold()
	if !force && (size < limit || size < p.noCompaction) {
		return nil
	}
	fixed := contextwindow.Estimate(p.session.SystemPrompt) + p.specTokens()
	target := max(1_000, limit/2-fixed)
	if force {
		target = max(1_000, min(target, contextwindow.EstimateMessages(p.messages)/2))
	}
	out, err := p.engine.Compactor.Compact(ctx, p.session.ID, p.run.ID, p.messages, target)
	p.count(ctx, out.Usage)
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			return cause
		}
		p.noCompaction = size + limit/10
		p.log.WarnContext(ctx, "compaction failed; going on with the full transcript", "err", err)
		return nil
	}
	user, err := p.engine.Store.User(ctx, p.run.UserID)
	if err != nil {
		return err
	}
	if out.Change.SystemPrompt, err = p.engine.Prompt.Build(ctx, user, p.session); err != nil {
		return err
	}
	if err := p.engine.Store.Compact(ctx, p.lease, out.Change); err != nil {
		return err
	}
	if p.messages, err = p.engine.Store.ActiveMessages(ctx, p.session.ID); err != nil {
		return err
	}
	p.session.SystemPrompt = out.Change.SystemPrompt
	p.knownTokens, p.knownMessages = 0, 0
	p.log.InfoContext(ctx, "context compacted", "before", out.Before, "after", out.After, "summarised", out.Summarised)
	p.event(ctx, "compacted", map[string]any{"tokens_before": out.Before, "tokens_after": out.After, "summarised": out.Summarised})
	return nil
}

// answer runs the calls of the last answer and stores one result for each, in order.
func (p *pass) answer(ctx context.Context, calls []llm.ToolCall) (conversation.PassEnd, error) {
	requests := make([]tools.Request, len(calls))
	plans := make([]tools.Plan, len(calls))
	invalid := 0
	for i, c := range calls {
		requests[i] = tools.Request{Call: c, Allowed: p.session.Tools, Principal: p.principal, Lease: p.lease}
		if plans[i] = p.engine.Executor.Plan(requests[i]); !plans[i].Valid {
			invalid++
		}
	}
	outcomes := make([]tools.Outcome, len(calls))
	skip := make([]bool, len(calls))
	for i, plan := range plans {
		if _, known := p.recorded[calls[i].ID]; known {
			continue // the executor already has the last word on this call
		}
		if invalid > 0 && plan.Valid && plan.Concurrency != tools.Shared {
			// The model wrote the batch as one plan and part of it is broken. Reads are harmless; anything
			// else waits for a corrected plan.
			outcomes[i], skip[i] = refusal(plan, tools.KindInvalidArguments, "not run, because another call of the same batch was invalid. Fix that call and send this one again"), true
		} else if why, blocked := p.guard.blocked(plan.Digest); blocked {
			outcomes[i], skip[i] = refusal(plan, tools.KindRepeated, why), true
		}
	}
	for _, segment := range segments(plans) {
		if err := p.runSegment(ctx, segment, requests, skip, outcomes); err != nil {
			var need *tools.ApprovalRequired
			if errors.As(err, &need) {
				return conversation.PassEnd{Status: conversation.RunWaitingApproval, StopReason: StopApproval}, nil
			}
			return conversation.PassEnd{}, err
		}
	}
	return p.storeResults(ctx, calls, plans, outcomes, invalid)
}

func refusal(plan tools.Plan, kind, why string) tools.Outcome {
	text, _ := json.Marshal(map[string]string{"error": why, "kind": kind})
	return tools.Outcome{ToolID: plan.ToolID, Status: tools.StatusFailed, Kind: kind, Text: string(text), Digest: plan.Digest}
}

func (p *pass) storeResults(ctx context.Context, calls []llm.ToolCall, plans []tools.Plan, outcomes []tools.Outcome, invalid int) (conversation.PassEnd, error) {
	results := make([]conversation.Message, len(calls))
	stuck := ""
	for i, c := range calls {
		text := outcomes[i].Text
		if plans[i].Valid && !p.recorded[c.ID] && outcomes[i].Kind != tools.KindInvalidArguments {
			warning, stop := p.guard.record(outcomes[i])
			text += warning
			if stop {
				stuck = outcomes[i].ToolID
			}
		}
		results[i] = conversation.Message{SessionID: p.session.ID, RunID: p.run.ID, Role: llm.RoleTool, Content: text, ToolCallID: c.ID, ToolName: c.Name}
	}
	if err := p.append(ctx, results...); err != nil {
		return conversation.PassEnd{}, err
	}
	if stuck != "" && !p.session.Attended {
		return failed(StopStuck, fmt.Sprintf("%s failed %d times in a row", stuck, stopFailures)), nil
	}
	if invalid < len(calls) {
		p.invalid = 0
	} else if p.invalid++; p.invalid >= maxInvalidAnswers {
		return failed(StopMalformed, "the model kept sending invalid tool calls"), nil
	}
	return conversation.PassEnd{}, nil
}

// runSegment runs calls in parallel. When one waits for approval the others still finish, and their
// results are reused after the decision.
func (p *pass) runSegment(ctx context.Context, segment []int, requests []tools.Request, skip []bool, outcomes []tools.Outcome) error {
	slots := make(chan struct{}, p.engine.cfg.MaxParallel)
	errs := make([]error, len(segment))
	var wg sync.WaitGroup
	for n, i := range segment {
		if skip[i] {
			continue
		}
		slots <- struct{}{}
		wg.Go(func() {
			defer func() { <-slots }()
			outcomes[i], errs[n] = p.call(ctx, requests[i])
		})
	}
	wg.Wait()
	var waiting error
	for _, err := range errs {
		var need *tools.ApprovalRequired
		if errors.As(err, &need) {
			waiting = err
		} else if err != nil {
			return err
		}
	}
	return waiting
}

func (p *pass) call(ctx context.Context, r tools.Request) (tools.Outcome, error) {
	finished, known := p.recorded[r.Call.ID]
	if !known {
		p.event(ctx, "tool_started", map[string]any{"call_id": r.Call.ID, "tool": r.Call.Name, "arguments": preview(r.Call.Arguments)})
	}
	out, err := p.engine.Executor.Run(ctx, r)
	var need *tools.ApprovalRequired
	switch {
	case errors.As(err, &need):
		p.event(ctx, "approval_required", need.Approval)
	case err == nil && !finished:
		p.event(ctx, "tool_finished", map[string]any{"call_id": r.Call.ID, "tool": out.ToolID, "status": out.Status, "error_kind": out.Kind, "result": preview(out.Text)})
	}
	return out, err
}

func preview(s string) string {
	s = security.RedactSecrets(s)
	if len(s) > 500 {
		return strings.ToValidUTF8(s[:500], "") + "…"
	}
	return s
}

// event stores a durable event and wakes local listeners. History is a convenience: failing to write
// it does not stop the work.
func (p *pass) event(ctx context.Context, kind string, data any) {
	if err := p.engine.Store.AppendEvent(ctx, p.run.ID, kind, data); err != nil {
		if ctx.Err() == nil {
			p.log.WarnContext(ctx, "could not store an event", "type", kind, "err", err)
		}
		return
	}
	p.engine.Broker.Signal(p.run.ID)
}
