package agent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/contextwindow"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/observability"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/repository/postgres"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/testdb"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

func TestMain(m *testing.M) { testdb.Main(m) }

// model answers with a script; each step sees the request it answers.
type model struct {
	mu    sync.Mutex
	steps []func(llm.Request) (*llm.Response, error)
	seen  []llm.Request
	block func(context.Context) error
}

func (*model) Name() string { return "script" }
func (m *model) Complete(ctx context.Context, r llm.Request, on llm.StreamFunc) (*llm.Response, error) {
	m.mu.Lock()
	n := len(m.seen)
	m.seen = append(m.seen, r)
	var step func(llm.Request) (*llm.Response, error)
	if n < len(m.steps) {
		step = m.steps[n]
	}
	m.mu.Unlock()
	if m.block != nil {
		if err := m.block(ctx); err != nil {
			return nil, err
		}
	}
	if step == nil {
		return nil, fmt.Errorf("the script has no step %d", n)
	}
	resp, err := step(r)
	if err == nil && resp.Message.Content != "" {
		on.Emit(llm.EventText, resp.Message.Content)
	}
	return resp, err
}

func say(text string) func(llm.Request) (*llm.Response, error) {
	return func(llm.Request) (*llm.Response, error) {
		return &llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: text}, Finish: llm.FinishStop, Usage: llm.Usage{Input: 100, Output: 10}}, nil
	}
}

// call asks for tools: name and arguments, alternating. All IDs are "0", as some providers do.
func call(pairs ...string) func(llm.Request) (*llm.Response, error) {
	return func(llm.Request) (*llm.Response, error) {
		var calls []llm.ToolCall
		for i := 0; i < len(pairs); i += 2 {
			calls = append(calls, llm.ToolCall{ID: "0", Name: pairs[i], Arguments: pairs[i+1]})
		}
		return &llm.Response{Message: llm.Message{Role: llm.RoleAssistant, ToolCalls: calls}, Finish: llm.FinishToolCalls, Usage: llm.Usage{Input: 100, Output: 10}}, nil
	}
}

type tool struct {
	def tools.Definition
	run func(context.Context, tools.Call) (tools.Result, error)
}

func (t tool) Definition() tools.Definition { return t.def }
func (t tool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	return t.run(ctx, c)
}

func define(id string, effect permissions.Effect, run func(context.Context, tools.Call) (tools.Result, error)) tool {
	mode := tools.Exclusive
	if effect == permissions.Read {
		mode = tools.Shared
	}
	return tool{tools.Definition{ID: id, Description: id, Effect: effect, Location: tools.Local, Concurrency: mode,
		Parameters: `{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false}`}, run}
}

type world struct {
	t      *testing.T
	store  *postgres.Store
	engine *agent.Engine
	model  *model
	user   identity.User
	sess   conversation.Session
	broker *agent.Broker
}

type setup struct {
	cfg        agent.Config
	window     int
	unattended bool
	tools      []tools.Tool
	recaller   agent.Recaller
}

func build(t *testing.T, s setup, steps ...func(llm.Request) (*llm.Response, error)) *world {
	t.Helper()
	w := &world{t: t, store: testdb.New(t), model: &model{steps: steps}, broker: agent.NewBroker()}
	var err error
	if w.user, err = identity.NewService(w.store).CreateUser(t.Context(), "Ana", permissions.Defaults()); err != nil {
		t.Fatal(err)
	}
	reg := tools.NewRegistry()
	if err := reg.Register(s.tools...); err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	metrics, _ := observability.NewMetrics()
	prompt := &agent.PromptBuilder{Name: "Jarvis", Now: time.Now}
	c := s.cfg
	c.Owner = "test"
	if c.Lease == 0 {
		c.Lease = 5 * time.Second
	}
	if c.RunTimeout == 0 {
		c.RunTimeout = time.Minute
	}
	c.MaxParallel = 4
	if s.window == 0 {
		s.window = 1_000_000
	}
	w.engine = agent.New(agent.Deps{Store: w.store, Provider: w.model, Registry: reg, Prompt: prompt, Broker: w.broker, Log: log, Metrics: metrics, Recaller: s.recaller,
		Executor:  tools.NewExecutor(reg, w.store, time.Hour, log, metrics),
		Compactor: &contextwindow.Compactor{Provider: w.model, Window: s.window}}, c)
	f := &agent.SessionFactory{Registry: reg, Prompt: prompt}
	if w.sess, err = f.New(t.Context(), w.user, agent.SessionOptions{Kind: conversation.Interactive, Attended: !s.unattended, Permissions: w.user.Permissions}); err != nil {
		t.Fatal(err)
	}
	if w.sess, err = w.store.CreateSession(t.Context(), w.sess); err != nil {
		t.Fatal(err)
	}
	return w
}

func (w *world) start(message string, limits ...int64) conversation.Run {
	w.t.Helper()
	n := conversation.NewRun{ID: uuid.New(), SessionID: w.sess.ID, UserID: w.user.ID, Message: message, MaxIterations: 20, TokenBudget: 1_000_000}
	if len(limits) > 0 {
		n.MaxIterations = int(limits[0])
	}
	if len(limits) > 1 {
		n.TokenBudget = limits[1]
	}
	run, _, err := w.store.CreateRun(w.t.Context(), n)
	if err != nil {
		w.t.Fatal(err)
	}
	return run
}

func (w *world) pass(run conversation.Run, status conversation.RunStatus, reason string) conversation.Run {
	w.t.Helper()
	out, err := w.engine.RunNow(w.t.Context(), run.ID)
	if err != nil {
		w.t.Fatal(err)
	}
	if out.Status != status || out.StopReason != reason {
		w.t.Fatalf("run ended as %s (%s: %s), want %s (%s)", out.Status, out.StopReason, out.Error, status, reason)
	}
	return out
}

func (w *world) messages() []conversation.Message {
	w.t.Helper()
	m, err := w.store.ActiveMessages(w.t.Context(), w.sess.ID)
	if err != nil {
		w.t.Fatal(err)
	}
	return m
}

func (w *world) last() string { m := w.messages(); return m[len(m)-1].Content }

func (w *world) eventTypes(run conversation.Run) string {
	w.t.Helper()
	events, err := w.store.Events(w.t.Context(), run.ID, 0, 1000)
	if err != nil {
		w.t.Fatal(err)
	}
	var out []string
	for i, e := range events {
		if e.Seq != int64(i+1) {
			w.t.Errorf("event %d has seq %d", i, e.Seq)
		}
		out = append(out, e.Type)
	}
	return strings.Join(out, " ")
}

func text(s string) (tools.Result, error) { return tools.Text(s), nil }

func TestMultiStepRunWithParallelReads(t *testing.T) {
	t.Parallel()
	var together, peak atomic.Int32
	read := define("test.read", permissions.Read, func(_ context.Context, c tools.Call) (tools.Result, error) {
		peak.Store(max(peak.Load(), together.Add(1)))
		defer together.Add(-1)
		time.Sleep(100 * time.Millisecond)
		var a struct{ X string }
		_ = c.Bind(&a)
		return text("read " + a.X)
	})
	w := build(t, setup{tools: []tools.Tool{read}},
		call("test_read", `{"x":"a"}`, "test_read", `{"x":"b"}`, "test_read", `{"x":"c"}`),
		func(r llm.Request) (*llm.Response, error) {
			var got []string
			for _, m := range r.Messages {
				if m.Role == llm.RoleTool {
					got = append(got, m.ToolCallID+"="+m.Content)
				}
			}
			ids := r.Messages[1].ToolCalls
			want := []string{ids[0].ID + "=read a", ids[1].ID + "=read b", ids[2].ID + "=read c"}
			if strings.Join(got, ";") != strings.Join(want, ";") || ids[0].ID == ids[1].ID {
				t.Errorf("results %v, want %v", got, want)
			}
			return call("test_read", `{"x":"d"}`)(r)
		},
		say("done"))
	deltas, unsubscribe := w.broker.Subscribe(uuid.Nil)
	unsubscribe()
	if len(deltas) != 0 {
		t.Error("unexpected delta")
	}
	run := w.start("go")
	out := w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	if out.Iterations != 3 || out.InputTokens != 300 || out.OutputTokens != 30 || peak.Load() < 2 {
		t.Errorf("run %+v, peak %d", out, peak.Load())
	}
	if w.last() != "done" {
		t.Errorf("last message %q", w.last())
	}
	if w.model.seen[0].System != w.model.seen[2].System || len(w.model.seen[2].Tools) != 1 {
		t.Error("the prompt prefix changed during the run")
	}
	want := "run_status message tool_started tool_started tool_started tool_finished tool_finished tool_finished message tool_started tool_finished message run_status"
	if got := w.eventTypes(run); len(strings.Fields(got)) != len(strings.Fields(want)) || !strings.HasSuffix(got, "message run_status") {
		t.Errorf("events: %s", got)
	}
}

func TestApprovalSurvivesTheProcess(t *testing.T) {
	t.Parallel()
	var ran atomic.Int32
	write := define("test.write", permissions.Write, func(_ context.Context, c tools.Call) (tools.Result, error) {
		ran.Add(1)
		return text("wrote " + string(c.Args))
	})
	read := define("test.read", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) { return text("r") })
	steps := []func(llm.Request) (*llm.Response, error){call("test_read", `{}`, "test_write", `{"x":"1"}`), say("finished"), call("test_write", `{"x":"2"}`), say("ok, not doing it")}
	w := build(t, setup{tools: []tools.Tool{write, read}}, steps...)
	run := w.start("write it")
	w.pass(run, conversation.RunWaitingApproval, agent.StopApproval)
	if ran.Load() != 0 {
		t.Fatal("ran without approval")
	}
	if _, err := w.engine.RunNow(t.Context(), run.ID); !errors.Is(err, apperr.ErrConflict) {
		t.Errorf("a waiting run was taken: %v", err)
	}
	pending, err := w.store.Approvals(t.Context(), w.user.ID, permissions.Pending)
	if err != nil || len(pending) != 1 || string(pending[0].Arguments) != `{"x": "1"}` {
		t.Fatalf("pending %+v err %v", pending, err)
	}
	if _, err := w.store.DecideApproval(t.Context(), uuid.New(), pending[0].ID, permissions.Approved, ""); !errors.Is(err, apperr.ErrNotFound) {
		t.Errorf("another user decided: %v", err)
	}
	if _, err := w.store.DecideApproval(t.Context(), w.user.ID, pending[0].ID, permissions.Approved, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := w.store.DecideApproval(t.Context(), w.user.ID, pending[0].ID, permissions.Denied, ""); !errors.Is(err, apperr.ErrConflict) {
		t.Errorf("second decision: %v", err)
	}
	w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	if ran.Load() != 1 {
		t.Errorf("ran %d times", ran.Load())
	}

	// Same tool, new arguments: the old approval does not count, and a refusal reaches the model.
	run = w.start("again")
	w.pass(run, conversation.RunWaitingApproval, agent.StopApproval)
	pending, _ = w.store.Approvals(t.Context(), w.user.ID, permissions.Pending)
	if _, err := w.store.DecideApproval(t.Context(), w.user.ID, pending[0].ID, permissions.Denied, "use x=3"); err != nil {
		t.Fatal(err)
	}
	w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	msgs := w.messages()
	if refusal := msgs[len(msgs)-2].Content; ran.Load() != 1 || !strings.Contains(refusal, "use x=3") || !strings.Contains(refusal, `"kind":"denied"`) {
		t.Errorf("ran %d, refusal %s", ran.Load(), refusal)
	}
}

func TestUnattendedNeverWaits(t *testing.T) {
	t.Parallel()
	write := define("test.write", permissions.Write, func(context.Context, tools.Call) (tools.Result, error) {
		t.Error("ran without approval")
		return text("")
	})
	w := build(t, setup{unattended: true, tools: []tools.Tool{write}}, call("test_write", `{}`), say("could not"))
	w.pass(w.start("x"), conversation.RunSucceeded, agent.StopCompleted)
	if a, _ := w.store.Approvals(t.Context(), w.user.ID, ""); len(a) != 0 {
		t.Errorf("approvals %+v", a)
	}
}

// TestCrashDuringACall simulates a process that died while a tool was running.
func TestCrashDuringACall(t *testing.T) {
	t.Parallel()
	for name, tc := range map[string]struct {
		idempotent bool
		runs       int32
		result     string
	}{
		"side effect is not repeated": {false, 0, "unknown_outcome"},
		"idempotent call is repeated": {true, 1, "sent"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var ran atomic.Int32
			send := define("test.send", permissions.Write, func(context.Context, tools.Call) (tools.Result, error) { ran.Add(1); return text("sent") })
			send.def.Idempotent = tc.idempotent
			w := build(t, setup{tools: []tools.Tool{send}}, say("checked"))
			run := w.start("send")
			held, err := w.store.AcquireRun(t.Context(), run.ID, "dead process", 50*time.Millisecond)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := w.store.SaveProgress(t.Context(), held.Lease(), conversation.Progress{Iterations: 1, Messages: []conversation.Message{
				{SessionID: w.sess.ID, RunID: run.ID, Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "test_send", Arguments: `{}`}}}}}); err != nil {
				t.Fatal(err)
			}
			plan := w.engine.Executor.Plan(tools.Request{Call: llm.ToolCall{ID: "c1", Name: "test_send", Arguments: `{}`}, Allowed: w.sess.Tools})
			if err := w.store.CreateExecution(t.Context(), held.Lease(), tools.Execution{ID: uuid.New(), RunID: run.ID, UserID: w.user.ID, CallID: "c1",
				ToolID: "test.send", Args: json.RawMessage(`{}`), ArgsDigest: plan.Digest, Status: tools.StatusRunning}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(80 * time.Millisecond) // the lease expires
			w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
			msgs := w.messages()
			if got := msgs[len(msgs)-2].Content; ran.Load() != tc.runs || !strings.Contains(got, tc.result) {
				t.Errorf("ran %d times, result %s", ran.Load(), got)
			}
			if _, err := w.store.AppendMessages(t.Context(), held.Lease(), []conversation.Message{{SessionID: w.sess.ID, Role: llm.RoleUser, Content: "zombie"}}); !errors.Is(err, apperr.ErrLeaseLost) {
				t.Errorf("the dead process could still write: %v", err)
			}
		})
	}
}

func TestLimitsEndWithAReport(t *testing.T) {
	t.Parallel()
	n := 0
	again := func(r llm.Request) (*llm.Response, error) {
		n++
		return call("test_read", fmt.Sprintf(`{"x":"%d"}`, n))(r)
	}
	report := func(r llm.Request) (*llm.Response, error) {
		if r.ToolChoice != llm.ToolNone || !strings.Contains(r.Messages[len(r.Messages)-1].Content, "limit of this run") {
			t.Errorf("closing request: choice %q", r.ToolChoice)
		}
		return say("partial report")(r)
	}
	read := define("test.read", permissions.Read, func(_ context.Context, c tools.Call) (tools.Result, error) { return text(string(c.Args)) })
	w := build(t, setup{tools: []tools.Tool{read}}, again, again, report, again, report)
	out := w.pass(w.start("loop", 2), conversation.RunFailed, agent.StopIterations)
	if out.Iterations != 3 || w.last() != "partial report" {
		t.Errorf("iterations %d, last %q", out.Iterations, w.last())
	}
	w.pass(w.start("loop", 20, 110), conversation.RunFailed, agent.StopTokens)
}

func TestLoopGuards(t *testing.T) {
	t.Parallel()
	var ran atomic.Int32
	same := define("test.same", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) { ran.Add(1); return text("nothing new") })
	w := build(t, setup{tools: []tools.Tool{same}}, call("test_same", `{}`), call("test_same", `{}`), call("test_same", `{}`),
		func(r llm.Request) (*llm.Response, error) {
			if last := r.Messages[len(r.Messages)-1].Content; !strings.Contains(last, tools.KindRepeated) {
				t.Errorf("third identical call was answered with %s", last)
			}
			return say("ok")(r)
		})
	w.pass(w.start("x"), conversation.RunSucceeded, agent.StopCompleted)
	if ran.Load() != 2 {
		t.Errorf("the tool ran %d times", ran.Load())
	}

	n := 0
	fails := define("test.fail", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) { return tools.Result{}, errors.New("broken") })
	var steps []func(llm.Request) (*llm.Response, error)
	for range 12 {
		steps = append(steps, func(r llm.Request) (*llm.Response, error) {
			n++
			return call("test_fail", fmt.Sprintf(`{"x":"%d"}`, n))(r)
		})
	}
	w = build(t, setup{unattended: true, tools: []tools.Tool{fails}}, steps...)
	w.pass(w.start("x"), conversation.RunFailed, agent.StopStuck)
	if n != 8 || !strings.Contains(w.last(), "failed 8 times in a row") {
		t.Errorf("stopped after %d calls: %s", n, w.last())
	}
}

func TestBrokenBatchRunsNoSideEffect(t *testing.T) {
	t.Parallel()
	write := define("test.write", permissions.Write, func(context.Context, tools.Call) (tools.Result, error) {
		t.Error("a sibling of an invalid call ran")
		return text("")
	})
	read := define("test.read", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) { return text("fine") })
	bad := call("test_nope", `{}`)
	w := build(t, setup{tools: []tools.Tool{write, read}},
		call("test_write", `{}`, "test_write", `{"x":`, "test_read", `{}`, "test_read", `{"y":1}`),
		func(r llm.Request) (*llm.Response, error) {
			m := r.Messages[len(r.Messages)-4:]
			if !strings.Contains(m[0].Content, "same batch") || !strings.Contains(m[1].Content, "not valid JSON") || m[2].Content != "fine" || !strings.Contains(m[3].Content, "schema") {
				t.Errorf("results: %q", []string{m[0].Content, m[1].Content, m[2].Content, m[3].Content})
			}
			return bad(r)
		}, bad, bad)
	w.pass(w.start("x"), conversation.RunFailed, agent.StopMalformed)
}

func TestCutAnswersNeverRunTools(t *testing.T) {
	t.Parallel()
	write := define("test.read", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) {
		t.Error("ran a call from a cut answer")
		return text("")
	})
	w := build(t, setup{tools: []tools.Tool{write}},
		func(r llm.Request) (*llm.Response, error) {
			resp, _ := call("test_read", `{"x":"looks complete"}`)(r)
			resp.Finish = llm.FinishLength
			return resp, nil
		},
		func(r llm.Request) (*llm.Response, error) {
			if last := r.Messages[len(r.Messages)-1]; !strings.Contains(last.Content, "output limit") {
				t.Errorf("last message %+v", last)
			}
			return say("shorter")(r)
		})
	w.pass(w.start("x"), conversation.RunSucceeded, agent.StopCompleted)
}

func TestCancelStopsARunningTool(t *testing.T) {
	t.Parallel()
	started := make(chan struct{})
	slow := define("test.slow", permissions.Read, func(ctx context.Context, _ tools.Call) (tools.Result, error) {
		close(started)
		<-ctx.Done()
		return tools.Result{}, ctx.Err()
	})
	w := build(t, setup{cfg: agent.Config{Lease: 300 * time.Millisecond}, tools: []tools.Tool{slow}}, call("test_slow", `{}`), say("still here"))
	run := w.start("x")
	go func() {
		<-started
		if _, err := w.store.CancelRun(context.Background(), w.user.ID, run.ID); err != nil {
			t.Error(err)
		}
	}()
	w.pass(run, conversation.RunCancelled, agent.StopCancelled)
	w.pass(w.start("the session is free again"), conversation.RunSucceeded, agent.StopCompleted)
}

func TestShutdownHandsTheRunOver(t *testing.T) {
	t.Parallel()
	w := build(t, setup{}, say("first"), say("second"))
	ctx, stop := context.WithCancel(t.Context())
	w.model.block = func(c context.Context) error { stop(); <-c.Done(); return context.Cause(c) }
	run := w.start("x")
	out, err := w.engine.RunNow(ctx, run.ID)
	if err != nil || out.Status != conversation.RunQueued {
		t.Fatalf("run %+v err %v", out, err)
	}
	w.model.block = nil
	w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
}

func TestSliceRequeuesAndContinues(t *testing.T) {
	t.Parallel()
	read := define("test.read", permissions.Read, func(context.Context, tools.Call) (tools.Result, error) {
		time.Sleep(150 * time.Millisecond)
		return text("r")
	})
	w := build(t, setup{cfg: agent.Config{Slice: 100 * time.Millisecond}, tools: []tools.Tool{read}}, call("test_read", `{}`), say("end"))
	run := w.start("x")
	w.pass(run, conversation.RunQueued, agent.StopSlice)
	out := w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	if out.Iterations != 2 || out.Active < 150*time.Millisecond {
		t.Errorf("counters were not carried over: %+v", out)
	}
}

func TestTimeLimitCoversEveryPass(t *testing.T) {
	t.Parallel()
	w := build(t, setup{cfg: agent.Config{RunTimeout: 200 * time.Millisecond}})
	w.model.block = func(c context.Context) error { <-c.Done(); return context.Cause(c) }
	w.pass(w.start("x"), conversation.RunFailed, agent.StopTimeout)
}

func TestSteeringJoinsTheRun(t *testing.T) {
	t.Parallel()
	var w *world
	var run conversation.Run
	read := define("test.read", permissions.Read, func(ctx context.Context, _ tools.Call) (tools.Result, error) {
		return tools.Text("r"), w.store.AddInput(ctx, w.user.ID, run.ID, "actually, in blue")
	})
	w = build(t, setup{tools: []tools.Tool{read}}, call("test_read", `{}`), func(r llm.Request) (*llm.Response, error) {
		if last := r.Messages[len(r.Messages)-1]; last.Role != llm.RoleUser || last.Content != "actually, in blue" {
			t.Errorf("last message %+v", last)
		}
		return say("blue")(r)
	})
	run = w.start("paint")
	w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	if err := w.store.AddInput(t.Context(), w.user.ID, run.ID, "late"); !errors.Is(err, apperr.ErrConflict) {
		t.Errorf("steering a finished run: %v", err)
	}
}

func TestContextOverflowCompactsAndContinues(t *testing.T) {
	t.Parallel()
	read := define("test.read", permissions.Read, func(_ context.Context, c tools.Call) (tools.Result, error) {
		return text(string(c.Args) + strings.Repeat("data ", 180))
	})
	steps := []func(llm.Request) (*llm.Response, error){}
	for i := range 8 {
		steps = append(steps, call("test_read", fmt.Sprintf(`{"x":"%d"}`, i)))
	}
	steps = append(steps,
		func(llm.Request) (*llm.Response, error) { return nil, &llm.Error{Kind: llm.ErrContextOverflow} },
		say("## Goal\nread things"), // the summary
		func(r llm.Request) (*llm.Response, error) {
			joined := ""
			for _, m := range r.Messages {
				joined += m.Content + "\n"
			}
			if !strings.Contains(joined, contextwindow.SummaryPrefix) || !strings.Contains(joined, "read them all") || len(r.Messages) > 14 {
				t.Errorf("%d messages after compaction", len(r.Messages))
			}
			return say("all read")(r)
		})
	w := build(t, setup{tools: []tools.Tool{read}}, steps...)
	run := w.start("read them all")
	w.pass(run, conversation.RunSucceeded, agent.StopCompleted)
	history, err := w.store.History(t.Context(), w.user.ID, w.sess.ID, 0, 100)
	if err != nil || len(history) != 1+16+1 {
		t.Errorf("history has %d messages (%v): compaction must not delete any", len(history), err)
	}
	if !strings.Contains(w.eventTypes(run), "compacted") {
		t.Error("no compacted event")
	}
}

type recall string

func (r recall) Recall(context.Context, uuid.UUID, string) (string, error) { return string(r), nil }

func TestRecallGoesToTheMessageNotThePrompt(t *testing.T) {
	t.Parallel()
	w := build(t, setup{recaller: recall("<memory>likes oolong</memory>")}, say("hi"), say("again"))
	w.pass(w.start("hello"), conversation.RunSucceeded, agent.StopCompleted)
	r := w.model.seen[0]
	if strings.Contains(r.System, "oolong") || !strings.Contains(r.Messages[0].Content, "likes oolong") {
		t.Errorf("system %q message %q", r.System, r.Messages[0].Content)
	}
	if m := w.messages()[0]; m.Content != "hello" {
		t.Errorf("the user's words were changed: %q", m.Content)
	}
}

func TestCrashLoopEnds(t *testing.T) {
	t.Parallel()
	w := build(t, setup{}, say("never"))
	run := w.start("x")
	for range 5 {
		if _, err := w.store.AcquireRun(t.Context(), run.ID, "crasher", time.Millisecond); err != nil {
			t.Fatal(err)
		}
		time.Sleep(5 * time.Millisecond)
	}
	w.pass(run, conversation.RunFailed, agent.StopAttempts)
}

func TestOneActiveRunPerSessionAndIdempotentCreation(t *testing.T) {
	t.Parallel()
	w := build(t, setup{})
	n := conversation.NewRun{SessionID: w.sess.ID, UserID: w.user.ID, Message: "m", MaxIterations: 1, TokenBudget: 1, IdempotencyKey: "k"}
	var created atomic.Int32
	ids := make([]uuid.UUID, 8)
	var wg sync.WaitGroup
	for i := range ids {
		wg.Go(func() {
			r := n
			r.ID = uuid.New()
			run, isNew, err := w.store.CreateRun(t.Context(), r)
			if err != nil {
				t.Error(err)
			}
			if isNew {
				created.Add(1)
			}
			ids[i] = run.ID
		})
	}
	wg.Wait()
	for _, id := range ids {
		if id != ids[0] {
			t.Errorf("different runs for the same key: %v", ids)
		}
	}
	if created.Load() != 1 {
		t.Errorf("created %d", created.Load())
	}
	n.ID, n.IdempotencyKey = uuid.New(), "other"
	if _, _, err := w.store.CreateRun(t.Context(), n); !errors.Is(err, apperr.ErrConflict) {
		t.Errorf("second active run: %v", err)
	}
}

func TestWorkersShareRunsWithoutRepeating(t *testing.T) {
	t.Parallel()
	const total = 12
	steps := make([]func(llm.Request) (*llm.Response, error), total)
	for i := range steps {
		steps[i] = say("ok")
	}
	w := build(t, setup{}, steps...)
	var ids []uuid.UUID
	for range total {
		s := w.sess
		s.ID = uuid.New()
		run, _, err := w.store.CreateRun(t.Context(), conversation.NewRun{ID: uuid.New(), Session: &s, SessionID: s.ID, UserID: w.user.ID, Message: "m", MaxIterations: 5, TokenBudget: 1000})
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, run.ID)
	}
	ctx, stop := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	for range 3 {
		wg.Go(func() { agent.NewRunner(w.engine, 1).Work(ctx, 2, 10*time.Millisecond) })
	}
	deadline := time.Now().Add(15 * time.Second)
	for _, id := range ids {
		for {
			run, err := w.store.Run(t.Context(), id)
			if err != nil {
				t.Fatal(err)
			}
			if run.Status == conversation.RunSucceeded {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("run %s is still %s", id, run.Status)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	stop()
	wg.Wait()
	if n := len(w.model.seen); n != total {
		t.Errorf("%d inferences for %d runs", n, total)
	}
}
