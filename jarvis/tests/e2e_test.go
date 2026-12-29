// Package tests runs the real binaries together: only the model and the lamp are simulated, both
// behind real HTTP servers.
package tests

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/testdb"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/testllm"
)

var bin string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "jarvis-e2e-")
	if err != nil {
		panic(err)
	}
	bin = dir
	build := exec.Command("go", "build", "-o", dir, "../cmd/...")
	if out, err := build.CombinedOutput(); err != nil {
		fmt.Fprintf(os.Stderr, "build: %v\n%s", err, out)
		os.Exit(1)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

type system struct {
	t    *testing.T
	env  []string
	base string
}

// logs collects the output of a process while it runs.
type logs struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *logs) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *logs) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

type process struct {
	*exec.Cmd
	name string
	logs *logs
	done chan error
}

func (s *system) start(name string, extra ...string) *process {
	s.t.Helper()
	p := &process{Cmd: exec.Command(filepath.Join(bin, name)), name: name, logs: &logs{}, done: make(chan error, 1)}
	p.Env = append(append([]string{}, s.env...), extra...)
	p.Stdout, p.Stderr = p.logs, p.logs
	if err := p.Start(); err != nil {
		s.t.Fatal(err)
	}
	go func() { p.done <- p.Wait(); close(p.done) }()
	s.t.Cleanup(func() {
		_ = p.Process.Kill()
		<-p.done
		if s.t.Failed() {
			s.t.Logf("--- %s\n%s", name, p.logs)
		}
	})
	return p
}

// stop asks a process to end, as Docker does, and expects it to obey.
func (p *process) stop(t *testing.T) {
	t.Helper()
	_ = p.Process.Signal(syscall.SIGTERM)
	select {
	case err := <-p.done:
		if err != nil {
			t.Errorf("%s ended with %v", p.name, err)
		}
	case <-time.After(20 * time.Second):
		t.Errorf("%s ignored SIGTERM", p.name)
	}
}

func (s *system) cli(stdin string, args ...string) (stdout string) {
	s.t.Helper()
	out, errOut, err := s.try(stdin, args...)
	if err != nil {
		s.t.Fatalf("jarvis %s: %v\n%s%s", strings.Join(args, " "), err, out, errOut)
	}
	return out
}

func (s *system) try(stdin string, args ...string) (stdout, stderr string, err error) {
	ctx, cancel := context.WithTimeout(s.t.Context(), 40*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, filepath.Join(bin, "cli"), args...)
	cmd.Env, cmd.Stdin = s.env, strings.NewReader(stdin)
	var out, errOut bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errOut
	err = cmd.Run()
	return out.String(), errOut.String(), err
}

func (s *system) get(path string, out any) int {
	s.t.Helper()
	req, _ := http.NewRequestWithContext(s.t.Context(), "GET", s.base+path, nil)
	for _, e := range s.env {
		if token, ok := strings.CutPrefix(e, "JARVIS_TOKEN="); ok {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	if out != nil {
		if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
			s.t.Fatal(err)
		}
	}
	return resp.StatusCode
}

func until(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(20 * time.Second); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		if ok() {
			return
		}
	}
	t.Fatalf("timed out waiting for %s", what)
}

func freeAddr(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().String()
}

// setup starts from an empty database, as a new installation does.
func setup(t *testing.T, think func(testllm.Request) testllm.Reply, env ...string) (*system, string) {
	t.Helper()
	addr := freeAddr(t)
	m := testllm.New(t, think)
	s := &system{t: t, base: "http://" + addr}
	s.env = append([]string{"PATH=" + os.Getenv("PATH"), "HOME=" + t.TempDir(), "DATABASE_URL=" + testdb.Empty(t), "NVIDIA_BASE_URL=" + m.URL, "NVIDIA_API_KEY=nvapi-test",
		"JARVIS_HTTP_ADDR=" + addr, "JARVIS_URL=" + s.base, "JARVIS_WORKER_POLL=100ms", "JARVIS_WORKER_LEASE=2s", "JARVIS_HTTP_REQUESTS_PER_MINUTE=10000"}, env...)
	if out := s.cli("", "migrate"); !strings.Contains(out, "0001_identity") {
		t.Fatalf("migrate: %s", out)
	}
	if out := s.cli("", "migrate"); !strings.Contains(out, "up to date") {
		t.Errorf("second migrate: %s", out)
	}
	user := strings.TrimSpace(s.cli("", "user", "create", "-name", "Ana"))
	s.env = append(s.env, "JARVIS_TOKEN="+strings.TrimSpace(s.cli("", "token", "issue", "-user", user)))
	return s, user
}

func TestWholeSystem(t *testing.T) {
	workspace := t.TempDir()
	s, user := setup(t, func(r testllm.Request) testllm.Reply {
		last := r.Last()
		switch {
		case last.Role == "tool" && len(r.Messages) > 2 && strings.Contains(r.Text(), "note and lamp") && strings.Contains(last.Content, "note.txt"):
			return testllm.Use("device_turn_on", map[string]any{"device": "lamp"})
		case last.Role == "tool":
			return testllm.Say("Finished: %s", last.Content)
		case strings.Contains(last.Content, "note and lamp"):
			return testllm.Use("fs_write", map[string]any{"path": "note.txt", "content": "remember the lamp"})
		case strings.Contains(last.Content, "lamp"):
			return testllm.Use("device_turn_on", map[string]any{"device": "lamp"})
		}
		return testllm.Say("I am here.")
	}, "JARVIS_WORKSPACE="+workspace)
	api := s.start("api")
	worker := s.start("worker")
	until(t, "the API", func() bool { return s.get("/readyz", nil) == 200 })

	if out := s.cli("", "chat", "-m", "hello"); !strings.Contains(out, "I am here.") {
		t.Errorf("chat: %s", out)
	}

	var lit atomic.Bool
	lamp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPut {
			var b struct{ State string }
			_ = json.NewDecoder(r.Body).Decode(&b)
			lit.Store(b.State == "on")
			return
		}
		fmt.Fprintf(w, `{"state":%q}`, map[bool]string{true: "on", false: "off"}[lit.Load()])
	}))
	defer lamp.Close()
	config := filepath.Join(t.TempDir(), "gateway.yaml")
	if err := os.WriteFile(config, []byte("devices:\n- {name: lamp, driver: http, url: '"+lamp.URL+"'}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	token := strings.TrimSpace(s.cli("", "gateway", "add", "-user", user))
	gateway := s.start("gateway", "JARVIS_GATEWAY_TOKEN="+token, "JARVIS_GATEWAY_CONFIG="+config)
	until(t, "the lamp", func() bool {
		var all struct{ Data []struct{ Name string } }
		return s.get("/v1/devices", &all) == 200 && len(all.Data) == 1
	})

	// The user refuses, then allows. Nothing happens in the real world before that.
	if out := s.cli("not now\n", "chat", "-m", "turn on the lamp"); !strings.Contains(out, "device.turn_on wants to run") || !strings.Contains(out, "not now") || lit.Load() {
		t.Errorf("refused, lamp on = %v: %s", lit.Load(), out)
	}
	if out := s.cli("y\ny\n", "chat", "-m", "note and lamp please"); !strings.Contains(out, `"observed_state":"on"`) || !lit.Load() {
		t.Errorf("allowed, lamp on = %v: %s", lit.Load(), out)
	}
	if b, _ := os.ReadFile(filepath.Join(workspace, "note.txt")); string(b) != "remember the lamp" {
		t.Errorf("note: %q", b)
	}
	var log struct{ Data []struct{ Action string } }
	s.get("/v1/audit", &log)
	var actions []string
	for _, e := range log.Data {
		actions = append(actions, e.Action)
	}
	if got := strings.Join(actions, " "); !strings.Contains(got, "approval_denied") || strings.Count(got, "approval_approved") != 2 || !strings.Contains(got, "gateway_created") {
		t.Errorf("audit: %s", got)
	}
	for _, p := range []*process{gateway, worker, api} {
		p.stop(t)
		if strings.Contains(p.logs.String(), "nvapi-test") || strings.Contains(p.logs.String(), token) {
			t.Errorf("%s printed a credential", p.name)
		}
	}
}

// TestKilledWorker kills the process that executes a run, and another one finishes it.
func TestKilledWorker(t *testing.T) {
	started := make(chan struct{}, 8)
	var calls atomic.Int32
	s, _ := setup(t, func(testllm.Request) testllm.Reply {
		if calls.Add(1) == 1 {
			started <- struct{}{}
			time.Sleep(5 * time.Second) // killed meanwhile
		}
		return testllm.Say("recovered")
	})
	s.start("api")
	until(t, "the API", func() bool { return s.get("/readyz", nil) == 200 })
	first := s.start("worker")
	body := strings.NewReader(`{"prompt":"long work"}`)
	req, _ := http.NewRequestWithContext(t.Context(), "POST", s.base+"/v1/tasks", body)
	req.Header.Set("Authorization", "Bearer "+strings.TrimPrefix(s.env[len(s.env)-1], "JARVIS_TOKEN="))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	var task struct{ ID string }
	_ = json.NewDecoder(resp.Body).Decode(&task)
	_ = resp.Body.Close()
	<-started
	_ = first.Process.Kill()
	<-first.done
	s.start("worker")
	var got struct{ Status, Result string }
	until(t, "the task", func() bool {
		s.get("/v1/tasks/"+task.ID, &got)
		return got.Status == "succeeded" || got.Status == "failed"
	})
	if got.Status != "succeeded" || got.Result != "recovered" {
		t.Errorf("task %+v", got)
	}
}
