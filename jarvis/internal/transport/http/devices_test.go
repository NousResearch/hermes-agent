package http_test

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/api"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/app"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/gateway"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/testllm"
)

// fakeDevice stands for hardware. Everything between it and the model is real.
type fakeDevice struct {
	devices.AnnouncedDevice
	do func(devices.Action) devices.Report
}

func (f *fakeDevice) Device() devices.AnnouncedDevice                       { return f.AnnouncedDevice }
func (f *fakeDevice) Do(_ context.Context, a devices.Action) devices.Report { return f.do(a) }
func computer(name string, host bool, do func(devices.Action) devices.Report, actions ...devices.Action) *fakeDevice {
	return &fakeDevice{devices.AnnouncedDevice{Name: name, Kind: devices.Computer, Host: host, Actions: actions}, do}
}

// connect runs a real gateway against the API and returns when it is announced.
func connect(t *testing.T, c client, base, name string, drivers ...gateway.Driver) (stop func()) {
	t.Helper()
	var g api.CreatedGateway
	c.do("POST", "/v1/gateways", map[string]any{"name": name}, 201, &g)
	return start(t, c, base, g.Token, drivers...)
}

func start(t *testing.T, c client, base, token string, drivers ...gateway.Driver) (stop func()) {
	t.Helper()
	cl, err := gateway.NewClient(base, token, false)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		if err := gateway.New(cl, drivers, "test", slog.New(slog.NewTextHandler(io.Discard, nil))).Run(ctx); err != nil && !errors.Is(err, gateway.ErrReplaced) {
			t.Error(err)
		}
	}()
	stop = func() { cancel(); <-done }
	t.Cleanup(stop)
	want := drivers[0].Device()
	until(t, "the gateway", func() bool {
		var all struct{ Data []devices.Device }
		c.do("GET", "/v1/devices", nil, 200, &all)
		return slices.ContainsFunc(all.Data, func(d devices.Device) bool {
			return d.Name == want.Name && slices.Equal(d.Actions, want.Actions) && d.SeenAt != nil
		})
	})
	return stop
}

func send(t *testing.T, c client, device string, action devices.Action) devices.Command {
	t.Helper()
	var cmd devices.Command
	c.do("POST", "/v1/devices/commands", map[string]any{"device": device, "action": action}, 202, &cmd)
	return cmd
}

func finished(t *testing.T, c client, cmd devices.Command) devices.Command {
	t.Helper()
	until(t, "command "+string(cmd.Action), func() bool {
		c.do("GET", "/v1/devices/commands/"+cmd.ID.String(), nil, 200, &cmd)
		return cmd.Status.Final()
	})
	return cmd
}

func TestDevicesFromTheModelToTheGateway(t *testing.T) {
	t.Parallel()
	var on atomic.Bool
	var wakes, shutdowns atomic.Int32
	pc := computer("desk", false, func(a devices.Action) devices.Report {
		switch a {
		case devices.PowerOn:
			wakes.Add(1)
			on.Store(true)
		case devices.Shutdown:
			shutdowns.Add(1)
			on.Store(false)
		}
		state := devices.Off
		if on.Load() {
			state = devices.On
		}
		return devices.Report{Status: devices.Succeeded, State: state, Detail: "seen"}
	}, devices.Query, devices.PowerOn, devices.Shutdown)
	a, base, m := withModel(t, nil, func(r testllm.Request) testllm.Reply {
		last := r.Last()
		if last.Role == "tool" {
			return testllm.Say("%s", last.Content)
		}
		tool, device, _ := strings.Cut(last.Content, " ")
		if tool == "hello" {
			return testllm.Say("hi")
		}
		return testllm.Use(tool, map[string]any{"device": device})
	})
	c, _ := login(t, a, base, "Ana")
	say := func(msg string) string {
		t.Helper()
		return text(c.stream("POST", "/v1/sessions/"+c.session().ID.String()+"/runs", map[string]any{"message": msg, "stream": true}, nil))
	}
	say("hello")
	if r := m.Seen()[0]; r.Has("computer_status") || r.Has("device_list") {
		t.Error("device tools offered to a user without devices")
	}
	connect(t, c, base, "home", pc)
	other, _ := login(t, a, base, "Eve")
	other.do("POST", "/v1/devices/commands", map[string]any{"device": "desk", "action": "status"}, 404, nil)

	if got := say("computer_status desk"); !strings.Contains(got, `"observed_state":"off"`) {
		t.Errorf("status: %s", got)
	}
	if got := say("computer_status toaster"); !strings.Contains(got, "no device") || !strings.Contains(got, "desk") {
		t.Errorf("unknown device: %s", got)
	}
	seen := m.Seen()
	if r := seen[len(seen)-1]; !r.Has("computer_power_on") || r.Has("computer_restart") || r.Has("device_turn_on") {
		t.Error("the tools offered do not match the announced actions")
	}
	// Turning on asks for approval, and shutting down always does.
	for _, tool := range []string{"computer_power_on", "computer_shutdown"} {
		s := c.session()
		events := c.stream("POST", "/v1/sessions/"+s.ID.String()+"/runs", map[string]any{"message": tool + " desk", "stream": true}, nil)
		if got := status(events); !strings.HasSuffix(got, ":waiting_approval") {
			t.Fatalf("%s: status %s", tool, got)
		}
		var pending struct{ Data []struct{ ID string } }
		c.do("GET", "/v1/approvals?status=pending", nil, 200, &pending)
		c.do("POST", "/v1/approvals/"+pending.Data[0].ID, map[string]any{"decision": "approve"}, 200, nil)
	}
	work(t, a)
	until(t, "the approved commands", func() bool { return wakes.Load() == 1 && shutdowns.Load() == 1 })
	c.do("POST", "/v1/devices/commands", map[string]any{"device": "desk", "action": "restart"}, 409, nil)
}

func TestInterruptedCommands(t *testing.T) {
	t.Parallel()
	a, base, _ := withModel(t, nil, func(testllm.Request) testllm.Reply { return testllm.Say("unused") })
	c, _ := login(t, a, base, "Ana")
	var g api.CreatedGateway
	c.do("POST", "/v1/gateways", map[string]any{"name": "pc"}, 201, &g)
	gw := client{t: t, base: base, token: g.Token}
	announce := func(instance, boot string) {
		t.Helper()
		gw.do("PUT", "/v1/gateway", devices.Announcement{Instance: instance, Boot: boot, Devices: []devices.AnnouncedDevice{
			{Name: "pc", Kind: devices.Computer, Host: true, Actions: []devices.Action{devices.Restart, devices.Shutdown, devices.Query}},
			{Name: "lamp", Kind: devices.Switch, Actions: []devices.Action{devices.TurnOn}}}}, 204, nil)
	}
	take := func(instance string) devices.Lease {
		t.Helper()
		var l devices.Lease
		gw.do("POST", "/v1/gateway/lease", map[string]any{"instance_id": instance, "wait_seconds": 1}, 200, &l)
		return l
	}
	begin := func(l devices.Lease, want int) {
		t.Helper()
		gw.do("POST", "/v1/gateway/commands/"+l.ID.String()+"/start", map[string]any{"token": l.Token}, want, nil)
	}
	announce("one", "boot-1")

	// The computer restarts while it executes "restart": the new boot is the proof.
	restart := send(t, c, "pc", devices.Restart)
	begin(take("one"), 204)
	announce("two", "boot-2")
	if got := finished(t, c, restart); got.Status != devices.Succeeded || got.State != devices.On {
		t.Errorf("restart %+v", got)
	}
	gw.do("POST", "/v1/gateway/lease", map[string]any{"instance_id": "one"}, 409, nil) // the old process is out

	// The gateway dies in the same boot: a restart may or may not have been ordered.
	restart = send(t, c, "pc", devices.Restart)
	begin(take("two"), 204)
	announce("three", "boot-2")
	if got := finished(t, c, restart); got.Status != devices.Undetermined {
		t.Errorf("interrupted restart %+v", got)
	}
	// Turning on a lamp twice is harmless, so that command is handed out again.
	lamp := send(t, c, "lamp", devices.TurnOn)
	old := take("three")
	begin(old, 204)
	announce("four", "boot-2")
	l := take("four")
	if l.ID != lamp.ID || l.Token == old.Token {
		t.Errorf("lease %+v after %+v", l, old)
	}
	begin(old, 409)
	begin(l, 204)
	gw.do("POST", "/v1/gateway/commands/"+old.ID.String()+"/result", map[string]any{"token": old.Token, "status": "failed", "state": "off", "detail": ""}, 409, nil)
	gw.do("POST", "/v1/gateway/commands/"+l.ID.String()+"/result", map[string]any{"token": l.Token, "status": "succeeded", "state": "on", "detail": "ok"}, 204, nil)
	if got := finished(t, c, lamp); got.Status != devices.Succeeded || got.State != devices.On {
		t.Errorf("lamp %+v", got)
	}

	// A command that waited too long is never executed.
	late := send(t, c, "pc", devices.Shutdown)
	backdate(t, a, `UPDATE device_commands SET expires_at = now() - interval '1 second' WHERE id = $1`, late.ID)
	gw.do("POST", "/v1/gateway/lease", map[string]any{"instance_id": "four"}, 204, nil)
	if err := a.Devices.Sweep(t.Context()); err != nil {
		t.Fatal(err)
	}
	if got := finished(t, c, late); got.Status != devices.Expired {
		t.Errorf("late command %+v", got)
	}

	// During an emergency stop nothing is handed out.
	shutdown := send(t, c, "pc", devices.Shutdown)
	c.do("PUT", "/v1/admin/emergency-stop", map[string]any{"enabled": true}, 200, nil)
	gw.do("POST", "/v1/gateway/lease", map[string]any{"instance_id": "four"}, 204, nil)
	c.do("PUT", "/v1/admin/emergency-stop", map[string]any{"enabled": false}, 200, nil)

	// The computer turned itself off: silence alone is not a proof.
	begin(take("four"), 204)
	backdate(t, a, `UPDATE gateways SET last_seen_at = now() - interval '1 minute' WHERE id = $1`, g.ID)
	if err := a.Devices.Sweep(t.Context()); err != nil {
		t.Fatal(err)
	}
	if got := finished(t, c, shutdown); got.Status != devices.Undetermined || !strings.Contains(got.Detail, "silent") {
		t.Errorf("shutdown %+v", got)
	}

	// Tokens of users and gateways are not interchangeable, and a revoked one is dead.
	c.do("PUT", "/v1/gateway", devices.Announcement{Instance: "x"}, 401, nil)
	gw.do("GET", "/v1/me", nil, 401, nil)
	c.do("DELETE", "/v1/gateways/"+g.ID.String(), nil, 204, nil)
	gw.do("POST", "/v1/gateway/lease", map[string]any{"instance_id": "four"}, 401, nil)
	c.do("POST", "/v1/devices/commands", map[string]any{"device": "pc", "action": "status"}, 404, nil)
}

func backdate(t *testing.T, a *app.App, sql string, args ...any) {
	t.Helper()
	if _, err := a.Store.Pool().Exec(t.Context(), sql, args...); err != nil {
		t.Fatal(err)
	}
}

func TestShutdownIsConfirmedByAnotherGateway(t *testing.T) {
	t.Parallel()
	a, base, _ := withModel(t, nil, func(testllm.Request) testllm.Reply { return testllm.Say("unused") })
	c, user := login(t, a, base, "Ana")
	connect(t, c, base, "pi", computer("pc", false, func(devices.Action) devices.Report {
		return devices.Report{Status: devices.Succeeded, State: devices.Off, Detail: "no answer"}
	}, devices.Query))
	var self func()
	ready := make(chan struct{})
	self = connect(t, c, base, "pc", computer("pc", true, func(devices.Action) devices.Report {
		<-ready
		return devices.Report{Status: devices.Undetermined, State: devices.Unknown, Detail: "about to turn off"}
	}, devices.Shutdown))
	defer self()
	close(ready)
	cmd, err := a.Devices.Do(t.Context(), user.ID, "pc", devices.Shutdown, "test")
	if err != nil {
		t.Fatal(err)
	}
	if cmd.Status != devices.Succeeded || cmd.State != devices.Off || !strings.Contains(cmd.Detail, "another gateway") {
		t.Errorf("command %+v", cmd)
	}
}

func TestSecondGatewayWithTheSameTokenTakesOver(t *testing.T) {
	t.Parallel()
	a, base, _ := withModel(t, nil, func(testllm.Request) testllm.Reply { return testllm.Say("unused") })
	c, _ := login(t, a, base, "Ana")
	var g api.CreatedGateway
	c.do("POST", "/v1/gateways", map[string]any{"name": "home"}, 201, &g)
	report := func(detail string) func(devices.Action) devices.Report {
		return func(devices.Action) devices.Report {
			return devices.Report{Status: devices.Succeeded, State: devices.On, Detail: detail}
		}
	}
	start(t, c, base, g.Token, computer("first", false, report("first"), devices.Query))
	start(t, c, base, g.Token, computer("second", false, report("second"), devices.Query))
	if got := finished(t, c, send(t, c, "second", devices.Query)); got.Detail != "second" {
		t.Errorf("command %+v", got)
	}
	c.do("POST", "/v1/devices/commands", map[string]any{"device": "first", "action": "status"}, http.StatusNotFound, nil)
}
