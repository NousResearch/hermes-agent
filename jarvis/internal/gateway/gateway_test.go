package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

func load(t *testing.T, yaml string) (map[string]Driver, error) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "gateway.yaml")
	if err := os.WriteFile(p, []byte(yaml), 0o600); err != nil {
		t.Fatal(err)
	}
	list, err := LoadDrivers(p)
	out := map[string]Driver{}
	for _, d := range list {
		out[d.Device().Name] = d
	}
	return out, err
}

func must(t *testing.T, yaml string) map[string]Driver {
	t.Helper()
	d, err := load(t, yaml)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func expect(t *testing.T, r devices.Report, status devices.CommandStatus, state devices.State) {
	t.Helper()
	if r.Status != status || r.State != state {
		t.Errorf("report %+v, want %s and %s", r, status, state)
	}
}

func TestWakeOnLANIsConfirmedByAnAnswer(t *testing.T) {
	t.Parallel()
	lan, err := net.ListenPacket("udp4", "127.0.0.1:0") // the network card of the sleeping computer
	if err != nil {
		t.Fatal(err)
	}
	defer lan.Close()
	service, err := net.Listen("tcp", "127.0.0.1:0") // a service that runs while the computer is on
	if err != nil {
		t.Fatal(err)
	}
	defer service.Close()
	c := must(t, "devices:\n- {name: pc, driver: computer, mac: 'aa:bb:cc:dd:ee:01', broadcast: '"+lan.LocalAddr().String()+"', probe: '"+service.Addr().String()+"', wake_timeout: 2s}")["pc"].(*lanComputer)
	var on atomic.Bool
	real := c.dial
	c.dial = func(ctx context.Context, network, address string) (net.Conn, error) {
		if !on.Load() { // a computer that is off is silent
			return nil, &net.OpError{Op: "dial", Err: os.ErrDeadlineExceeded}
		}
		return real(ctx, network, address)
	}
	expect(t, c.Do(t.Context(), devices.Query), devices.Succeeded, devices.Off)
	r := c.Do(t.Context(), devices.PowerOn)
	expect(t, r, devices.Failed, devices.Off)
	if !strings.Contains(r.Detail, "does not answer") {
		t.Errorf("detail %q", r.Detail)
	}
	receive := func() []byte {
		buf := make([]byte, 200)
		_ = lan.SetReadDeadline(time.Now().Add(5 * time.Second))
		n, _, err := lan.ReadFrom(buf)
		if err != nil {
			t.Error("no packet:", err)
		}
		return buf[:n]
	}
	got := receive()
	go func() { receive(); on.Store(true) }() // the next packet wakes it up
	c.timeout = 10 * time.Second
	expect(t, c.Do(t.Context(), devices.PowerOn), devices.Succeeded, devices.On)
	if mac := []byte{0xaa, 0xbb, 0xcc, 0xdd, 0xee, 1}; len(got) != 102 || !bytes.Equal(got, append(bytes.Repeat([]byte{0xff}, 6), bytes.Repeat(mac, 16)...)) {
		t.Errorf("magic packet % x", got)
	}
	expect(t, c.Do(t.Context(), devices.Query), devices.Succeeded, devices.On)
	expect(t, c.Do(t.Context(), devices.PowerOn), devices.Succeeded, devices.On)
	_ = service.Close()
	expect(t, c.Do(t.Context(), devices.Query), devices.Failed, devices.Unknown) // refused: no proof either way
}

func TestHTTPDeviceIsReadBack(t *testing.T) {
	t.Parallel()
	var state atomic.Value
	state.Store("off")
	stuck := atomic.Bool{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer lamp-token" {
			w.WriteHeader(401)
			return
		}
		if r.Method == http.MethodPut {
			var b struct{ State string }
			_ = json.NewDecoder(r.Body).Decode(&b)
			if !stuck.Load() {
				state.Store(b.State)
			}
			w.WriteHeader(204)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"state": state.Load()})
	}))
	defer srv.Close()
	token := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(token, []byte("lamp-token\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	d := must(t, "devices:\n- {name: lamp, driver: http, url: '"+srv.URL+"', token_file: '"+token+"'}\n- {name: closed, driver: http, url: '"+srv.URL+"'}")
	expect(t, d["lamp"].Do(t.Context(), devices.TurnOn), devices.Succeeded, devices.On)
	expect(t, d["lamp"].Do(t.Context(), devices.Query), devices.Succeeded, devices.On)
	stuck.Store(true)
	expect(t, d["lamp"].Do(t.Context(), devices.TurnOff), devices.Failed, devices.On)
	expect(t, d["closed"].Do(t.Context(), devices.TurnOn), devices.Failed, devices.Unknown)
}

func TestHostReportsOnlyWhatItSees(t *testing.T) {
	t.Parallel()
	marker := filepath.Join(t.TempDir(), "ran")
	d := must(t, "devices:\n- {name: me, driver: host, allow_shutdown: true, shutdown_command: [touch, '"+marker+"']}\n- {name: other, driver: host, allow_restart: true, restart_command: ['false']}")
	h := d["me"].(*host)
	h.grace = 10 * time.Millisecond
	if a := h.Device(); !a.Host || len(a.Actions) != 2 {
		t.Errorf("announced %+v: restarting was not allowed", a)
	}
	expect(t, h.Do(t.Context(), devices.Shutdown), devices.Failed, devices.On) // still running: it did not turn off
	if _, err := os.Stat(marker); err != nil {
		t.Error("the command did not run")
	}
	expect(t, d["other"].Do(t.Context(), devices.Restart), devices.Failed, devices.On)
}

func TestConfigurationErrors(t *testing.T) {
	t.Parallel()
	for name, yaml := range map[string]string{
		"empty":          "devices: []",
		"unknown key":    "devices:\n- {name: a, driver: host, allow_shutdwn: true}",
		"unknown driver": "devices:\n- {name: a, driver: ssh}",
		"no name":        "devices:\n- {driver: host}",
		"same name":      "devices:\n- {name: a, driver: host}\n- {name: a, driver: host}",
		"no probe":       "devices:\n- {name: a, driver: computer, mac: 'aa:bb:cc:dd:ee:ff'}",
		"bad mac":        "devices:\n- {name: a, driver: computer, mac: x, probe: '10.0.0.1:22'}",
		"public address": "devices:\n- {name: a, driver: http, url: 'http://example.com/lamp'}",
		"public ip":      "devices:\n- {name: a, driver: http, url: 'http://8.8.8.8/lamp'}",
	} {
		if _, err := load(t, yaml); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	for _, u := range []string{"", "jarvis.example.com", "http://jarvis.example.com", "ftp://x"} {
		if _, err := NewClient(u, "t", false); err == nil {
			t.Errorf("address %q was accepted", u)
		}
	}
	for _, u := range []string{"https://jarvis.example.com", "http://localhost:8080", "http://127.0.0.1:8080"} {
		if _, err := NewClient(u, "t", false); err != nil {
			t.Errorf("address %q: %v", u, err)
		}
	}
}

func TestPanicInADriverIsReported(t *testing.T) {
	t.Parallel()
	expect(t, do(context.Background(), nil, devices.Query), devices.Undetermined, devices.Unknown)
}
