package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"os/exec"
	"strings"
	"syscall"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

func failed(state devices.State, format string, args ...any) devices.Report {
	return devices.Report{Status: devices.Failed, State: state, Detail: fmt.Sprintf(format, args...)}
}

func observed(state devices.State, format string, args ...any) devices.Report {
	return devices.Report{Status: devices.Succeeded, State: state, Detail: fmt.Sprintf(format, args...)}
}

// lanComputer is another computer of the network: it can be woken up and observed.
type lanComputer struct {
	name      string
	mac       net.HardwareAddr // empty: observation only
	broadcast string
	probe     string
	timeout   time.Duration
	dial      func(ctx context.Context, network, address string) (net.Conn, error)
}

func (c *lanComputer) Device() devices.AnnouncedDevice {
	d := devices.AnnouncedDevice{Name: c.name, Kind: devices.Computer, Actions: []devices.Action{devices.Query}}
	if len(c.mac) > 0 {
		d.Actions = append(d.Actions, devices.PowerOn)
	}
	return d
}

const (
	probeTimeout = 2 * time.Second
	resendEvery  = 10 * time.Second
)

func (c *lanComputer) Do(ctx context.Context, a devices.Action) devices.Report {
	state, why := c.look(ctx)
	switch {
	case a == devices.Query && state == devices.Unknown:
		return failed(state, "%s", why)
	case a == devices.Query:
		return observed(state, "%s", why)
	case state == devices.On:
		return observed(state, "it was already on")
	}
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	start := time.Now()
	var sent time.Time
	for {
		if time.Since(sent) >= resendEvery {
			if err := wake(ctx, c.mac, c.broadcast); err != nil {
				return failed(state, "the Wake-on-LAN packet could not be sent: %v", err)
			}
			sent = time.Now()
		}
		select {
		case <-ctx.Done():
			return failed(state, "the Wake-on-LAN packets were sent, but after %s: %s", c.timeout, why)
		case <-time.After(time.Second):
		}
		if now, reason := c.look(ctx); now == devices.On {
			return observed(now, "it answered %s after the first packet", time.Since(start).Round(time.Second))
		} else if ctx.Err() == nil {
			state, why = now, reason
		}
	}
}

// look tries to connect to a service of the computer. Only an accepted connection proves that it is
// on, and only silence says that it is off. A refusal may come from the computer or from a firewall
// on the way, so it proves nothing.
func (c *lanComputer) look(ctx context.Context) (devices.State, string) {
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	conn, err := c.dial(ctx, "tcp", c.probe)
	var timeout net.Error
	switch {
	case err == nil:
		_ = conn.Close()
		return devices.On, "it answers at " + c.probe
	case errors.Is(err, syscall.EHOSTUNREACH), errors.Is(err, syscall.EHOSTDOWN), errors.As(err, &timeout) && timeout.Timeout():
		return devices.Off, "it does not answer at " + c.probe
	case errors.Is(err, syscall.ECONNREFUSED):
		return devices.Unknown, "the connection to " + c.probe + " was refused; set probe to a service that is always running there"
	default:
		return devices.Unknown, "its state could not be checked: " + err.Error()
	}
}

// magicPacket is 6 bytes FF and the hardware address 16 times.
func magicPacket(mac net.HardwareAddr) []byte {
	return append(bytes.Repeat([]byte{0xff}, 6), bytes.Repeat(mac, 16)...)
}

func wake(ctx context.Context, mac net.HardwareAddr, broadcast string) error {
	var d net.Dialer // Go enables SO_BROADCAST on UDP sockets
	conn, err := d.DialContext(ctx, "udp4", broadcast)
	if err != nil {
		return err
	}
	defer conn.Close()
	_, err = conn.Write(magicPacket(mac))
	return err
}

// host is the computer this gateway runs on.
type host struct {
	name    string
	command map[devices.Action][]string // fixed by the configuration
	grace   time.Duration
}

func (h *host) Device() devices.AnnouncedDevice {
	d := devices.AnnouncedDevice{Name: h.name, Kind: devices.Computer, Host: true, Actions: []devices.Action{devices.Query}}
	for _, a := range []devices.Action{devices.Shutdown, devices.Restart} {
		if h.command[a] != nil {
			d.Actions = append(d.Actions, a)
		}
	}
	return d
}

// Do can only observe failure. When a shutdown works, this process ends with the computer and the API
// finds out by its silence, by its new boot, or by asking another gateway.
func (h *host) Do(ctx context.Context, a devices.Action) devices.Report {
	if a == devices.Query {
		return observed(devices.On, "the gateway runs on it")
	}
	argv := h.command[a]
	out, err := exec.CommandContext(ctx, argv[0], argv[1:]...).CombinedOutput() //nolint:gosec // from the operator's own file, never from the API
	if err != nil {
		return failed(devices.On, "%s: %v: %.300s", argv[0], err, strings.TrimSpace(string(out)))
	}
	select {
	case <-ctx.Done():
	case <-time.After(h.grace):
	}
	return failed(devices.On, "the command ran, but the computer is still on after %s", h.grace)
}

// httpSwitch is anything on the network that speaks the small protocol of
// docs/architecture/DEVICE_PROTOCOL.md, such as an ESP32.
type httpSwitch struct {
	name   string
	url    string
	token  string
	client *http.Client
}

func (s *httpSwitch) Device() devices.AnnouncedDevice {
	return devices.AnnouncedDevice{Name: s.name, Kind: devices.Switch, Actions: []devices.Action{devices.Query, devices.TurnOn, devices.TurnOff}}
}

func (s *httpSwitch) Do(ctx context.Context, a devices.Action) devices.Report {
	want := map[devices.Action]devices.State{devices.TurnOn: devices.On, devices.TurnOff: devices.Off}[a]
	if want != "" {
		if _, err := s.call(ctx, http.MethodPut, want); err != nil {
			return failed(devices.Unknown, "%v", err)
		}
	}
	got, err := s.call(ctx, http.MethodGet, "") // what the device says now, not what it was told
	switch {
	case err != nil && want != "":
		return devices.Report{Status: devices.Undetermined, State: devices.Unknown, Detail: fmt.Sprintf("it accepted the order, but its state could not be read: %v", err)}
	case err != nil:
		return failed(devices.Unknown, "%v", err)
	case want != "" && got != want:
		return failed(got, "it accepted the order, but it is still %s", got)
	}
	return observed(got, "the device reports %s", got)
}

func (s *httpSwitch) call(ctx context.Context, method string, state devices.State) (devices.State, error) {
	var body io.Reader = http.NoBody
	if state != "" {
		body = strings.NewReader(fmt.Sprintf(`{"state":%q}`, state))
	}
	req, err := http.NewRequestWithContext(ctx, method, s.url, body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if s.token != "" {
		req.Header.Set("Authorization", "Bearer "+s.token)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("the device did not answer: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return "", fmt.Errorf("the device answered %s", resp.Status)
	}
	var out struct{ State devices.State }
	if method == http.MethodGet {
		if err := json.NewDecoder(io.LimitReader(resp.Body, 4096)).Decode(&out); err != nil || (out.State != devices.On && out.State != devices.Off) {
			return "", errors.New("the device did not say whether it is on or off")
		}
	}
	return out.State, nil
}

// localHost accepts only addresses of the local network, so that a typo does not send orders and the
// device token to the internet.
func localHost(host string) bool {
	if ip, err := netip.ParseAddr(host); err == nil {
		return ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast()
	}
	return host == "localhost" || strings.HasSuffix(host, ".local") || strings.HasSuffix(host, ".lan") || strings.HasSuffix(host, ".home.arpa")
}
