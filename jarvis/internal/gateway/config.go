package gateway

import (
	"bytes"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

type file struct {
	Devices []entry `yaml:"devices"`
}

type entry struct {
	Name   string `yaml:"name"`
	Driver string `yaml:"driver"`

	// computer
	MAC         string        `yaml:"mac"`
	Broadcast   string        `yaml:"broadcast"`
	Probe       string        `yaml:"probe"`
	WakeTimeout time.Duration `yaml:"wake_timeout"`

	// host
	AllowShutdown   bool     `yaml:"allow_shutdown"`
	AllowRestart    bool     `yaml:"allow_restart"`
	ShutdownCommand []string `yaml:"shutdown_command"`
	RestartCommand  []string `yaml:"restart_command"`

	// http
	URL       string `yaml:"url"`
	TokenFile string `yaml:"token_file"`
}

const (
	defaultWake = 2 * time.Minute
	maxWake     = devices.ExecutionLimit - 20*time.Second
	powerGrace  = 90 * time.Second
)

// LoadDrivers reads the configuration file. Unknown keys are errors.
func LoadDrivers(path string) ([]Driver, error) {
	raw, err := os.ReadFile(path) //nolint:gosec // the operator names the file
	if err != nil {
		return nil, err
	}
	var f file
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(f.Devices) == 0 {
		return nil, fmt.Errorf("%s: no devices", path)
	}
	build := map[string]func(entry) (Driver, error){"computer": newComputer, "host": newHost, "http": newHTTP}
	var out []Driver
	names := map[string]bool{}
	for i, e := range f.Devices {
		if e.Name = strings.TrimSpace(e.Name); e.Name == "" || names[e.Name] {
			return nil, fmt.Errorf("%s: device %d needs a name of its own", path, i+1)
		}
		names[e.Name] = true
		b := build[e.Driver]
		if b == nil {
			return nil, fmt.Errorf("%s: %s: driver must be computer, host or http", path, e.Name)
		}
		d, err := b(e)
		if err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, e.Name, err)
		}
		out = append(out, d)
	}
	return out, nil
}

func newComputer(e entry) (Driver, error) {
	c := &lanComputer{name: e.Name, broadcast: e.Broadcast, probe: e.Probe, timeout: e.WakeTimeout, dial: new(net.Dialer).DialContext}
	if _, _, err := net.SplitHostPort(e.Probe); err != nil {
		return nil, errors.New("probe must be host:port of a service on that computer, such as 192.168.0.10:22")
	}
	if c.timeout == 0 {
		c.timeout = defaultWake
	}
	if c.timeout < time.Second || c.timeout > maxWake {
		return nil, fmt.Errorf("wake_timeout must be between 1s and %s", maxWake)
	}
	if e.MAC == "" {
		return c, nil
	}
	var err error
	if c.mac, err = net.ParseMAC(e.MAC); err != nil || len(c.mac) != 6 {
		return nil, errors.New("mac must look like aa:bb:cc:dd:ee:ff")
	}
	if c.broadcast == "" {
		c.broadcast = "255.255.255.255:9"
	}
	if _, _, err := net.SplitHostPort(c.broadcast); err != nil {
		return nil, errors.New("broadcast must be address:port, such as 192.168.0.255:9")
	}
	return c, nil
}

var powerCommands = map[string]map[devices.Action][]string{
	"linux":   {devices.Shutdown: {"systemctl", "poweroff"}, devices.Restart: {"systemctl", "reboot"}},
	"darwin":  {devices.Shutdown: {"shutdown", "-h", "now"}, devices.Restart: {"shutdown", "-r", "now"}},
	"windows": {devices.Shutdown: {"shutdown", "/s", "/t", "5"}, devices.Restart: {"shutdown", "/r", "/t", "5"}},
}

func newHost(e entry) (Driver, error) {
	h := &host{name: e.Name, command: map[devices.Action][]string{}, grace: powerGrace}
	for _, p := range []struct {
		action  devices.Action
		allow   bool
		command []string
	}{{devices.Shutdown, e.AllowShutdown, e.ShutdownCommand}, {devices.Restart, e.AllowRestart, e.RestartCommand}} {
		if !p.allow {
			continue
		}
		if len(p.command) == 0 {
			p.command = powerCommands[runtime.GOOS][p.action]
		}
		if len(p.command) == 0 {
			return nil, fmt.Errorf("%s_command is required on this system", p.action)
		}
		h.command[p.action] = p.command
	}
	return h, nil
}

func newHTTP(e entry) (Driver, error) {
	u, err := url.Parse(e.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || !localHost(u.Hostname()) {
		return nil, errors.New("url must be an http address of the local network")
	}
	s := &httpSwitch{name: e.Name, url: e.URL, client: &http.Client{Timeout: 10 * time.Second,
		Transport:     &http.Transport{Proxy: nil, DialContext: (&net.Dialer{Timeout: 5 * time.Second}).DialContext},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	if e.TokenFile != "" {
		raw, err := os.ReadFile(e.TokenFile)
		if err != nil {
			return nil, err
		}
		s.token = strings.TrimSpace(string(raw))
	}
	return s, nil
}
