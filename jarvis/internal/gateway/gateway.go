// Package gateway is the process that runs in the user's network and controls devices for the agent.
//
// It only makes outbound calls. What it can do is fixed by its own configuration file: the API names
// a device and an action, never an address or a command line.
package gateway

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

// Driver controls one device.
type Driver interface {
	Device() devices.AnnouncedDevice
	// Do performs an announced action and reports what it observed. ctx ends at the execution limit.
	Do(ctx context.Context, action devices.Action) devices.Report
}

// Gateway takes commands from the API and executes them with its drivers.
type Gateway struct {
	client   *Client
	drivers  map[string]Driver
	instance string
	boot     string
	version  string
	log      *slog.Logger
}

// New builds a gateway.
func New(c *Client, drivers []Driver, version string, log *slog.Logger) *Gateway {
	g := &Gateway{client: c, drivers: map[string]Driver{}, instance: uuid.NewString(), boot: bootID(), version: version, log: log}
	for _, d := range drivers {
		g.drivers[d.Device().Name] = d
	}
	return g
}

const (
	pollWait     = 25 * time.Second
	maxBackoff   = 30 * time.Second
	maxAtOnce    = 8
	reportWindow = 10 * time.Minute // how long to insist on delivering a result
)

// ErrReplaced means that another process announced itself with the same token.
var ErrReplaced = errors.New("another gateway is using this token; each gateway needs its own")

// Run serves commands until ctx ends, then waits for the ones in progress. Errors of the network are
// retried forever; a refused token or a second gateway with the same token ends it.
func (g *Gateway) Run(ctx context.Context) error {
	a := devices.Announcement{Instance: g.instance, Boot: g.boot, Version: g.version}
	for _, d := range g.drivers {
		a.Devices = append(a.Devices, d.Device())
	}
	if err := g.retry(ctx, "announce", func() error { return g.client.Announce(ctx, a) }); err != nil {
		return ending(ctx, err)
	}
	g.log.Info("gateway ready", "devices", len(a.Devices))
	slots := make(chan struct{}, maxAtOnce)
	var wg sync.WaitGroup
	defer wg.Wait()
	for {
		var l *devices.Lease
		err := g.retry(ctx, "lease", func() (err error) {
			l, err = g.client.Lease(ctx, g.instance, pollWait)
			return err
		})
		if errors.Is(err, apperr.ErrConflict) {
			return ErrReplaced
		}
		if err != nil {
			return ending(ctx, err)
		}
		if l == nil {
			continue
		}
		slots <- struct{}{}
		wg.Go(func() {
			defer func() { <-slots }()
			g.execute(context.WithoutCancel(ctx), *l)
		})
	}
}

func ending(ctx context.Context, err error) error {
	if ctx.Err() != nil {
		return nil //nolint:nilerr // stopping is not a failure
	}
	return err
}

// retry repeats f with growing pauses while it fails for a reason that may pass.
func (g *Gateway) retry(ctx context.Context, what string, f func() error) error {
	for wait := time.Second; ; wait = min(wait*2, maxBackoff) {
		err := f()
		if err == nil || ctx.Err() != nil || permanent(err) {
			return err
		}
		g.log.Warn("the API did not answer", "call", what, "err", err, "retry_in", wait)
		select {
		case <-ctx.Done():
			return err
		case <-time.After(wait):
		}
	}
}

func permanent(err error) bool {
	for _, target := range []error{apperr.ErrUnauthorized, apperr.ErrInvalid, apperr.ErrConflict, apperr.ErrNotFound, apperr.ErrForbidden} {
		if errors.Is(err, target) {
			return true
		}
	}
	return false
}

func (g *Gateway) execute(ctx context.Context, l devices.Lease) {
	log := g.log.With("command", l.ID, "device", l.Device, "action", l.Action)
	d, ok := g.drivers[l.Device]
	if !ok || !allowed(d, l.Action) {
		log.Warn("refused a command this gateway does not offer")
		g.report(ctx, log, l, devices.Report{Status: devices.Failed, State: devices.Unknown, Detail: "this gateway does not offer that"})
		return
	}
	// Until the API agrees that the command starts, it may expire or belong to somebody else.
	if err := g.client.Start(ctx, l); err != nil {
		log.Warn("command not started", "err", err)
		return
	}
	run, cancel := context.WithTimeout(ctx, devices.ExecutionLimit-10*time.Second)
	defer cancel()
	r := do(run, d, l.Action)
	log.Info("command executed", "status", r.Status, "state", r.State, "detail", r.Detail)
	g.report(ctx, log, l, r)
}

func allowed(d Driver, a devices.Action) bool {
	for _, x := range d.Device().Actions {
		if x == a {
			return true
		}
	}
	return false
}

func do(ctx context.Context, d Driver, a devices.Action) (r devices.Report) {
	defer func() {
		if p := recover(); p != nil {
			r = devices.Report{Status: devices.Undetermined, State: devices.Unknown, Detail: fmt.Sprintf("the driver panicked: %v", p)}
		}
	}()
	return d.Do(ctx, a)
}

func (g *Gateway) report(ctx context.Context, log *slog.Logger, l devices.Lease, r devices.Report) {
	ctx, cancel := context.WithTimeout(ctx, reportWindow)
	defer cancel()
	if err := g.retry(ctx, "report", func() error { return g.client.Finish(ctx, l, r) }); err != nil {
		log.Error("result not delivered", "status", r.Status, "err", err)
	}
}
