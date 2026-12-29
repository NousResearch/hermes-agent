// Package devices controls hardware through gateways that run in the user's network.
//
// The API only names a device and an action. How to reach the device is known to the gateway alone.
// A command succeeds when the gateway observed the result, not when something was sent.
package devices

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
)

// Action is something a device can do.
type Action string

// Actions.
const (
	PowerOn  Action = "power_on"
	Shutdown Action = "shutdown"
	Restart  Action = "restart"
	TurnOn   Action = "turn_on"
	TurnOff  Action = "turn_off"
	Query    Action = "status"
)

var known = []Action{PowerOn, Shutdown, Restart, TurnOn, TurnOff, Query}

// repeatable actions lead to the same state when done twice. Restarting twice is not harmless, and a
// late second shutdown could turn off a machine that someone turned on meanwhile.
func (a Action) repeatable() bool { return a != Restart && a != Shutdown }

// Kind separates computers from everything else.
type Kind string

// Kinds.
const (
	Computer Kind = "computer"
	Switch   Kind = "switch" // anything that is on or off
)

// State is what was observed of a device.
type State string

// States.
const (
	On      State = "on"
	Off     State = "off"
	Unknown State = "unknown"
)

// Gateway is a process that controls devices.
type Gateway struct {
	ID         uuid.UUID  `json:"id"`
	UserID     uuid.UUID  `json:"-"`
	Name       string     `json:"name"`
	Version    string     `json:"version,omitempty"`
	LastSeenAt *time.Time `json:"last_seen_at"`
	CreatedAt  time.Time  `json:"created_at"`
}

// Online reports whether the gateway called recently. It calls at least every half minute.
func (g Gateway) Online() bool {
	return g.LastSeenAt != nil && time.Since(*g.LastSeenAt) < onlineWindow
}

const onlineWindow = 75 * time.Second

// Device is a device as its gateway announced it.
type Device struct {
	ID         uuid.UUID  `json:"id"`
	GatewayID  uuid.UUID  `json:"gateway_id"`
	Name       string     `json:"name"`
	Kind       Kind       `json:"kind"`
	Actions    []Action   `json:"actions"`
	Host       bool       `json:"-"`
	State      State      `json:"last_state"`
	ObservedAt *time.Time `json:"observed_at"`
	SeenAt     *time.Time `json:"gateway_seen_at"`
}

func (d Device) online() bool { return Gateway{LastSeenAt: d.SeenAt}.Online() }

// CommandStatus is the state of a command.
type CommandStatus string

// Command states.
const (
	Queued       CommandStatus = "queued"
	Leased       CommandStatus = "leased"    // a gateway has it
	Executing    CommandStatus = "executing" // the gateway said it is starting
	Succeeded    CommandStatus = "succeeded" // the result was observed
	Failed       CommandStatus = "failed"
	Expired      CommandStatus = "expired" // no gateway took it in time
	Undetermined CommandStatus = "unknown" // it may have happened
)

// Final reports whether the command is over.
func (s CommandStatus) Final() bool {
	return s == Succeeded || s == Failed || s == Expired || s == Undetermined
}

// Command is an action asked of a device.
type Command struct {
	ID         uuid.UUID     `json:"id"`
	UserID     uuid.UUID     `json:"-"`
	GatewayID  uuid.UUID     `json:"-"`
	DeviceID   uuid.UUID     `json:"device_id"`
	Device     string        `json:"device"`
	Action     Action        `json:"action"`
	Repeatable bool          `json:"-"`
	Key        string        `json:"-"`
	Status     CommandStatus `json:"status"`
	State      State         `json:"observed_state,omitempty"`
	Detail     string        `json:"detail,omitempty"`
	ExpiresAt  time.Time     `json:"expires_at"`
	CreatedAt  time.Time     `json:"created_at"`
	FinishedAt *time.Time    `json:"finished_at,omitempty"`
	LeaseToken int64         `json:"-"`
}

// Announcement is what a gateway says about itself when it starts.
type Announcement struct {
	Instance string            `json:"instance_id"`
	Boot     string            `json:"boot_id"`
	Version  string            `json:"version"`
	Devices  []AnnouncedDevice `json:"devices"`
}

// AnnouncedDevice is a device the gateway controls.
type AnnouncedDevice struct {
	Name    string   `json:"name"`
	Kind    Kind     `json:"kind"`
	Actions []Action `json:"actions"`
	Host    bool     `json:"host"`
}

// Lease is a command in the hands of a gateway, which names it with its token.
type Lease struct {
	ID     uuid.UUID `json:"id"`
	Token  int64     `json:"token"`
	Device string    `json:"device"`
	Action Action    `json:"action"`
}

// Report is the end of a command as the gateway saw it.
type Report struct {
	Status CommandStatus `json:"status"` // succeeded, failed or unknown
	State  State         `json:"state"`
	Detail string        `json:"detail"`
}

// Store persists devices and their commands.
type Store interface {
	CreateGateway(ctx context.Context, g Gateway, tokenHash []byte) (Gateway, error)
	Gateways(ctx context.Context, user uuid.UUID) ([]Gateway, error)
	RevokeGateway(ctx context.Context, user, id uuid.UUID) error
	GatewayByTokenHash(ctx context.Context, hash []byte) (Gateway, error)
	// Announce replaces the devices of a gateway and settles the commands a previous instance left.
	Announce(ctx context.Context, gateway uuid.UUID, a Announcement) error
	Devices(ctx context.Context, user uuid.UUID) ([]Device, error)
	EnqueueCommand(ctx context.Context, c Command) (Command, error)
	Command(ctx context.Context, user, id uuid.UUID) (Command, error)
	Commands(ctx context.Context, user uuid.UUID, limit int) ([]Command, error)
	// LeaseCommand marks the gateway as seen and returns apperr.ErrNotFound when it has nothing to do.
	LeaseCommand(ctx context.Context, gateway uuid.UUID, instance string, lease time.Duration) (Command, error)
	StartCommand(ctx context.Context, gateway, id uuid.UUID, token int64, lease time.Duration) error
	FinishCommand(ctx context.Context, gateway, id uuid.UUID, token int64, r Report) error
	// SweepCommands expires what nobody took and settles what a silent gateway was executing.
	SweepCommands(ctx context.Context, silence time.Duration) error
}

// Service is the device registry and its command queue.
type Service struct{ Store Store }

const (
	expiry       = 90 * time.Second // to be taken by the gateway
	commandLease = 30 * time.Second // from taking to starting
	// ExecutionLimit is how long a gateway may work on a command.
	ExecutionLimit = 3 * time.Minute
	silence        = 45 * time.Second
	longPoll       = 25 * time.Second
	pollEvery      = 400 * time.Millisecond
)

// AddGateway registers a gateway and returns its token, which cannot be read again.
func (s *Service) AddGateway(ctx context.Context, user uuid.UUID, name string) (Gateway, string, error) {
	name = strings.TrimSpace(name)
	if name == "" || len(name) > 100 {
		return Gateway{}, "", apperr.Invalidf("the gateway name has 1 to 100 characters")
	}
	secret, hash := identity.NewSecret(identity.GatewayTokenPrefix)
	g, err := s.Store.CreateGateway(ctx, Gateway{ID: uuid.Must(uuid.NewV7()), UserID: user, Name: name}, hash)
	return g, secret, err
}

// Authenticate resolves the token of a gateway.
func (s *Service) Authenticate(ctx context.Context, secret string) (Gateway, error) {
	if !strings.HasPrefix(secret, identity.GatewayTokenPrefix) {
		return Gateway{}, apperr.ErrUnauthorized
	}
	g, err := s.Store.GatewayByTokenHash(ctx, identity.HashSecret(secret))
	if errors.Is(err, apperr.ErrNotFound) {
		return Gateway{}, apperr.ErrUnauthorized
	}
	return g, err
}

// Announce registers what a gateway controls.
func (s *Service) Announce(ctx context.Context, g Gateway, a Announcement) error {
	if a.Instance == "" || len(a.Instance) > 100 || len(a.Boot) > 100 || len(a.Version) > 100 || len(a.Devices) > 200 {
		return apperr.Invalidf("invalid announcement")
	}
	names := map[string]bool{}
	for _, d := range a.Devices {
		if d.Name == "" || len(d.Name) > 100 || names[d.Name] || (d.Kind != Computer && d.Kind != Switch) {
			return apperr.Invalidf("device %.100q: names are unique with 1 to 100 characters, and the kind is computer or switch", d.Name)
		}
		names[d.Name] = true
		for _, x := range d.Actions {
			if !slices.Contains(known, x) {
				return apperr.Invalidf("device %q: unknown action %.50q", d.Name, x)
			}
		}
	}
	return s.Store.Announce(ctx, g.ID, a)
}

// Lease waits for a command for the gateway. It returns nil when none came in time.
func (s *Service) Lease(ctx context.Context, g Gateway, instance string, wait time.Duration) (*Lease, error) {
	deadline := time.Now().Add(min(max(wait, 0), longPoll))
	for {
		c, err := s.Store.LeaseCommand(ctx, g.ID, instance, commandLease)
		if err == nil {
			return &Lease{ID: c.ID, Token: c.LeaseToken, Device: c.Device, Action: c.Action}, nil
		}
		if !errors.Is(err, apperr.ErrNotFound) {
			return nil, err
		}
		if time.Now().After(deadline) {
			return nil, nil
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(pollEvery):
		}
	}
}

// Start records that the gateway is about to act. After this a command that is not repeatable is
// never handed out again.
func (s *Service) Start(ctx context.Context, g Gateway, id uuid.UUID, token int64) error {
	return s.Store.StartCommand(ctx, g.ID, id, token, ExecutionLimit)
}

// Finish stores what the gateway observed.
func (s *Service) Finish(ctx context.Context, g Gateway, id uuid.UUID, token int64, r Report) error {
	if r.Status != Succeeded && r.Status != Failed && r.Status != Undetermined {
		return apperr.Invalidf("status must be succeeded, failed or unknown")
	}
	if r.State != On && r.State != Off {
		r.State = Unknown
	}
	r.Detail = clip(r.Detail, 1000)
	return s.Store.FinishCommand(ctx, g.ID, id, token, r)
}

func clip(s string, n int) string {
	if len(s) > n {
		s = s[:n]
	}
	return strings.ToValidUTF8(s, "")
}

// Sweep settles overdue commands.
func (s *Service) Sweep(ctx context.Context) error { return s.Store.SweepCommands(ctx, silence) }

// find picks the device to use. The same name may exist on several gateways, for example a computer
// that one gateway wakes and that turns itself off; the one that is online and has the action wins.
func (s *Service) find(ctx context.Context, user uuid.UUID, name string, action Action, except uuid.UUID) (Device, error) {
	all, err := s.Store.Devices(ctx, user)
	if err != nil {
		return Device{}, err
	}
	var best *Device
	var names []string
	exists := false
	for i, d := range all {
		if !strings.EqualFold(d.Name, name) {
			names = append(names, d.Name)
			continue
		}
		exists = true
		if d.ID != except && slices.Contains(d.Actions, action) && (best == nil || (!best.online() && d.online())) {
			best = &all[i]
		}
	}
	switch {
	case !exists:
		return Device{}, apperr.NotFoundf("there is no device %q. Known devices: %s", name, strings.Join(names, ", "))
	case best == nil:
		return Device{}, apperr.Conflictf("%s cannot do %s", name, action)
	case !best.online():
		return Device{}, apperr.Unavailablef("the gateway of %s is offline", name)
	}
	return *best, nil
}

// Send queues a command. The same key returns the same command.
func (s *Service) Send(ctx context.Context, user uuid.UUID, name string, action Action, key string) (Command, error) {
	d, err := s.find(ctx, user, name, action, uuid.Nil)
	if err != nil {
		return Command{}, err
	}
	return s.send(ctx, user, d, action, key)
}

func (s *Service) send(ctx context.Context, user uuid.UUID, d Device, action Action, key string) (Command, error) {
	return s.Store.EnqueueCommand(ctx, Command{ID: uuid.Must(uuid.NewV7()), UserID: user, GatewayID: d.GatewayID, DeviceID: d.ID, Device: d.Name,
		Action: action, Repeatable: action.repeatable(), Key: key, ExpiresAt: time.Now().Add(expiry)})
}

// Do sends a command and waits for its observed result.
func (s *Service) Do(ctx context.Context, user uuid.UUID, name string, action Action, key string) (Command, error) {
	c, err := s.Send(ctx, user, name, action, key)
	if err != nil {
		return c, err
	}
	if c, err = s.wait(ctx, c); err != nil {
		return c, err
	}
	if c.Status == Undetermined && action == Shutdown {
		return s.confirmOff(ctx, user, c, key), nil
	}
	return c, nil
}

func (s *Service) wait(ctx context.Context, c Command) (Command, error) {
	for !c.Status.Final() {
		select {
		case <-ctx.Done():
			return c, context.Cause(ctx)
		case <-time.After(pollEvery):
		}
		if err := s.Sweep(ctx); err != nil {
			return c, err
		}
		var err error
		if c, err = s.Store.Command(ctx, c.UserID, c.ID); err != nil {
			return c, err
		}
	}
	return c, nil
}

// confirmOff asks another gateway about a computer that turned itself off, since it cannot tell.
func (s *Service) confirmOff(ctx context.Context, user uuid.UUID, c Command, key string) Command {
	d, err := s.find(ctx, user, c.Device, Query, c.DeviceID)
	if err != nil {
		return c // nobody else sees it; the result stays unknown
	}
	seen, err := s.send(ctx, user, d, Query, key+":confirm")
	if err == nil {
		seen, err = s.wait(ctx, seen)
	}
	if err != nil || seen.Status != Succeeded {
		return c
	}
	c.State = seen.State
	if seen.State == Off {
		c.Status, c.Detail = Succeeded, "another gateway sees it off"
	} else {
		c.Detail = fmt.Sprintf("another gateway still sees it %s", seen.State)
	}
	return c
}
