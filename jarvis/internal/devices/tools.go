package devices

import (
	"context"
	"errors"
	"slices"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Tools returns the device tools. Each one is offered only to users with a device that can do it.
func (s *Service) Tools() []tools.Tool {
	out := []tools.Tool{&listTool{s}}
	for _, t := range []actionTool{
		{id: "computer.power_on", kind: Computer, action: PowerOn, effect: permissions.Write, about: "Turn on a computer over the network (Wake-on-LAN) and wait until it answers."},
		{id: "computer.shutdown", kind: Computer, action: Shutdown, effect: permissions.Destructive, about: "Shut down a computer. Unsaved work on it is lost."},
		{id: "computer.restart", kind: Computer, action: Restart, effect: permissions.Destructive, about: "Restart a computer. Unsaved work on it is lost."},
		{id: "computer.status", kind: Computer, action: Query, effect: permissions.Read, about: "Check now whether a computer is on."},
		{id: "device.turn_on", kind: Switch, action: TurnOn, effect: permissions.Write, about: "Turn on a device such as a lamp or an outlet."},
		{id: "device.turn_off", kind: Switch, action: TurnOff, effect: permissions.Write, about: "Turn off a device such as a lamp or an outlet."},
		{id: "device.status", kind: Switch, action: Query, effect: permissions.Read, about: "Check now whether a device is on."},
	} {
		t.s = s
		out = append(out, &t)
	}
	return out
}

type listTool struct{ s *Service }

func (*listTool) Definition() tools.Definition {
	return tools.Definition{ID: "device.list", Effect: permissions.Read, Location: tools.Device, Concurrency: tools.Shared, Idempotent: true,
		Permissions: []string{permissions.DeviceRead},
		Description: "List the user's computers and devices, what each can do, and the last state seen. The state may be old: use the status tools to check now.",
		Parameters:  `{"type":"object","additionalProperties":false,"properties":{}}`}
}

func (t *listTool) Available(ctx context.Context, p permissions.Principal) bool {
	all, err := t.s.Store.Devices(ctx, p.UserID)
	return err == nil && len(all) > 0
}

func (t *listTool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	all, err := t.s.Store.Devices(ctx, c.Principal.UserID)
	if err != nil {
		return tools.Result{}, err
	}
	type item struct {
		Name       string     `json:"name"`
		Kind       Kind       `json:"kind"`
		Actions    []Action   `json:"actions"`
		LastState  State      `json:"last_state"`
		ObservedAt *time.Time `json:"observed_at"`
		Reachable  bool       `json:"gateway_online"`
	}
	out := make([]item, len(all))
	for i, d := range all {
		out[i] = item{d.Name, d.Kind, d.Actions, d.State, d.ObservedAt, d.online()}
	}
	return tools.JSON(map[string]any{"devices": out}), nil
}

type actionTool struct {
	s      *Service
	id     string
	kind   Kind
	action Action
	effect permissions.Effect
	about  string
}

func (t *actionTool) Definition() tools.Definition {
	need, mode := permissions.DeviceControl, tools.Scoped
	if t.effect == permissions.Read {
		need = permissions.DeviceRead
	}
	// Repeating the call is safe: the command has the call as its key and is created only once.
	return tools.Definition{ID: t.id, Effect: t.effect, Location: tools.Device, Concurrency: mode, Idempotent: true, Timeout: expiry + ExecutionLimit + time.Minute,
		Permissions: []string{need},
		Description: t.about + ` The result is what was observed: "succeeded" means it was checked, "unknown" means it may or may not have happened.`,
		Parameters:  `{"type":"object","additionalProperties":false,"required":["device"],"properties":{"device":{"type":"string","minLength":1,"maxLength":100,"description":"Name of the device"}}}`}
}

func (t *actionTool) Available(ctx context.Context, p permissions.Principal) bool {
	all, err := t.s.Store.Devices(ctx, p.UserID)
	return err == nil && slices.ContainsFunc(all, func(d Device) bool { return d.Kind == t.kind && slices.Contains(d.Actions, t.action) })
}

func name(c tools.Call) string {
	var a struct{ Device string }
	_ = c.Bind(&a) // validated before
	return a.Device
}

func (t *actionTool) Scope(c tools.Call) tools.Scope {
	r := []string{"device/" + name(c)}
	if t.effect == permissions.Read {
		return tools.Scope{Reads: r}
	}
	return tools.Scope{Writes: r}
}

func (t *actionTool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	cmd, err := t.s.Do(ctx, c.Principal.UserID, name(c), t.action, "call:"+c.Principal.RunID.String()+":"+c.ID)
	switch {
	case errors.Is(err, apperr.ErrUnavailable):
		return tools.Result{}, tools.Failf(tools.KindUnavailable, "%v", err)
	case err != nil:
		return tools.Result{}, err
	case cmd.Status == Failed:
		return tools.Result{}, tools.Failf(tools.KindFailed, "%s", cmd.Detail)
	case cmd.Status == Expired:
		return tools.Result{}, tools.Failf(tools.KindUnavailable, "the gateway did not take the command in time, so nothing was done")
	case cmd.Status == Undetermined:
		return tools.Result{}, tools.Failf(tools.KindUnknownOutcome, "%s. Tell the user it could not be confirmed", cmd.Detail)
	}
	return tools.JSON(map[string]any{"device": cmd.Device, "status": cmd.Status, "observed_state": cmd.State, "detail": cmd.Detail}), nil
}
