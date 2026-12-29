package scheduler

import (
	"context"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Tool lets the agent manage schedules.
type Tool struct{ Service *Service }

// Definition implements tools.Tool.
func (*Tool) Definition() tools.Definition {
	return tools.Definition{ID: "schedule.manage", Effect: permissions.Write, Location: tools.Local,
		Permissions: []string{permissions.ScheduleWrite},
		Description: "Create, list, pause, resume or delete work that you will do later or repeatedly. The prompt runs in a new session that knows nothing of this conversation and has nobody to answer questions, so make it complete.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["action"],"properties":{
			"action":{"type":"string","enum":["create","list","pause","resume","delete"]},
			"id":{"type":"string","format":"uuid","description":"For pause, resume and delete"},
			"name":{"type":"string","maxLength":100},
			"prompt":{"type":"string","maxLength":20000},
			"schedule":{"type":"string","description":"\"30m\" for once in 30 minutes, \"every 2h\", a cron expression such as \"0 9 * * 1-5\", or a date and time such as 2027-01-31T09:00"},
			"timezone":{"type":"string","description":"IANA name such as America/Sao_Paulo; default UTC. Ask the user when it matters and you do not know it"},
			"tools":{"type":"array","items":{"type":"string"},"description":"Limit the work to these tools, by dotted ID; default is all"}}}`}
}

type toolArgs struct {
	Action string
	ID     uuid.UUID
	Request
}

// Assess implements tools.Assessor: listing changes nothing.
func (*Tool) Assess(c tools.Call) tools.Assessment {
	var a toolArgs
	_ = c.Bind(&a) // validated before
	return tools.Assessment{ReadOnly: a.Action == "list", Reason: a.Action + " a schedule"}
}

// Execute implements tools.Tool.
func (t *Tool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a toolArgs
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	user := c.Principal.UserID
	var out any
	var err error
	switch a.Action {
	case "create":
		out, err = t.Service.Create(ctx, user, a.Request)
	case "pause", "resume":
		out, err = t.Service.Enable(ctx, user, a.ID, a.Action == "resume")
	case "delete":
		out, err = map[string]any{"deleted": a.ID}, t.Service.Store.DeleteSchedule(ctx, user, a.ID)
	default:
		var all []Schedule
		all, err = t.Service.Store.Schedules(ctx, user)
		out = map[string]any{"schedules": append([]Schedule{}, all...)}
	}
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(out), nil
}
