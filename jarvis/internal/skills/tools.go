package skills

import (
	"context"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Tools returns the skill tools.
func (s *Service) Tools() []tools.Tool {
	return []tools.Tool{&listTool{s}, &viewTool{s}, &proposeTool{s}}
}

type listTool struct{ s *Service }

func (*listTool) Definition() tools.Definition {
	return tools.Definition{ID: "skill.list", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Shared, Idempotent: true,
		Permissions: []string{permissions.SkillsRead},
		Description: "List the skills that can be opened, with what each one is for.",
		Parameters:  `{"type":"object","additionalProperties":false,"properties":{}}`}
}

func (t *listTool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	all, err := t.s.Available(ctx, c.Principal.UserID)
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(map[string]any{"skills": append([]Summary{}, all...)}), nil
}

type viewTool struct{ s *Service }

func (*viewTool) Definition() tools.Definition {
	return tools.Definition{ID: "skill.view", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Shared, Idempotent: true, MaxResultBytes: 120 << 10,
		Permissions: []string{permissions.SkillsRead},
		Description: "Open a skill, or one of the files that come with it.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["name"],"properties":{"name":{"type":"string","minLength":1},
			"file":{"type":"string","description":"One of the files listed when the skill was opened"}}}`}
}

func (t *viewTool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Name, File string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	d, err := t.s.Open(ctx, c.Principal.UserID, a.Name, a.File)
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(d), nil
}

type proposeTool struct{ s *Service }

func (*proposeTool) Definition() tools.Definition {
	return tools.Definition{ID: "skill.propose", Effect: permissions.Internal, Location: tools.Local,
		Permissions: []string{permissions.SkillsPropose},
		Description: "Propose a new skill, or a new version of one, after you learned a procedure worth repeating. The user reviews it; it is not available until then. Write steps, checks and pitfalls, not a story of this conversation.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["name","description","content","reason"],"properties":{
			"name":{"type":"string","maxLength":64,"description":"lowercase-with-hyphens"},
			"description":{"type":"string","maxLength":300,"description":"One line: when to use it"},
			"content":{"type":"string","description":"The whole procedure in Markdown"},
			"reason":{"type":"string","maxLength":500,"description":"Why it is worth keeping, for the user"}}}`}
}

func (t *proposeTool) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Name, Description, Content, Reason string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	v, err := t.s.Propose(ctx, c.Principal.UserID, a.Name, a.Description, a.Content, a.Reason)
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(map[string]any{"skill": v.Name, "version": v.Number, "status": v.Status, "note": "Waiting for the user's review. You cannot use it yet."}), nil
}
