package memory

import (
	"context"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Tools returns the memory tools.
func (s *Service) Tools() []tools.Tool { return []tools.Tool{&manage{s}, &find{s}} }

type manage struct{ s *Service }

func (*manage) Definition() tools.Definition {
	return tools.Definition{ID: "memory.manage", Effect: permissions.Internal, Location: tools.Local, Idempotent: true,
		Permissions: []string{permissions.MemoryWrite},
		Description: `Remember, correct or forget something for future conversations. Kinds: "profile" for who the user is and how they like to work, "notes" for the environment and lessons learned, "fact" for anything else worth finding later. ` +
			`Save what will still matter in a month, in one short sentence each. Do not save progress of the current task, guesses about the user, or credentials. The batch is all or nothing.`,
		Parameters: `{"type":"object","additionalProperties":false,"required":["operations"],"properties":{"operations":{"type":"array","minItems":1,"maxItems":20,"items":{
			"type":"object","additionalProperties":false,"required":["action"],"properties":{
			"action":{"type":"string","enum":["add","replace","remove"]},
			"id":{"type":"string","format":"uuid","description":"For replace and remove; memory_search shows the ids"},
			"kind":{"type":"string","enum":["profile","notes","fact"],"description":"For add"},
			"content":{"type":"string","maxLength":2000,"description":"For add and replace"}}}}}}`}
}

func (t *manage) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Operations []Op }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	saved, err := t.s.Apply(ctx, c.Principal.UserID, AgentRecorded, a.Operations)
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(map[string]any{"saved": views(saved), "note": "Stored. Curated memories reach the prompt of new conversations."}), nil
}

type find struct{ s *Service }

func (*find) Definition() tools.Definition {
	return tools.Definition{ID: "memory.search", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Shared, Idempotent: true,
		Permissions: []string{permissions.MemoryRead},
		Description: "Search what you remember about the user. Without a query it lists everything of the given kind, with ids.",
		Parameters: `{"type":"object","additionalProperties":false,"properties":{"query":{"type":"string","maxLength":1000},
			"kind":{"type":"string","enum":["profile","notes","fact"]}}}`}
}

type view struct {
	ID        uuid.UUID `json:"id"`
	Kind      Kind      `json:"kind"`
	Content   string    `json:"content"`
	Confirmed bool      `json:"confirmed_by_user"`
}

func views(list []Memory) []view {
	out := make([]view, len(list))
	for i, m := range list {
		out[i] = view{m.ID, m.Kind, m.Content, m.Confirmed()}
	}
	return out
}

func (t *find) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		Query string
		Kind  Kind
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	var kinds []Kind
	if a.Kind != "" {
		kinds = []Kind{a.Kind}
	}
	var found []Memory
	var err error
	if a.Query == "" {
		found, err = t.s.List(ctx, c.Principal.UserID, kinds...)
	} else {
		found, err = t.s.Search(ctx, c.Principal.UserID, a.Query, 20, kinds...)
	}
	if err != nil {
		return tools.Result{}, err
	}
	return tools.JSON(map[string]any{"memories": views(found[:min(len(found), 200)])}), nil
}
