package api

import (
	"context"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/memory"
)

// Operations of the memory group.
const (
	OpListMemories   Operation = "list_memories"
	OpCreateMemory   Operation = "create_memory"
	OpUpdateMemory   Operation = "update_memory"
	OpDeleteMemory   Operation = "delete_memory"
	OpConfirmMemory  Operation = "confirm_memory"
	OpSearchMemories Operation = "search_memories"
)

func (s *Service) memoryOperations() map[Operation]binding {
	return map[Operation]binding{
		OpListMemories:   {identity.ScopeAgent, operation(s.listMemories)},
		OpSearchMemories: {identity.ScopeAgent, operation(s.searchMemories)},
		OpCreateMemory:   {identity.ScopeManage, operation(s.createMemory)},
		OpUpdateMemory:   {identity.ScopeManage, operation(s.updateMemory)},
		OpDeleteMemory:   {identity.ScopeManage, operation(s.deleteMemory)},
		OpConfirmMemory:  {identity.ScopeManage, operation(s.confirmMemory)},
	}
}

// MemoryQuery lists or searches memories.
type MemoryQuery struct {
	Kind  string `query:"kind" json:"-"`
	Query string `query:"q" json:"-"`
	Limit int    `query:"limit" json:"-"`
}

func (r MemoryQuery) kinds() []memory.Kind {
	if r.Kind == "" {
		return nil
	}
	return []memory.Kind{memory.Kind(r.Kind)}
}

func (s *Service) listMemories(ctx context.Context, c identity.Caller, r MemoryQuery) (List[memory.Memory], error) {
	return list(s.Memory.List(ctx, c.User.ID, r.kinds()...))
}

func (s *Service) searchMemories(ctx context.Context, c identity.Caller, r MemoryQuery) (List[memory.Memory], error) {
	if r.Query == "" || len(r.Query) > 1000 {
		return List[memory.Memory]{}, apperr.Invalidf("q must have 1 to 1000 characters")
	}
	return list(s.Memory.Search(ctx, c.User.ID, r.Query, limitOr(r.Limit, 20, 100), r.kinds()...))
}

// MemoryRequest writes a memory in the user's own words.
type MemoryRequest struct {
	ID      uuid.UUID   `path:"id" json:"-"`
	Kind    memory.Kind `json:"kind"`
	Content string      `json:"content"`
}

func (s *Service) createMemory(ctx context.Context, c identity.Caller, r MemoryRequest) (memory.Memory, error) {
	saved, err := s.Memory.Apply(ctx, c.User.ID, memory.UserStated, []memory.Op{{Action: memory.Add, Kind: r.Kind, Content: r.Content}})
	if err != nil {
		return memory.Memory{}, err
	}
	if len(saved) == 0 {
		return memory.Memory{}, apperr.Conflictf("this is already remembered")
	}
	return saved[0], nil
}

func (s *Service) updateMemory(ctx context.Context, c identity.Caller, r MemoryRequest) (memory.Memory, error) {
	saved, err := s.Memory.Apply(ctx, c.User.ID, memory.UserStated, []memory.Op{{Action: memory.Change, ID: r.ID, Content: r.Content}})
	if err != nil {
		return memory.Memory{}, err
	}
	if len(saved) == 0 { // same text: the user is confirming it
		return s.Memory.Confirm(ctx, c.User.ID, r.ID)
	}
	return saved[0], nil
}

func (s *Service) deleteMemory(ctx context.Context, c identity.Caller, r ByID) (Empty, error) {
	_, err := s.Memory.Apply(ctx, c.User.ID, memory.UserStated, []memory.Op{{Action: memory.Remove, ID: r.ID}})
	return Empty{}, err
}

func (s *Service) confirmMemory(ctx context.Context, c identity.Caller, r ByID) (memory.Memory, error) {
	return s.Memory.Confirm(ctx, c.User.ID, r.ID)
}
