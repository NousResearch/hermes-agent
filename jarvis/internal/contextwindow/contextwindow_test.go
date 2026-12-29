package contextwindow

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

type stub struct {
	answer string
	err    error
	asked  string
}

func (*stub) Name() string { return "stub" }
func (s *stub) Complete(_ context.Context, r llm.Request, _ llm.StreamFunc) (*llm.Response, error) {
	s.asked = r.Messages[0].Content
	if s.err != nil {
		return nil, s.err
	}
	return &llm.Response{Message: llm.Message{Content: s.answer}, Finish: llm.FinishStop, Usage: llm.Usage{Input: 9}}, nil
}

// transcript builds: user, assistant, user, then n tool turns of size chars each.
func transcript(n, size int) []conversation.Message {
	out := []conversation.Message{
		{Role: llm.RoleUser, Content: "first goal"},
		{Role: llm.RoleAssistant, Content: "ok"},
		{Role: llm.RoleUser, Content: "LATEST REQUEST"},
	}
	for i := range n {
		id := string(rune('a' + i%26))
		out = append(out,
			conversation.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: id, Name: "fs_read", Arguments: "{}"}}},
			conversation.Message{Role: llm.RoleTool, ToolCallID: id, ToolName: "fs_read", Content: strings.Repeat("x", size)})
	}
	for i := range out {
		out[i].ID, out[i].Seq = int64(i+1), i+1
		if out[i].Kind == "" {
			out[i].Kind = conversation.KindMessage
		}
	}
	return out
}

func apply(msgs []conversation.Message, c conversation.Compaction) []conversation.Message {
	gone := map[int64]bool{}
	for _, id := range c.Remove {
		gone[id] = true
	}
	bySeq := map[int]conversation.Message{}
	for _, m := range msgs {
		if !gone[m.ID] {
			bySeq[m.Seq] = m
		}
	}
	for _, m := range c.Insert {
		bySeq[m.Seq] = m
	}
	var out []conversation.Message
	for s := 1; s <= len(msgs); s++ {
		if m, ok := bySeq[s]; ok {
			out = append(out, m)
		}
	}
	return out
}

// checkPaired fails if a tool call lost its result or a result lost its call.
func checkPaired(t *testing.T, msgs []conversation.Message) {
	t.Helper()
	open := map[string]bool{}
	for _, m := range msgs {
		if m.Role == llm.RoleTool {
			if !open[m.ToolCallID] {
				t.Fatalf("result %q without its call", m.ToolCallID)
			}
			delete(open, m.ToolCallID)
			continue
		}
		if len(open) > 0 {
			t.Fatalf("calls without results: %v", open)
		}
		for _, c := range m.ToolCalls {
			open[c.ID] = true
		}
	}
}

func TestPruningIsEnoughWhenResultsAreLarge(t *testing.T) {
	s := &stub{answer: "unused"}
	c := &Compactor{Provider: s, Window: 100_000}
	msgs := transcript(10, 8_000)
	out, err := c.Compact(t.Context(), uuid.New(), uuid.New(), msgs, 10_000)
	if err != nil || out.Summarised || s.asked != "" {
		t.Fatalf("out %+v err %v", out, err)
	}
	after := apply(msgs, out.Change)
	checkPaired(t, after)
	if len(after) != len(msgs) || EstimateMessages(after) != out.After || out.After > 10_000 {
		t.Errorf("%d messages, %d tokens, reported %d", len(after), EstimateMessages(after), out.After)
	}
}

func TestSummaryKeepsHeadTailAndLatestRequest(t *testing.T) {
	for n := 4; n < 40; n++ {
		s := &stub{answer: "## Goal\nx"}
		c := &Compactor{Provider: s, Window: 100_000}
		msgs := transcript(n, 900) // too small to prune
		target := EstimateMessages(msgs) / 2
		out, err := c.Compact(t.Context(), uuid.New(), uuid.New(), msgs, target)
		if err != nil || !out.Summarised {
			t.Fatalf("n=%d: %v", n, err)
		}
		after := apply(msgs, out.Change)
		checkPaired(t, after)
		var all string
		for _, m := range after {
			all += m.Content + "|"
		}
		if !strings.Contains(all, "LATEST REQUEST") || !strings.Contains(all, "first goal") || !strings.Contains(all, SummaryPrefix) {
			t.Fatalf("n=%d: lost something", n)
		}
		if EstimateMessages(after) >= EstimateMessages(msgs) {
			t.Errorf("n=%d: did not shrink", n)
		}
		if after[len(after)-1].ID != msgs[len(msgs)-1].ID {
			t.Errorf("n=%d: the end of the conversation was replaced", n)
		}
	}
}

func TestSecondSummaryMergesTheFirst(t *testing.T) {
	msgs := transcript(12, 900)
	msgs[3] = conversation.Message{ID: 4, Seq: 4, Role: llm.RoleUser, Kind: conversation.KindSummary, Content: SummaryPrefix + "\n\nOLD FACTS"}
	msgs[4] = conversation.Message{ID: 5, Seq: 5, Role: llm.RoleAssistant, Kind: conversation.KindMessage, Content: "password: hunter2hunter2"}
	s := &stub{answer: "merged"}
	c := &Compactor{Provider: s, Window: 100_000}
	out, err := c.Compact(t.Context(), uuid.New(), uuid.New(), msgs, 1_500)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s.asked, "<previous_summary>") || !strings.Contains(s.asked, "OLD FACTS") || strings.Contains(s.asked, "hunter2") {
		t.Errorf("prompt = %s", s.asked[:400])
	}
	n := 0
	for _, m := range apply(msgs, out.Change) {
		if m.Kind == conversation.KindSummary {
			n++
		}
	}
	if n != 1 {
		t.Errorf("%d summaries", n)
	}
}

func TestFailedSummaryChangesNothing(t *testing.T) {
	boom := errors.New("boom")
	c := &Compactor{Provider: &stub{err: boom}, Window: 100_000}
	out, err := c.Compact(t.Context(), uuid.New(), uuid.New(), transcript(12, 900), 1_000)
	if !errors.Is(err, boom) || len(out.Change.Remove) != 0 {
		t.Errorf("out %+v err %v", out.Change, err)
	}
	if _, err := c.Compact(t.Context(), uuid.New(), uuid.New(), transcript(0, 0), 1_000); !errors.Is(err, ErrNothingToCompact) {
		t.Errorf("short transcript: %v", err)
	}
}
