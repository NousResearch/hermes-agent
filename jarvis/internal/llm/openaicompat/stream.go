package openaicompat

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

type wireError struct {
	Message string `json:"message"`
	Code    any    `json:"code"`
	Type    string `json:"type"`
	plain   string
}

// UnmarshalJSON also accepts servers that send the error as a bare string.
func (e *wireError) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		return json.Unmarshal(b, &e.plain)
	}
	type raw wireError
	return json.Unmarshal(b, (*raw)(e))
}

func (e *wireError) text() string {
	if e.plain != "" {
		return e.plain
	}
	if code, ok := e.Code.(string); ok && code != "" && e.Message != "" {
		return e.Message + " (" + code + ")"
	}
	return e.Message
}

type delta struct {
	Content          *string    `json:"content"`
	ReasoningContent *string    `json:"reasoning_content"`
	Reasoning        *string    `json:"reasoning"`
	ToolCalls        []WireCall `json:"tool_calls"`
}

// chunk is a piece of a stream, or a whole answer when Message is set instead of Delta.
type chunk struct {
	Model   string `json:"model"`
	Choices []struct {
		Delta        delta  `json:"delta"`
		Message      *delta `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int64 `json:"prompt_tokens"`
		CompletionTokens int64 `json:"completion_tokens"`
		PromptDetails    struct {
			CachedTokens int64 `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
		CompletionDetails struct {
			ReasoningTokens int64 `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
	Error *wireError `json:"error"`
}

// assembler builds the answer from chunks.
type assembler struct {
	emit      llm.StreamFunc
	model     string
	text      strings.Builder
	reasoning strings.Builder
	calls     []*callBuilder
	finish    string
	usage     llm.Usage
	done      bool
}

type callBuilder struct {
	index    int
	id, name string
	args     strings.Builder
}

func newAssembler(emit llm.StreamFunc) *assembler { return &assembler{emit: emit} }

func (a *assembler) add(ch chunk) {
	if ch.Model != "" {
		a.model = ch.Model
	}
	if u := ch.Usage; u != nil {
		a.usage = llm.Usage{Input: u.PromptTokens, Output: u.CompletionTokens, Cached: u.PromptDetails.CachedTokens, Reasoning: u.CompletionDetails.ReasoningTokens}
	}
	if len(ch.Choices) == 0 {
		return
	}
	choice := ch.Choices[0]
	d := choice.Delta
	if choice.Message != nil {
		d = *choice.Message
	}
	reasoning := d.ReasoningContent
	if reasoning == nil {
		reasoning = d.Reasoning
	}
	if reasoning != nil && *reasoning != "" {
		a.reasoning.WriteString(*reasoning)
		a.emit.Emit(llm.EventReasoning, *reasoning)
	}
	if d.Content != nil && *d.Content != "" {
		a.text.WriteString(*d.Content)
		a.emit.Emit(llm.EventText, *d.Content)
	}
	for i, tc := range d.ToolCalls {
		a.addCall(i, tc)
	}
	if choice.FinishReason != "" {
		a.finish = choice.FinishReason
	}
}

func (a *assembler) addCall(position int, tc WireCall) {
	index := position
	if tc.Index != nil {
		index = *tc.Index
	}
	i := slices.IndexFunc(a.calls, func(b *callBuilder) bool { return b.index == index })
	// Some servers send every call with index 0; a new ID then means a new call.
	if i >= 0 && tc.ID != "" && a.calls[i].id != "" && tc.ID != a.calls[i].id {
		if i = slices.IndexFunc(a.calls, func(b *callBuilder) bool { return b.id == tc.ID }); i < 0 {
			index = len(a.calls)
		}
	}
	if i < 0 {
		a.calls = append(a.calls, &callBuilder{index: index})
		i = len(a.calls) - 1
	}
	b := a.calls[i]
	if tc.ID != "" {
		b.id = tc.ID
	}
	if tc.Function.Name != "" && b.name == "" {
		b.name = tc.Function.Name
	}
	b.args.WriteString(tc.Function.Arguments)
}

func (a *assembler) response() (*llm.Response, error) {
	m := llm.Message{Role: llm.RoleAssistant, Content: a.text.String(), Reasoning: a.reasoning.String()}
	for _, b := range a.calls {
		m.ToolCalls = append(m.ToolCalls, llm.ToolCall{ID: b.id, Name: b.name, Arguments: b.args.String()})
	}
	finish := llm.FinishReason(a.finish)
	switch a.finish {
	case "function_call":
		finish = llm.FinishToolCalls
	case "stop", "tool_calls", "length", "content_filter":
	default:
		finish = llm.FinishStop
	}
	if len(m.ToolCalls) > 0 && finish == llm.FinishStop {
		finish = llm.FinishToolCalls
	}
	if m.Content == "" && len(m.ToolCalls) == 0 && m.Reasoning == "" && finish != llm.FinishFilter && finish != llm.FinishLength {
		return nil, errors.New("the answer is empty")
	}
	return &llm.Response{Message: m, Finish: finish, Usage: a.usage, Model: a.model}, nil
}

const maxEventBytes = 4 << 20

// eventReader yields the data of server-sent events.
type eventReader struct{ s *bufio.Scanner }

func newEventReader(r io.Reader) *eventReader {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 0, 64<<10), maxEventBytes)
	return &eventReader{s}
}

func (e *eventReader) next() (string, error) {
	var data []string
	for e.s.Scan() {
		line := strings.TrimSuffix(e.s.Text(), "\r")
		if line == "" {
			if len(data) > 0 {
				return strings.Join(data, "\n"), nil
			}
			continue
		}
		if v, ok := strings.CutPrefix(line, "data:"); ok {
			data = append(data, strings.TrimPrefix(v, " "))
		}
	}
	if err := e.s.Err(); err != nil {
		return "", err
	}
	if len(data) > 0 {
		return strings.Join(data, "\n"), nil
	}
	return "", io.EOF
}

// idleWatch cancels a request that stays silent for too long. A plain deadline would also kill long
// answers that are still arriving.
type idleWatch struct {
	parent context.Context
	ctx    context.Context
	cancel context.CancelFunc
	timer  *time.Timer
	idle   time.Duration
	fired  atomic.Bool
}

func newIdleWatch(parent context.Context, idle time.Duration) *idleWatch {
	w := &idleWatch{parent: parent, idle: idle}
	w.ctx, w.cancel = context.WithCancel(parent)
	w.timer = time.AfterFunc(idle, func() {
		w.fired.Store(true)
		w.cancel()
	})
	return w
}

func (w *idleWatch) touch()      { w.timer.Reset(w.idle) }
func (w *idleWatch) idled() bool { return w.fired.Load() }
func (w *idleWatch) stop()       { w.timer.Stop(); w.cancel() }
