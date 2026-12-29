// Package privacy keeps personal data and credentials out of third-party inference requests.
//
// Personal data is replaced by stable placeholders before sending and restored in the answer, so the
// model can still say "write to [[EMAIL_1]]" and the tool receives the real address. Credentials are
// removed for good. Detection is heuristic; it lowers exposure and does not make a prototype
// endpoint suitable for confidential data.
package privacy

import (
	"context"
	"fmt"
	"regexp"
	"strings"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
)

// Provider decorates another provider.
type Provider struct {
	next llm.Provider
	pii  bool
}

// Wrap always removes credentials; pii also masks personal data.
func Wrap(next llm.Provider, pii bool) *Provider { return &Provider{next, pii} }

// Name implements llm.Provider.
func (p *Provider) Name() string { return p.next.Name() }

// Complete implements llm.Provider.
func (p *Provider) Complete(ctx context.Context, req llm.Request, onEvent llm.StreamFunc) (*llm.Response, error) {
	m := newMask(p.pii)
	req.System = m.hide(req.System)
	messages := make([]llm.Message, len(req.Messages))
	for i, msg := range req.Messages {
		msg.Content = m.hide(msg.Content)
		msg.Reasoning = m.hide(msg.Reasoning)
		calls := make([]llm.ToolCall, len(msg.ToolCalls))
		for j, c := range msg.ToolCalls {
			c.Arguments = m.hide(c.Arguments)
			calls[j] = c
		}
		msg.ToolCalls = calls
		messages[i] = msg
	}
	req.Messages = messages

	text, reasoning := &restorer{m: m}, &restorer{m: m}
	resp, err := p.next.Complete(ctx, req, func(e llm.StreamEvent) {
		switch e.Kind {
		case llm.EventReset:
			text.held, reasoning.held = "", ""
			onEvent.Emit(e.Kind, "")
		case llm.EventText:
			emitNonEmpty(onEvent, e.Kind, text.push(e.Text))
		case llm.EventReasoning:
			emitNonEmpty(onEvent, e.Kind, reasoning.push(e.Text))
		}
	})
	if err != nil {
		return nil, err
	}
	emitNonEmpty(onEvent, llm.EventReasoning, reasoning.flush())
	emitNonEmpty(onEvent, llm.EventText, text.flush())
	resp.Message.Content = m.show(resp.Message.Content)
	resp.Message.Reasoning = m.show(resp.Message.Reasoning)
	for i := range resp.Message.ToolCalls {
		resp.Message.ToolCalls[i].Arguments = m.show(resp.Message.ToolCalls[i].Arguments)
	}
	return resp, nil
}

// Embedder decorates an embedder the same way. Placeholders are not restored: vectors have no text.
type Embedder struct {
	next llm.Embedder
	pii  bool
}

// WrapEmbedder always removes credentials; pii also masks personal data.
func WrapEmbedder(next llm.Embedder, pii bool) *Embedder { return &Embedder{next, pii} }

// Model implements llm.Embedder.
func (e *Embedder) Model() string { return e.next.Model() }

// Embed implements llm.Embedder.
func (e *Embedder) Embed(ctx context.Context, kind llm.EmbedKind, texts []string) ([][]float32, error) {
	masked := make([]string, len(texts))
	for i, t := range texts {
		masked[i] = newMask(e.pii).hide(t)
	}
	return e.next.Embed(ctx, kind, masked)
}

func emitNonEmpty(f llm.StreamFunc, kind llm.EventKind, s string) {
	if s != "" {
		f.Emit(kind, s)
	}
}

// mask numbers each distinct value by first appearance. Messages are append-only, so a value keeps
// its number from one request to the next and the provider's prefix cache still matches.
type mask struct {
	pii     bool
	byValue map[string]string
	byName  map[string]string
	count   map[string]int
}

func newMask(pii bool) *mask {
	return &mask{pii: pii, byValue: map[string]string{}, byName: map[string]string{}, count: map[string]int{}}
}

var detectors = []struct {
	label string
	re    *regexp.Regexp
	valid func(digits string) bool
}{
	{"EMAIL", regexp.MustCompile(`\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b`), nil},
	{"CNPJ", regexp.MustCompile(`\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b`), validCNPJ},
	{"CARD", regexp.MustCompile(`\b\d(?:[ -]?\d){12,18}\b`), validCard},
	{"CPF", regexp.MustCompile(`\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b`), validCPF},
	{"PHONE", regexp.MustCompile(`(?:\+\d{1,3}[ -]?)?\(\d{2,3}\)[ -]?\d{4,5}[ -]?\d{4}\b|\+\d{1,3}[ -]?\d{2,3}[ -]?\d{3,5}[ -]?\d{4}\b|\b\d{2} 9?\d{4}-\d{4}\b`), nil},
}

func (m *mask) hide(s string) string {
	s = security.RedactSecrets(s)
	if !m.pii || s == "" {
		return s
	}
	for _, d := range detectors {
		s = d.re.ReplaceAllStringFunc(s, func(v string) string {
			if d.valid != nil && !d.valid(onlyDigits(v)) {
				return v
			}
			if name, ok := m.byValue[v]; ok {
				return name
			}
			m.count[d.label]++
			name := fmt.Sprintf("[[%s_%d]]", d.label, m.count[d.label])
			m.byValue[v], m.byName[name] = name, v
			return name
		})
	}
	return s
}

var placeholder = regexp.MustCompile(`\[\[[A-Z]+_\d+\]\]`)

func (m *mask) show(s string) string {
	if len(m.byName) == 0 {
		return s
	}
	return placeholder.ReplaceAllStringFunc(s, func(name string) string {
		if v, ok := m.byName[name]; ok {
			return v
		}
		return name
	})
}

// restorer replaces placeholders in a stream, holding back a tail that may be the start of one.
type restorer struct {
	m    *mask
	held string
}

const maxPlaceholder = 16

func (r *restorer) push(s string) string {
	s = r.held + s
	r.held = ""
	if len(r.m.byName) == 0 {
		return s
	}
	if i := strings.LastIndex(s, "[["); i >= 0 && !strings.Contains(s[i:], "]]") && len(s)-i < maxPlaceholder {
		s, r.held = s[:i], s[i:]
	} else if strings.HasSuffix(s, "[") {
		s, r.held = s[:len(s)-1], "["
	}
	return r.m.show(s)
}

func (r *restorer) flush() string {
	s := r.m.show(r.held)
	r.held = ""
	return s
}

func onlyDigits(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' {
			return r
		}
		return -1
	}, s)
}

func validCPF(d string) bool {
	return len(d) == 11 && !sameDigit(d) && checkDigit(d[:9], 10) == d[9] && checkDigit(d[:10], 11) == d[10]
}

// checkDigit computes a modulo-11 digit with descending weights.
func checkDigit(d string, weight int) byte {
	sum := 0
	for i := range len(d) {
		sum += int(d[i]-'0') * (weight - i)
	}
	if r := sum % 11; r >= 2 {
		return byte('0' + 11 - r)
	}
	return '0'
}

func validCNPJ(d string) bool {
	if len(d) != 14 || sameDigit(d) {
		return false
	}
	weights := []int{6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2}
	for n := 12; n <= 13; n++ {
		sum := 0
		for i := range n {
			sum += int(d[i]-'0') * weights[13-n+i]
		}
		want := byte('0')
		if r := sum % 11; r >= 2 {
			want = byte('0' + 11 - r)
		}
		if d[n] != want {
			return false
		}
	}
	return true
}

func validCard(d string) bool {
	if len(d) < 13 || len(d) > 19 || sameDigit(d) {
		return false
	}
	sum := 0
	for i := range len(d) {
		n := int(d[len(d)-1-i] - '0')
		if i%2 == 1 {
			if n *= 2; n > 9 {
				n -= 9
			}
		}
		sum += n
	}
	return sum%10 == 0
}

func sameDigit(d string) bool { return strings.Count(d, d[:1]) == len(d) }
