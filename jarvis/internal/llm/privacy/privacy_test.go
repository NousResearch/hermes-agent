package privacy

import (
	"context"
	"strings"
	"testing"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/llm"
)

type echo struct {
	got    llm.Request
	answer func(llm.Request) llm.Message
	split  int
}

func (*echo) Name() string { return "echo" }
func (e *echo) Complete(_ context.Context, r llm.Request, on llm.StreamFunc) (*llm.Response, error) {
	e.got = r
	m := e.answer(r)
	for s := m.Content; s != ""; {
		n := min(e.split, len(s))
		on.Emit(llm.EventText, s[:n])
		s = s[n:]
	}
	return &llm.Response{Message: m}, nil
}

func TestPersonalDataNeverLeavesAndComesBack(t *testing.T) {
	in := "Mande para ana@example.com e bia@example.com, CPF 529.982.247-25, CNPJ 11.222.333/0001-81, cartão 4111 1111 1111 1111, fone (81) 98765-4321. Chave nvapi-" + strings.Repeat("x9", 20)
	for split := 1; split < 12; split++ {
		e := &echo{split: split, answer: func(r llm.Request) llm.Message {
			return llm.Message{Content: "eco [[x]] [ " + r.Messages[0].Content, ToolCalls: []llm.ToolCall{{Arguments: `{"to":"[[EMAIL_2]]"}`}}}
		}}
		var streamed strings.Builder
		resp, err := Wrap(e, true).Complete(t.Context(), llm.Request{Messages: []llm.Message{{Role: llm.RoleUser, Content: in}}}, func(ev llm.StreamEvent) { streamed.WriteString(ev.Text) })
		if err != nil {
			t.Fatal(err)
		}
		sent := e.got.Messages[0].Content
		for _, secret := range []string{"ana@", "bia@", "529.982", "11.222.333", "4111", "98765", "nvapi-"} {
			if strings.Contains(sent, secret) {
				t.Fatalf("%q was sent: %s", secret, sent)
			}
		}
		if resp.Message.ToolCalls[0].Arguments != `{"to":"bia@example.com"}` {
			t.Errorf("arguments = %s", resp.Message.ToolCalls[0].Arguments)
		}
		if !strings.Contains(resp.Message.Content, "529.982.247-25") || strings.Contains(resp.Message.Content, "nvapi-") {
			t.Errorf("restored = %s", resp.Message.Content)
		}
		if streamed.String() != resp.Message.Content {
			t.Errorf("split %d: streamed %q, final %q", split, streamed.String(), resp.Message.Content)
		}
	}
}

func TestPlaceholdersAreStableAsTheConversationGrows(t *testing.T) {
	e := &echo{split: 9, answer: func(llm.Request) llm.Message { return llm.Message{Content: "ok"} }}
	msgs := []llm.Message{{Content: "a@x.com"}, {Content: "b@x.com"}}
	_, _ = Wrap(e, true).Complete(t.Context(), llm.Request{Messages: msgs}, nil)
	first := e.got.Messages
	_, _ = Wrap(e, true).Complete(t.Context(), llm.Request{Messages: append(msgs, llm.Message{Content: "c@x.com a@x.com"})}, nil)
	for i := range first {
		if first[i].Content != e.got.Messages[i].Content {
			t.Errorf("prefix changed at %d", i)
		}
	}
	if e.got.Messages[2].Content != "[[EMAIL_3]] [[EMAIL_1]]" {
		t.Errorf("got %q", e.got.Messages[2].Content)
	}
	if msgs[0].Content != "a@x.com" {
		t.Error("the caller's messages were modified")
	}
}

func TestOrdinaryNumbersSurvive(t *testing.T) {
	m := newMask(true)
	for _, s := range []string{"pedido 12345678901", "2026-12-29 10:30:00", "id 1234567890123456", "R$ 1.234.567,89", "192.168.10.20:8080"} {
		if got := m.hide(s); got != s {
			t.Errorf("%q became %q", s, got)
		}
	}
}
