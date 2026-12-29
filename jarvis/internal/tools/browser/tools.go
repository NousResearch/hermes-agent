package browser

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/chromedp/chromedp"
	"github.com/chromedp/chromedp/kb"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

// Tools returns the browser tools.
func (b *Browser) Tools() []tools.Tool {
	return []tools.Tool{&navigate{b}, &extract{b}, &click{b}, &typing{b}}
}

func definition(id string, effect permissions.Effect, description, parameters string) tools.Definition {
	return tools.Definition{ID: id, Effect: effect, Location: tools.Remote, Untrusted: true, Idempotent: effect == permissions.Read, Timeout: 90 * time.Second,
		Permissions: []string{permissions.BrowserUse}, Description: description, Parameters: parameters}
}

func explain(err error) error {
	var f *tools.Failure
	switch {
	case errors.As(err, &f), errors.Is(err, context.Canceled), errors.Is(err, tools.ErrTimeout):
		return err
	case errors.Is(err, apperr.ErrConflict):
		return tools.Failf(tools.KindConflict, "%v", err)
	case errors.Is(err, apperr.ErrUnavailable):
		return tools.Failf(tools.KindUnavailable, "%v", err)
	default:
		return tools.Failf(tools.KindFailed, "the browser could not do it: %v", err)
	}
}

type navigate struct{ b *Browser }

func (*navigate) Definition() tools.Definition {
	return definition("browser.navigate", permissions.Read,
		"Open a public page in a real browser and return its text and the elements that can be used. Prefer web_fetch when the page needs no scripts. The page and its logins last while the conversation is active.",
		`{"type":"object","additionalProperties":false,"required":["url"],"properties":{"url":{"type":"string","minLength":1,"maxLength":4000}}}`)
}

func (*navigate) Assess(c tools.Call) tools.Assessment {
	var a struct{ URL string }
	if c.Bind(&a) == nil && security.HasSecret(a.URL) {
		return tools.Assessment{Verdict: permissions.Deny, Reason: "the URL seems to carry a credential"}
	}
	return tools.Assessment{}
}

func (n *navigate) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ URL string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	u, err := security.CheckURL(a.URL)
	if err != nil {
		return tools.Result{}, tools.Failf(tools.KindDenied, "%v", err)
	}
	t, err := n.b.tab(c.Principal.SessionID, true)
	if err != nil {
		return tools.Result{}, explain(err)
	}
	defer t.mu.Unlock()
	if err := t.navigate(ctx, u.String()); err != nil {
		return tools.Result{}, explain(err)
	}
	return tools.Text(t.render()), nil
}

type extract struct{ b *Browser }

func (*extract) Definition() tools.Definition {
	return definition("browser.extract", permissions.Read,
		"Read the open page again, or only the parts that match a CSS selector.",
		`{"type":"object","additionalProperties":false,"properties":{"selector":{"type":"string","maxLength":500}}}`)
}

const extractJS = `(sel, max) => { const all = [...document.querySelectorAll(sel)]; return { n: all.length, parts: all.slice(0, 100).map((e) => (e.innerText || e.textContent || "").trim().slice(0, max)) }; }`

func (x *extract) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Selector string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	t, err := x.b.tab(c.Principal.SessionID, false)
	if err != nil {
		return tools.Result{}, explain(err)
	}
	defer t.mu.Unlock()
	if a.Selector == "" {
		if err := t.look(ctx); err != nil {
			return tools.Result{}, explain(err)
		}
		return tools.Text(t.render()), nil
	}
	selector, _ := json.Marshal(a.Selector)
	type found struct {
		N     int      `json:"n"`
		Parts []string `json:"parts"`
	}
	out, err := run(ctx, t, actionTime, chromedp.Evaluate[found](fmt.Sprintf("(%s)(%s, %d)", extractJS, selector, maxText)))
	if err != nil {
		return tools.Result{}, explain(err)
	}
	if out.N == 0 {
		return tools.Result{}, tools.Failf(tools.KindNotFound, "nothing on the page matches that selector")
	}
	text := strings.Join(out.Parts, "\n---\n")
	if out.N > len(out.Parts) {
		text += fmt.Sprintf("\n[%d more matches]", out.N-len(out.Parts))
	}
	return tools.Text(text), nil
}

// seen describes an element of the last snapshot for the person who approves the action.
func (b *Browser) seen(c tools.Call, ref string) string {
	b.mu.Lock()
	t := b.tabs[c.Principal.SessionID]
	b.mu.Unlock()
	if t == nil {
		return ref
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	e, ok := t.find(ref)
	if !ok {
		return ref
	}
	return fmt.Sprintf("%s %q on %s", e.Kind, e.Label, clip(t.view.URL, 200))
}

// use locates an element and refuses it when it is no longer what the agent saw, since the page may
// have changed while a person was deciding.
func (t *tab) use(ctx context.Context, ref string) (string, error) {
	before, ok := t.find(ref)
	url := t.view.URL
	if !ok {
		return "", tools.Failf(tools.KindNotFound, "there is no element %q on the page as last read", ref)
	}
	selector := fmt.Sprintf(`[data-jarvis-ref=%q]`, ref)
	if err := t.look(ctx); err != nil {
		return "", err
	}
	if after, ok := t.find(ref); ok && t.view.URL == url && after.Kind == before.Kind && after.Label == before.Label {
		return selector, nil
	}
	return "", tools.Failf(tools.KindConflict, "the page changed since it was last read; read it again with browser_extract")
}

func (t *tab) do(ctx context.Context, steps ...chromedp.Action[chromedp.Void]) error {
	_, err := run(ctx, t, actionTime, chromedp.Steps(steps...))
	return err
}

type click struct{ b *Browser }

func (*click) Definition() tools.Definition {
	return definition("browser.click", permissions.Write, "Click an element of the open page, by its ref, and return the page after it.",
		`{"type":"object","additionalProperties":false,"required":["ref"],"properties":{"ref":{"type":"string","pattern":"^e[0-9]{1,3}$","description":"Such as e12, from the last reading of the page"}}}`)
}

func (k *click) Assess(c tools.Call) tools.Assessment {
	var a struct{ Ref string }
	_ = c.Bind(&a) // validated before
	return tools.Assessment{Reason: "click " + k.b.seen(c, a.Ref)}
}

func (k *click) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ Ref string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	return k.b.act(ctx, c, a.Ref, func(t *tab, selector string) error {
		return t.do(ctx, chromedp.Click(chromedp.CSS(selector)))
	})
}

// sameWindow makes links and forms open in this tab, since a new window would be out of reach.
const sameWindow = `document.querySelectorAll('a[target],form[target]').forEach((e) => e.removeAttribute("target"))`

func (b *Browser) act(ctx context.Context, c tools.Call, ref string, do func(*tab, string) error) (tools.Result, error) {
	t, err := b.tab(c.Principal.SessionID, false)
	if err != nil {
		return tools.Result{}, explain(err)
	}
	defer t.mu.Unlock()
	selector, err := t.use(ctx, ref)
	if err != nil {
		return tools.Result{}, explain(err)
	}
	if err := t.do(ctx, chromedp.Evaluate[chromedp.Void](sameWindow)); err != nil {
		return tools.Result{}, explain(err)
	}
	if err := do(t, selector); err != nil {
		return tools.Result{}, explain(err)
	}
	if err := t.settle(ctx); err != nil {
		return tools.Result{}, explain(err)
	}
	if err := t.look(ctx); err != nil {
		return tools.Result{}, explain(err)
	}
	return tools.Text(t.render()), nil
}

type typing struct{ b *Browser }

func (*typing) Definition() tools.Definition {
	return definition("browser.type", permissions.Write, "Replace the text of a field of the open page, by its ref, optionally pressing Enter. Never type passwords or other credentials.",
		`{"type":"object","additionalProperties":false,"required":["ref","text"],"properties":{"ref":{"type":"string","pattern":"^e[0-9]{1,3}$"},"text":{"type":"string","maxLength":10000},"submit":{"type":"boolean","description":"Press Enter afterwards"}}}`)
}

type typingArgs struct {
	Ref, Text string
	Submit    bool
}

func (k *typing) Assess(c tools.Call) tools.Assessment {
	var a typingArgs
	_ = c.Bind(&a) // validated before
	if security.HasSecret(a.Text) {
		return tools.Assessment{Verdict: permissions.Deny, Reason: "the text seems to be a credential"}
	}
	verb := "type into "
	if a.Submit {
		verb = "type into and submit "
	}
	return tools.Assessment{Reason: verb + k.b.seen(c, a.Ref)}
}

func (k *typing) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a typingArgs
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	return k.b.act(ctx, c, a.Ref, func(t *tab, selector string) error {
		if e, _ := t.find(a.Ref); strings.HasPrefix(e.Kind, "password") {
			return tools.Failf(tools.KindDenied, "the agent does not fill password fields")
		}
		text := a.Text
		if a.Submit {
			text += kb.Enter
		}
		sel := chromedp.CSS(selector)
		return t.do(ctx, chromedp.Focus(sel),
			chromedp.Evaluate[chromedp.Void](fmt.Sprintf(`(() => { const e = document.querySelector(%q); if (e.isContentEditable) document.execCommand("selectAll"); else if (e.select) e.select(); })()`, selector)),
			chromedp.SendKeys(sel, text))
	})
}
