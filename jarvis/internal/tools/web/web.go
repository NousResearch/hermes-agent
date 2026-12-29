// Package web reads public pages.
package web

import (
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
	"time"

	"golang.org/x/net/html"
	"golang.org/x/net/html/atom"
	"golang.org/x/net/html/charset"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

const (
	maxBody      = 5 << 20
	maxRedirects = 5
	userAgent    = "Mozilla/5.0 (compatible; JarvisAgent/1.0)"
)

// Fetch downloads a page as text.
type Fetch struct{ client *http.Client }

// NewFetch builds the tool on a transport, normally security.PublicTransport.
func NewFetch(t http.RoundTripper) *Fetch {
	return &Fetch{&http.Client{Transport: t, Timeout: 45 * time.Second, CheckRedirect: func(r *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirects {
			return errors.New("too many redirects")
		}
		_, err := security.CheckURL(r.URL.String())
		return err
	}}}
}

// Definition implements tools.Tool.
func (*Fetch) Definition() tools.Definition {
	return tools.Definition{ID: "web.fetch", Effect: permissions.Read, Location: tools.Remote, Concurrency: tools.Shared, Idempotent: true, Untrusted: true,
		Permissions: []string{permissions.NetFetch},
		Description: "Fetch a public http(s) URL and return its text. HTML is converted to readable text with links. It does not run scripts or log in.",
		Parameters:  `{"type":"object","additionalProperties":false,"required":["url"],"properties":{"url":{"type":"string","minLength":1,"maxLength":4000}}}`}
}

// Assess refuses URLs that carry a credential, a common way to leak one.
func (*Fetch) Assess(c tools.Call) tools.Assessment {
	var a struct{ URL string }
	if c.Bind(&a) == nil && security.HasSecret(a.URL) {
		return tools.Assessment{Verdict: permissions.Deny, Reason: "the URL seems to carry a credential"}
	}
	return tools.Assessment{}
}

// Execute implements tools.Tool.
func (f *Fetch) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct{ URL string }
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	u, err := security.CheckURL(a.URL)
	if err != nil {
		return tools.Result{}, tools.Failf(tools.KindDenied, "%v", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return tools.Result{}, err
	}
	req.Header.Set("User-Agent", userAgent)
	req.Header.Set("Accept", "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5")
	resp, err := f.client.Do(req)
	if errors.Is(err, security.ErrBlockedAddress) {
		return tools.Result{}, tools.Failf(tools.KindDenied, "that address is not public, so it cannot be fetched")
	}
	if err != nil {
		return tools.Result{}, tools.Failf(tools.KindFailed, "fetch failed: %v", err)
	}
	defer resp.Body.Close()
	kind, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if !readable(kind) {
		return tools.Result{}, tools.Failf(tools.KindFailed, "HTTP %d with content of type %q, which is not text", resp.StatusCode, kind)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	if err != nil {
		return tools.Result{}, tools.Failf(tools.KindFailed, "the download was cut: %v", err)
	}
	enc, _, _ := charset.DetermineEncoding(raw, resp.Header.Get("Content-Type"))
	if decoded, err := enc.NewDecoder().Bytes(raw); err == nil {
		raw = decoded
	}
	body := string(raw)
	if kind == "text/html" || kind == "application/xhtml+xml" || kind == "" {
		body = Text(body)
	}
	head := fmt.Sprintf("URL: %s\nStatus: %d\n\n", resp.Request.URL, resp.StatusCode)
	if len(raw) == maxBody {
		body += "\n[the page is larger than what was downloaded]"
	}
	return tools.Text(head + body), nil
}

func readable(kind string) bool {
	return kind == "" || strings.HasPrefix(kind, "text/") || strings.HasSuffix(kind, "json") || strings.HasSuffix(kind, "xml") || kind == "application/javascript"
}

// Text converts HTML to plain text, keeping headings, lists and link targets.
func Text(doc string) string {
	root, err := html.Parse(strings.NewReader(doc))
	if err != nil {
		return doc
	}
	var b strings.Builder
	render(root, &b)
	return squeeze(b.String())
}

func render(n *html.Node, b *strings.Builder) {
	switch n.Type {
	case html.TextNode:
		text := strings.Join(strings.Fields(n.Data), " ")
		if n.Data != "" && isSpace(n.Data[0]) {
			b.WriteByte(' ')
		}
		b.WriteString(text)
		if text != "" && isSpace(n.Data[len(n.Data)-1]) {
			b.WriteByte(' ')
		}
		return
	case html.ElementNode:
		if invisible(n) {
			return
		}
	default:
	}
	before, after := breaks(n.DataAtom)
	b.WriteString(before)
	for c := n.FirstChild; c != nil; c = c.NextSibling {
		render(c, b)
	}
	if n.DataAtom == atom.A {
		if href := attr(n, "href"); strings.HasPrefix(href, "http") {
			b.WriteString(" (" + href + ")")
		}
		b.WriteByte(' ')
	}
	b.WriteString(after)
}

// invisible drops code and hidden elements. Hidden text is a usual place for injected instructions.
func invisible(n *html.Node) bool {
	switch n.DataAtom {
	case atom.Script, atom.Style, atom.Noscript, atom.Template, atom.Svg, atom.Iframe, atom.Head:
		return true
	}
	style := strings.ReplaceAll(strings.ToLower(attr(n, "style")), " ", "")
	for _, a := range n.Attr {
		if a.Key == "hidden" {
			return true
		}
	}
	return attr(n, "aria-hidden") == "true" || strings.Contains(style, "display:none") || strings.Contains(style, "visibility:hidden") || strings.Contains(style, "font-size:0")
}

func breaks(a atom.Atom) (before, after string) {
	switch a {
	case atom.H1, atom.H2, atom.H3, atom.H4, atom.H5, atom.H6:
		return "\n\n" + strings.Repeat("#", int(a.String()[1]-'0')) + " ", "\n"
	case atom.Li:
		return "\n- ", ""
	case atom.Br:
		return "\n", ""
	case atom.Td, atom.Th:
		return "", " | "
	case atom.P, atom.Div, atom.Section, atom.Article, atom.Tr, atom.Table, atom.Ul, atom.Ol, atom.Pre, atom.Blockquote, atom.Header, atom.Footer, atom.Main, atom.Nav, atom.Form:
		return "\n", "\n"
	default:
		return "", ""
	}
}

func attr(n *html.Node, key string) string {
	for _, a := range n.Attr {
		if a.Key == key {
			return a.Val
		}
	}
	return ""
}

func isSpace(c byte) bool { return c == ' ' || c == '\n' || c == '\t' || c == '\r' }

// squeeze trims lines and allows at most one empty line in a row.
func squeeze(s string) string {
	var out []string
	for line := range strings.SplitSeq(s, "\n") {
		line = strings.Join(strings.Fields(line), " ")
		if line == "" && (len(out) == 0 || out[len(out)-1] == "") {
			continue
		}
		out = append(out, line)
	}
	return strings.TrimSpace(strings.Join(out, "\n"))
}
