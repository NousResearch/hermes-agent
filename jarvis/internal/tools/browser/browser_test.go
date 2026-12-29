package browser

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/chromedp/chromedp"
	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

func chrome(t *testing.T) string {
	t.Helper()
	path := os.Getenv("JARVIS_TEST_CHROME")
	if path == "" {
		if os.Getenv("CI") != "" {
			t.Fatal("JARVIS_TEST_CHROME must name a Chromium executable")
		}
		t.Skip("JARVIS_TEST_CHROME is not set")
	}
	return path
}

type user struct {
	t       *testing.T
	tools   map[string]tools.Tool
	session uuid.UUID
}

func newUser(t *testing.T, b *Browser) user {
	u := user{t, map[string]tools.Tool{}, uuid.New()}
	for _, x := range b.Tools() {
		u.tools[x.Definition().ID] = x
	}
	return u
}

func (u user) call(id string, args map[string]any) tools.Call {
	raw, _ := json.Marshal(args)
	return tools.Call{ID: "1", Args: raw, Principal: permissions.Principal{SessionID: u.session}}
}

func (u user) do(id string, args map[string]any) (string, error) {
	r, err := u.tools[id].Execute(u.t.Context(), u.call(id, args))
	return r.Text, err
}

func (u user) must(id string, args map[string]any) string {
	u.t.Helper()
	out, err := u.do(id, args)
	if err != nil {
		u.t.Fatalf("%s %v: %v", id, args, err)
	}
	return out
}

func ref(t *testing.T, page, label string) string {
	t.Helper()
	for line := range strings.SplitSeq(page, "\n") {
		if strings.HasPrefix(line, "[e") && strings.Contains(line, label) {
			return line[1:strings.IndexByte(line, ']')]
		}
	}
	t.Fatalf("no element %q in %s", label, page)
	return ""
}

func kind(err error) string {
	var f *tools.Failure
	if errors.As(err, &f) {
		return f.Kind
	}
	return fmt.Sprint(err)
}

const shop = `<!doctype html><title>Shop</title><h1>Shop</h1><p id=stock></p>
<script>
 document.getElementById("stock").textContent = "Loaded by " + "script";
 async function add() { await new Promise(r => setTimeout(r, 100)); document.getElementById("stock").textContent = "In the cart"; }
 function rename() { document.getElementById("buy").textContent = "Delete my account"; }
</script>
<button id=buy onclick="add()">Buy</button> <button onclick="alert('hello from the page')">Greet</button>
<form action="/search" target=_blank><input name=q placeholder="Search here"><input type=password name=p aria-label="Your password"><button>Go</button></form>
<a href="/next" target=_blank>Next page</a> <button style="display:none">Hidden trap</button>`

func TestBrowser(t *testing.T) {
	t.Parallel()
	path := chrome(t)
	site := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		switch r.URL.Path {
		case "/search":
			fmt.Fprintf(w, "<title>Results</title><ul><li>one for %s</li><li>two</li></ul>", r.URL.Query().Get("q"))
		case "/next":
			http.SetCookie(w, &http.Cookie{Name: "who", Value: "first"})
			fmt.Fprint(w, "<title>Next</title><p>arrived")
		case "/cookies":
			fmt.Fprintf(w, "<p>cookies: [%s]", r.Header.Get("Cookie"))
		case "/slow":
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
		case "/file":
			w.Header().Set("Content-Disposition", "attachment; filename=x.bin")
			fmt.Fprint(w, "data")
		default:
			fmt.Fprint(w, shop)
		}
	}))
	defer site.Close()
	// The test site is on this machine, which the real dialer refuses, so it answers as shop.test.
	dial := func(ctx context.Context, network, address string) (net.Conn, error) {
		if strings.HasPrefix(address, "shop.test:") {
			return new(net.Dialer).DialContext(ctx, network, site.Listener.Addr().String())
		}
		return security.PublicDialer(time.Second).DialContext(ctx, network, address)
	}
	b := New(path, dial, slog.New(slog.DiscardHandler))
	defer b.Close()
	u := newUser(t, b)

	if _, err := u.do("browser.extract", nil); kind(err) != tools.KindConflict {
		t.Errorf("reading before opening: %v", err)
	}
	page := u.must("browser.navigate", map[string]any{"url": "http://shop.test/"})
	if !strings.Contains(page, "Loaded by script") || !strings.Contains(page, "Title: Shop") || strings.Contains(page, "Hidden trap") {
		t.Fatalf("page: %s", page)
	}

	buy := ref(t, page, "Buy")
	a := u.tools["browser.click"].(tools.Assessor).Assess(u.call("browser.click", map[string]any{"ref": buy}))
	if !strings.Contains(a.Reason, `button "Buy" on http://shop.test/`) {
		t.Errorf("the approval says %q", a.Reason)
	}
	if out := u.must("browser.click", map[string]any{"ref": buy}); !strings.Contains(out, "In the cart") {
		t.Errorf("after the click: %s", out)
	}
	if out := u.must("browser.click", map[string]any{"ref": ref(t, page, "Greet")}); !strings.Contains(out, "alert: hello from the page") {
		t.Errorf("the dialog was not reported: %s", out)
	}
	if out := u.must("browser.extract", map[string]any{"selector": "#stock"}); out != "In the cart" {
		t.Errorf("extracted %q", out)
	}
	if _, err := u.do("browser.extract", map[string]any{"selector": ".none"}); kind(err) != tools.KindNotFound {
		t.Errorf("empty selection: %v", err)
	}
	if _, err := u.do("browser.type", map[string]any{"ref": ref(t, page, "Your password"), "text": "x"}); kind(err) != tools.KindDenied {
		t.Errorf("password field: %v", err)
	}
	if a := u.tools["browser.type"].(tools.Assessor).Assess(u.call("", map[string]any{"ref": "e1", "text": "ghp_" + strings.Repeat("a1B2", 9)})); a.Verdict != permissions.Deny {
		t.Error("typing a credential was not refused")
	}
	if out := u.must("browser.type", map[string]any{"ref": ref(t, page, "Search here"), "text": "old"}); !strings.Contains(out, `= "old"`) {
		t.Errorf("typed: %s", out)
	}
	if out := u.must("browser.type", map[string]any{"ref": ref(t, page, "Search here"), "text": "café", "submit": true}); !strings.Contains(out, "one for café") {
		t.Errorf("search: %s", out)
	}

	// The page changes while a person decides: the approved click must not hit something else.
	page = u.must("browser.navigate", map[string]any{"url": "http://shop.test/"})
	tb, err := b.tab(u.session, false)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := run(t.Context(), tb, actionTime, evaluate("rename()")); err != nil {
		t.Fatal(err)
	}
	tb.mu.Unlock()
	if _, err := u.do("browser.click", map[string]any{"ref": ref(t, page, "Buy")}); kind(err) != tools.KindConflict {
		t.Errorf("the button changed, but: %v", err)
	}

	if out := u.must("browser.click", map[string]any{"ref": ref(t, page, "Next page")}); !strings.Contains(out, "arrived") {
		t.Errorf("link: %s", out)
	}
	if out := u.must("browser.navigate", map[string]any{"url": "http://shop.test/cookies"}); !strings.Contains(out, "who=first") {
		t.Errorf("own cookies: %s", out)
	}
	other := newUser(t, b)
	if out := other.must("browser.navigate", map[string]any{"url": "http://shop.test/cookies"}); !strings.Contains(out, "cookies: []") {
		t.Errorf("cookies crossed conversations: %s", out)
	}
	if _, err := u.do("browser.navigate", map[string]any{"url": "http://shop.test/file"}); err == nil {
		t.Error("a download was accepted")
	}

	ctx, cancel := context.WithCancel(t.Context())
	time.AfterFunc(200*time.Millisecond, cancel)
	if _, err := u.tools["browser.navigate"].Execute(ctx, u.call("", map[string]any{"url": "http://shop.test/slow"})); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled call: %v", err)
	}
	if out := u.must("browser.navigate", map[string]any{"url": "http://shop.test/"}); !strings.Contains(out, "Shop") {
		t.Errorf("after a cancelled call: %s", out)
	}
}

func TestBrowserCannotReachPrivateAddresses(t *testing.T) {
	t.Parallel()
	path := chrome(t)
	var hits atomic.Int32
	private := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits.Add(1) }))
	defer private.Close()
	outside := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/redirect" {
			http.Redirect(w, r, private.URL, http.StatusFound)
			return
		}
		w.Header().Set("Content-Type", "text/html")
		fmt.Fprintf(w, `<p id=out>waiting</p><img src=%q><script>
			const ws = new WebSocket(%q); ws.onerror = () => {};
			fetch(%q, {mode: "no-cors"}).then(r => r.type).catch(() => "failed").then(x => document.getElementById("out").textContent = "fetch " + x)</script>`,
			private.URL+"/image", "ws"+strings.TrimPrefix(private.URL, "http"), strings.Replace(private.URL, "127.0.0.1", "localhost", 1)+"/fetch")
	}))
	defer outside.Close()
	b := New(path, func(ctx context.Context, network, address string) (net.Conn, error) {
		if strings.HasPrefix(address, "evil.test:") {
			return new(net.Dialer).DialContext(ctx, network, outside.Listener.Addr().String())
		}
		return security.PublicDialer(time.Second).DialContext(ctx, network, address)
	}, slog.New(slog.DiscardHandler))
	defer b.Close()
	u := newUser(t, b)
	for _, url := range []string{private.URL, "file:///etc/passwd", "chrome://version", "http://169.254.169.254/", "javascript:alert(1)"} {
		if _, err := u.do("browser.navigate", map[string]any{"url": url}); kind(err) != tools.KindDenied {
			t.Errorf("%s: %v", url, err)
		}
	}
	u.must("browser.navigate", map[string]any{"url": "http://evil.test/"})
	time.Sleep(500 * time.Millisecond)
	u.must("browser.extract", nil)
	out, _ := u.do("browser.navigate", map[string]any{"url": "http://evil.test/redirect"})
	if out != "" && !strings.Contains(out, "network filter") {
		t.Errorf("redirect: %s", out)
	}
	if n := hits.Load(); n != 0 {
		t.Errorf("a page reached a private server %d times", n)
	}
}

func evaluate(js string) chromedp.Action[chromedp.Void] { return chromedp.Evaluate[chromedp.Void](js) }
