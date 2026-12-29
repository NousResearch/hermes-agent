package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/devices"
)

// Client speaks the gateway protocol.
type Client struct {
	base, token string
	http        *http.Client
}

// NewClient checks the address. The token travels in every request, so plain HTTP is only accepted
// for this machine unless insecure is set.
func NewClient(base, token string, insecure bool) (*Client, error) {
	u, err := url.Parse(strings.TrimRight(base, "/"))
	if err != nil || u.Host == "" || (u.Scheme != "https" && u.Scheme != "http") {
		return nil, errors.New("JARVIS_URL must be an http or https address")
	}
	if ip := net.ParseIP(u.Hostname()); u.Scheme == "http" && !insecure && u.Hostname() != "localhost" && (ip == nil || !ip.IsLoopback()) {
		return nil, errors.New("JARVIS_URL must use https, or set JARVIS_GATEWAY_INSECURE=true on a network you trust")
	}
	if token == "" {
		return nil, errors.New("JARVIS_GATEWAY_TOKEN is required")
	}
	c := &http.Client{Timeout: pollWait + 20*time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	return &Client{base: u.String(), token: token, http: c}, nil
}

// Announce says who this gateway is and what it controls.
func (c *Client) Announce(ctx context.Context, a devices.Announcement) error {
	return c.call(ctx, "PUT", "/v1/gateway", a, nil)
}

// Lease waits for a command. It returns nil when none came.
func (c *Client) Lease(ctx context.Context, instance string, wait time.Duration) (*devices.Lease, error) {
	var l *devices.Lease
	err := c.call(ctx, "POST", "/v1/gateway/lease", map[string]any{"instance_id": instance, "wait_seconds": int(wait.Seconds())}, &l)
	return l, err
}

// Start says the command is about to be executed.
func (c *Client) Start(ctx context.Context, l devices.Lease) error {
	return c.call(ctx, "POST", "/v1/gateway/commands/"+l.ID.String()+"/start", map[string]any{"token": l.Token}, nil)
}

// Finish delivers what was observed.
func (c *Client) Finish(ctx context.Context, l devices.Lease, r devices.Report) error {
	return c.call(ctx, "POST", "/v1/gateway/commands/"+l.ID.String()+"/result",
		map[string]any{"token": l.Token, "status": r.Status, "state": r.State, "detail": r.Detail}, nil)
}

func (c *Client) call(ctx context.Context, method, path string, body, out any) error {
	raw, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, bytes.NewReader(raw))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	switch {
	case err != nil:
		return err
	case resp.StatusCode == http.StatusNoContent:
		return nil
	case resp.StatusCode == http.StatusOK && out != nil:
		return json.Unmarshal(data, out)
	}
	var e struct {
		Error struct{ Message string }
	}
	_ = json.Unmarshal(data, &e) // an error page of a proxy is not JSON; the status is enough
	err = fmt.Errorf("the API answered %d %s", resp.StatusCode, e.Error.Message)
	if category := categories[resp.StatusCode]; category != nil {
		err = errors.Join(category, err)
	}
	return err
}

var categories = map[int]error{
	http.StatusBadRequest:   apperr.ErrInvalid,
	http.StatusUnauthorized: apperr.ErrUnauthorized,
	http.StatusForbidden:    apperr.ErrForbidden,
	http.StatusNotFound:     apperr.ErrNotFound,
	http.StatusConflict:     apperr.ErrConflict,
}
