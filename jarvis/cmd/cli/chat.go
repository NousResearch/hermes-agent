package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/agent"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/conversation"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	httptransport "github.com/gustavoz65/hermes-agent/jarvis/internal/transport/http"
)

// remote talks to a running API.
type remote struct {
	base  string
	token string
	http  *http.Client
}

func connect(env environment) (*remote, error) {
	base, _ := env.lookup("JARVIS_URL")
	if base == "" {
		base = "http://localhost:8080"
	}
	u, err := url.Parse(base)
	if err != nil || u.Host == "" {
		return nil, errors.New("JARVIS_URL is not a URL")
	}
	token, _ := env.lookup("JARVIS_TOKEN")
	if token == "" {
		return nil, errors.New("set JARVIS_TOKEN with a token from `jarvis token issue`")
	}
	return &remote{strings.TrimRight(base, "/"), token, &http.Client{}}, nil
}

func (r *remote) send(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var in io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		in = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, r.base+path, in)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+r.token)
	resp, err := r.http.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		defer resp.Body.Close()
		var e struct{ Error struct{ Message string } }
		if json.NewDecoder(io.LimitReader(resp.Body, 1<<16)).Decode(&e) != nil || e.Error.Message == "" {
			return nil, fmt.Errorf("the API answered %s", resp.Status)
		}
		return nil, errors.New(e.Error.Message)
	}
	return resp, nil
}

func (r *remote) call(ctx context.Context, method, path string, body, out any) error {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	resp, err := r.send(ctx, method, path, body)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if out == nil {
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

// runEvent is the part of an event the terminal shows.
type runEvent struct {
	Text       string                 `json:"text"`
	Content    string                 `json:"content"`
	Tool       string                 `json:"tool"`
	Status     conversation.RunStatus `json:"status"`
	StopReason string                 `json:"stop_reason"`
	Error      string                 `json:"error"`
	ErrorKind  string                 `json:"error_kind"`
}

// follower prints a stream. run and last let the caller reconnect where it stopped.
type follower struct {
	out     io.Writer
	run     string
	last    string
	printed bool // fragments of the current message were shown
	state   runEvent
}

func (f *follower) read(body io.Reader) error {
	return httptransport.ReadEvents(body, func(e httptransport.Event) error {
		if e.ID != "" {
			f.last = e.ID
		}
		var d runEvent
		if err := json.Unmarshal(e.Data, &d); err != nil {
			return err
		}
		switch e.Type {
		case agent.TextDelta:
			fmt.Fprint(f.out, printable(d.Text))
			f.printed = true
		case "message": // whole: the run may be executing in a process that does not stream to this one
			if !f.printed {
				fmt.Fprint(f.out, printable(d.Content))
			}
			f.printed = false
		case agent.StreamReset:
			fmt.Fprintln(f.out, "\n[answer restarted]")
			f.printed = false
		case "tool_started":
			fmt.Fprintf(f.out, "\n· %s\n", d.Tool)
		case "tool_finished":
			if d.ErrorKind != "" {
				fmt.Fprintf(f.out, "· %s: %s\n", d.Tool, d.ErrorKind)
			}
		case "run_status":
			f.state = d
		}
		return nil
	})
}

const chatHelp = `Commands: /new starts another conversation, /quit leaves, /help shows this. Ctrl-C cancels the answer.`

// chat holds a conversation in the terminal.
func chat(ctx context.Context, env environment, args []string) error {
	f := newFlags(env, "chat")
	message := f.String("m", "", "send one message and leave")
	id := f.String("session", "", "continue an existing conversation")
	if err := f.Parse(args); err != nil {
		return err
	}
	r, err := connect(env)
	if err != nil {
		return err
	}
	c := &chatter{env: env, api: r, in: bufio.NewReader(env.in), session: *id}
	if *message != "" {
		return c.turn(ctx, *message)
	}
	fmt.Fprintln(env.out, chatHelp)
	for {
		line, err := c.ask(ctx, "\n> ")
		switch {
		case errors.Is(err, io.EOF) || ctx.Err() != nil:
			return nil
		case err != nil:
			return err
		case line == "":
		case line == "/quit" || line == "/exit":
			return nil
		case line == "/help":
			fmt.Fprintln(env.out, chatHelp)
		case line == "/new":
			c.session = ""
		default:
			if err := c.turn(ctx, line); err != nil {
				if ctx.Err() != nil {
					return nil
				}
				fmt.Fprintln(env.err, "error:", err)
			}
		}
	}
}

type chatter struct {
	env     environment
	api     *remote
	in      *bufio.Reader
	session string
}

// ask reads a line without keeping the program alive after a signal.
func (c *chatter) ask(ctx context.Context, prompt string) (string, error) {
	fmt.Fprint(c.env.out, prompt)
	type answer struct {
		line string
		err  error
	}
	got := make(chan answer, 1)
	go func() {
		line, err := c.in.ReadString('\n')
		if line != "" {
			err = nil
		}
		got <- answer{strings.TrimSpace(line), err}
	}()
	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case a := <-got:
		return a.line, a.err
	}
}

// turn sends a message and follows the run through approvals and reconnections.
func (c *chatter) turn(ctx context.Context, message string) error {
	if c.session == "" {
		var s conversation.Session
		if err := c.api.call(ctx, http.MethodPost, "/v1/sessions", map[string]string{}, &s); err != nil {
			return err
		}
		c.session = s.ID.String()
	}
	f := &follower{out: c.env.out}
	resp, err := c.api.send(ctx, http.MethodPost, "/v1/sessions/"+c.session+"/runs", map[string]any{"message": message, "stream": true})
	if err != nil {
		return err
	}
	f.run = resp.Header.Get(httptransport.RunHeader)
	defer c.cancelOnInterrupt(ctx, f)
	for failures := 0; ; {
		err := f.read(resp.Body)
		resp.Body.Close()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			if failures++; failures > 5 {
				return fmt.Errorf("the connection keeps dropping: %w", err)
			}
			time.Sleep(time.Second)
		}
		switch {
		case f.state.Status == conversation.RunWaitingApproval:
			if err := c.approve(ctx, f.run); err != nil {
				return err
			}
		case f.state.Status.Final():
			fmt.Fprintln(c.env.out)
			if f.state.Status == conversation.RunFailed {
				return fmt.Errorf("the run stopped: %s %s", f.state.StopReason, f.state.Error)
			}
			return nil
		}
		// Queued again, paused and approved, or cut: go on from the last event.
		if resp, err = c.api.send(ctx, http.MethodPost, "/v1/runs/"+f.run+"/resume?after="+f.last, nil); err != nil {
			if resp, err = c.api.send(ctx, http.MethodGet, "/v1/runs/"+f.run+"/events?after="+f.last, nil); err != nil {
				return err
			}
		}
	}
}

func (c *chatter) cancelOnInterrupt(ctx context.Context, f *follower) {
	if ctx.Err() == nil || f.run == "" || f.state.Status.Final() {
		return
	}
	bg, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if err := c.api.call(bg, http.MethodPost, "/v1/runs/"+f.run+"/cancel", nil, nil); err == nil {
		fmt.Fprintln(c.env.out, "\n[cancelled]")
	}
}

// approve shows each pending action of the run with its exact arguments. Anything but yes denies.
func (c *chatter) approve(ctx context.Context, run string) error {
	var pending struct{ Data []permissions.Approval }
	if err := c.api.call(ctx, http.MethodGet, "/v1/approvals?status=pending", nil, &pending); err != nil {
		return err
	}
	for _, a := range pending.Data {
		if a.RunID.String() != run {
			continue
		}
		var pretty bytes.Buffer
		if json.Indent(&pretty, a.Arguments, "  ", "  ") != nil {
			pretty.Write(a.Arguments)
		}
		fmt.Fprintf(c.env.out, "\n%s wants to run (%s):\n  %s\n", a.ToolID, a.Reason, printable(pretty.String()))
		answer, err := c.ask(ctx, "Allow? [y/N, or why not] ")
		if err != nil {
			return err
		}
		decision := map[string]string{"decision": "deny"}
		switch strings.ToLower(answer) {
		case "y", "yes", "s", "sim":
			decision["decision"] = "approve"
		case "", "n", "no", "nao", "não":
		default:
			decision["note"] = answer
		}
		if err := c.api.call(ctx, http.MethodPost, "/v1/approvals/"+a.ID.String(), decision, nil); err != nil {
			return err
		}
	}
	return nil
}

// printable stops text from outside from controlling the terminal, for example to hide a command.
func printable(s string) string {
	return strings.Map(func(r rune) rune {
		if r != '\n' && r != '\t' && (r < 32 || r == 127 || (r >= 0x80 && r < 0xa0) || (r >= 0x202a && r <= 0x202e) || (r >= 0x2066 && r <= 0x2069)) {
			return '\uFFFD'
		}
		return r
	}, s)
}
