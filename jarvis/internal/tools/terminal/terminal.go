// Package terminal runs shell commands. It is off by default.
//
// The policy reduces mistakes and obvious abuse; it is not a sandbox. An approved command runs with
// the rights of this process, so on a server run the worker in a container.
package terminal

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"mvdan.cc/sh/v3/syntax"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

const (
	defaultTimeout = 2 * time.Minute
	maxTimeout     = 10 * time.Minute
	keepOutput     = 256 << 10 // from each end
)

// Run is the terminal tool.
type Run struct {
	dir   string
	shell string
	lang  syntax.LangVariant
}

// New confines the working directory to dir. It fails when the host has no shell.
func New(dir string) (*Run, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if abs, err = filepath.EvalSymlinks(abs); err != nil {
		return nil, fmt.Errorf("workspace: %w", err)
	}
	// The policy must parse the same language that runs.
	if p, err := exec.LookPath("bash"); err == nil {
		return &Run{abs, p, syntax.LangBash}, nil
	}
	p, err := exec.LookPath("sh")
	if err != nil {
		return nil, errors.New("the terminal tool needs bash or sh")
	}
	return &Run{abs, p, syntax.LangPOSIX}, nil
}

type args struct {
	Command string `json:"command"`
	Dir     string `json:"dir"`
	Timeout int    `json:"timeout_seconds"`
}

// Definition implements tools.Tool.
func (*Run) Definition() tools.Definition {
	return tools.Definition{ID: "terminal.run", Effect: permissions.Write, Location: tools.Local, Untrusted: true, Timeout: maxTimeout + 15*time.Second,
		Permissions: []string{permissions.TerminalExec},
		Description: "Run a shell command in the workspace and return its exit code and output. There is no input and no terminal, so never run interactive programs. Prefer the fs tools for reading and editing files.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["command"],"properties":{
			"command":{"type":"string","minLength":1,"maxLength":20000},
			"dir":{"type":"string","description":"Directory relative to the workspace"},
			"timeout_seconds":{"type":"integer","minimum":1,"maximum":600,"description":"Default 120"}}}`}
}

// Assess implements tools.Assessor.
func (r *Run) Assess(c tools.Call) tools.Assessment {
	var a args
	if err := c.Bind(&a); err != nil {
		return tools.Assessment{Verdict: permissions.Deny, Reason: "invalid arguments"}
	}
	return judge(a.Command, r.lang)
}

// Execute implements tools.Tool. A non-zero exit code is a result, not a failure of the tool.
func (r *Run) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a args
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	dir, err := r.resolve(a.Dir)
	if err != nil {
		return tools.Result{}, err
	}
	limit := defaultTimeout
	if a.Timeout > 0 {
		limit = min(time.Duration(a.Timeout)*time.Second, maxTimeout)
	}
	cctx, cancel := context.WithTimeout(ctx, limit)
	defer cancel()
	cmd := exec.CommandContext(cctx, r.shell, "-c", a.Command) //nolint:gosec // judged by policy.go before
	cmd.Dir = dir
	cmd.Env = environment(r.dir)
	var out capture
	cmd.Stdout, cmd.Stderr = &out, &out
	isolate(cmd)
	cmd.WaitDelay = 3 * time.Second
	start := time.Now()
	err = cmd.Run()
	took := time.Since(start).Round(10 * time.Millisecond)
	var exit *exec.ExitError
	switch {
	case ctx.Err() != nil:
		return tools.Text(out.String()), ctx.Err()
	case cctx.Err() != nil:
		return tools.Text(out.String()), tools.Failf(tools.KindTimeout, "the command was stopped after %s", limit)
	case errors.As(err, &exit), errors.Is(err, exec.ErrWaitDelay), err == nil:
		return tools.Text(fmt.Sprintf("exit code: %d (%s)\n%s", cmd.ProcessState.ExitCode(), took, out.String())), nil
	default:
		return tools.Result{}, err
	}
}

// resolve keeps the working directory inside the workspace, links included.
func (r *Run) resolve(dir string) (string, error) {
	p, err := filepath.EvalSymlinks(filepath.Join(r.dir, filepath.Clean("/"+dir)))
	if err != nil {
		return "", tools.Failf(tools.KindNotFound, "%s does not exist in the workspace", dir)
	}
	if p != r.dir && !strings.HasPrefix(p, r.dir+string(filepath.Separator)) {
		return "", tools.Failf(tools.KindDenied, "%s is outside the workspace", dir)
	}
	return p, nil
}

// environment starts from nothing: the variables of this process hold credentials.
func environment(home string) []string {
	path := os.Getenv("PATH")
	if path == "" {
		path = "/usr/local/bin:/usr/bin:/bin"
	}
	env := []string{"PATH=" + path, "HOME=" + home, "TERM=dumb", "LANG=C.UTF-8", "PAGER=cat", "GIT_TERMINAL_PROMPT=0", "CI=1"}
	if tz := os.Getenv("TZ"); tz != "" {
		env = append(env, "TZ="+tz)
	}
	return env
}

// capture keeps the start and the end of the output, whatever its size.
type capture struct {
	head, tail bytes.Buffer
	dropped    int
}

func (c *capture) Write(p []byte) (int, error) {
	n := len(p)
	if room := keepOutput - c.head.Len(); room > 0 {
		k := min(room, len(p))
		c.head.Write(p[:k])
		p = p[k:]
	}
	c.tail.Write(p)
	if over := c.tail.Len() - keepOutput; over > keepOutput { // drop in large steps
		c.tail.Next(over)
		c.dropped += over
	}
	return n, nil
}

func (c *capture) String() string {
	tail := c.tail.Bytes()
	dropped := c.dropped
	if over := len(tail) - keepOutput; over > 0 {
		tail, dropped = tail[over:], dropped+over
	}
	if dropped == 0 {
		return c.head.String() + string(tail)
	}
	return c.head.String() + fmt.Sprintf("\n[… %d bytes dropped …]\n", dropped) + string(tail)
}
