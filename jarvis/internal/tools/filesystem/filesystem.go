// Package filesystem gives the agent files inside one directory. os.Root resolves every path in the
// kernel relative to that directory, so ".." and symbolic links cannot leave it.
package filesystem

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

const (
	maxFileBytes = 10 << 20
	maxReadLines = 2_000
	maxLineBytes = 2_000
	maxEntries   = 500
	maxMatches   = 200
)

// Workspace is the directory the tools are confined to.
type Workspace struct{ root *os.Root }

// Open confines the tools to dir, which must exist.
func Open(dir string) (*Workspace, error) {
	r, err := os.OpenRoot(dir)
	if err != nil {
		return nil, fmt.Errorf("workspace: %w", err)
	}
	return &Workspace{r}, nil
}

// Close releases the directory.
func (w *Workspace) Close() error { return w.root.Close() }

// Tools returns the file tools.
func (w *Workspace) Tools() []tools.Tool {
	return []tools.Tool{&read{w}, &list{w}, &search{w}, &write{w}, &patch{w}}
}

// clean normalises a path the model wrote. The root enforces the confinement; this only gives equal
// paths equal names and refuses files that hold credentials.
func clean(p string) (string, error) {
	p = path.Clean("/" + strings.ReplaceAll(strings.TrimSpace(p), `\`, "/"))[1:]
	if p == "" {
		p = "."
	}
	if security.IsSecretPath(p) {
		return "", tools.Failf(tools.KindDenied, "%s usually holds credentials, so it cannot be read or written", p)
	}
	return p, nil
}

func scope(p string) string {
	c, err := clean(p)
	if err != nil || c == "." {
		return "fs"
	}
	return "fs/" + c
}

func explain(p string, err error) error {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return tools.Failf(tools.KindNotFound, "%s does not exist", p)
	case errors.Is(err, fs.ErrPermission):
		return tools.Failf(tools.KindDenied, "no permission to access %s", p)
	default:
		var pe *fs.PathError
		if errors.As(err, &pe) {
			return tools.Failf(tools.KindFailed, "%s: %v", p, pe.Err)
		}
		return err
	}
}

// load reads a text file whole.
func (w *Workspace) load(p string) ([]byte, fs.FileMode, error) {
	f, err := w.root.Open(p)
	if err != nil {
		return nil, 0, explain(p, err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, 0, explain(p, err)
	}
	switch {
	case info.IsDir():
		return nil, 0, tools.Failf(tools.KindInvalidArguments, "%s is a directory; use fs_list", p)
	case !info.Mode().IsRegular():
		return nil, 0, tools.Failf(tools.KindDenied, "%s is not a regular file", p)
	case info.Size() > maxFileBytes:
		return nil, 0, tools.Failf(tools.KindInvalidArguments, "%s has %d bytes; the limit is %d", p, info.Size(), maxFileBytes)
	}
	b, err := io.ReadAll(io.LimitReader(f, maxFileBytes+1))
	if err != nil {
		return nil, 0, explain(p, err)
	}
	if bytes.IndexByte(b[:min(len(b), 8000)], 0) >= 0 {
		return nil, 0, tools.Failf(tools.KindInvalidArguments, "%s is a binary file", p)
	}
	return b, info.Mode().Perm(), nil
}

// save replaces a file atomically: a crash leaves the old or the new content, never half of it.
func (w *Workspace) save(p string, content []byte, mode fs.FileMode) error {
	if dir := path.Dir(p); dir != "." {
		if err := w.root.MkdirAll(dir, 0o755); err != nil {
			return explain(dir, err)
		}
	}
	// Writing through a link would replace the link instead of its target.
	if info, err := w.root.Lstat(p); err == nil && !info.Mode().IsRegular() {
		return tools.Failf(tools.KindDenied, "%s is not a regular file", p)
	}
	tmp := path.Join(path.Dir(p), ".jarvis-"+uuid.NewString()+".tmp")
	f, err := w.root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return explain(p, err)
	}
	_, err = f.Write(content)
	err = errors.Join(err, f.Sync(), f.Close())
	if err == nil {
		err = w.root.Rename(tmp, p)
	}
	if err != nil {
		_ = w.root.Remove(tmp)
		return explain(p, err)
	}
	return nil
}

type read struct{ w *Workspace }

type pathArgs struct {
	Path string `json:"path"`
}

func (*read) Definition() tools.Definition {
	return tools.Definition{ID: "fs.read", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Scoped, Idempotent: true, Untrusted: true,
		Permissions: []string{permissions.FSRead},
		Description: "Read a text file of the workspace, with line numbers. Long files come in parts: pass offset to go on.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["path"],"properties":{
			"path":{"type":"string","description":"Path relative to the workspace"},
			"offset":{"type":"integer","minimum":1,"description":"First line, from 1"},
			"limit":{"type":"integer","minimum":1,"maximum":2000,"description":"Lines to read; default 500"}}}`}
}

func (*read) Scope(c tools.Call) tools.Scope { return tools.Scope{Reads: []string{scopeOf(c)}} }

func scopeOf(c tools.Call) string {
	var a pathArgs
	_ = c.Bind(&a) // validated before
	return scope(a.Path)
}

func (t *read) Execute(_ context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		pathArgs
		Offset, Limit int
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	p, err := clean(a.Path)
	if err != nil {
		return tools.Result{}, err
	}
	b, _, err := t.w.load(p)
	if err != nil {
		return tools.Result{}, err
	}
	lines := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	from := max(a.Offset, 1)
	limit := a.Limit
	if limit == 0 {
		limit = 500
	}
	if from > len(lines) {
		return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "%s has only %d lines", p, len(lines))
	}
	to := min(from-1+min(limit, maxReadLines), len(lines))
	var out strings.Builder
	for i := from; i <= to; i++ {
		fmt.Fprintf(&out, "%d\t%s\n", i, cut(lines[i-1]))
	}
	if to < len(lines) {
		fmt.Fprintf(&out, "[lines %d-%d of %d; continue with offset %d]\n", from, to, len(lines), to+1)
	}
	return tools.Text(out.String()), nil
}

func cut(s string) string {
	s = strings.TrimSuffix(s, "\r")
	if len(s) <= maxLineBytes {
		return s
	}
	return strings.ToValidUTF8(s[:maxLineBytes], "") + fmt.Sprintf("… [%d more bytes in this line]", len(s)-maxLineBytes)
}

type list struct{ w *Workspace }

func (*list) Definition() tools.Definition {
	return tools.Definition{ID: "fs.list", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Scoped, Idempotent: true, Untrusted: true,
		Permissions: []string{permissions.FSRead},
		Description: "List a directory of the workspace. With recursive, list everything below it.",
		Parameters: `{"type":"object","additionalProperties":false,"properties":{
			"path":{"type":"string","description":"Directory relative to the workspace; default is the workspace itself"},
			"recursive":{"type":"boolean"}}}`}
}

func (*list) Scope(c tools.Call) tools.Scope { return tools.Scope{Reads: []string{scopeOf(c)}} }

func (t *list) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		pathArgs
		Recursive bool
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	p, err := clean(a.Path)
	if err != nil {
		return tools.Result{}, err
	}
	var out strings.Builder
	n := 0
	err = fs.WalkDir(t.w.root.FS(), p, func(name string, d fs.DirEntry, err error) error {
		if err != nil {
			if name == p {
				return err
			}
			return nil // an unreadable subdirectory does not hide the rest
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if name == p {
			if !d.IsDir() {
				return tools.Failf(tools.KindInvalidArguments, "%s is a file; use fs_read", p)
			}
			return nil
		}
		if n++; n > maxEntries {
			return fs.SkipAll
		}
		out.WriteString(name)
		if d.IsDir() {
			out.WriteString("/\n")
			if !a.Recursive || skipDir(d.Name()) {
				return fs.SkipDir
			}
			return nil
		}
		if info, err := d.Info(); err == nil {
			fmt.Fprintf(&out, "\t%d bytes", info.Size())
		}
		out.WriteString("\n")
		return nil
	})
	if err != nil {
		return tools.Result{}, explain(p, err)
	}
	if n > maxEntries {
		fmt.Fprintf(&out, "[only the first %d entries; list a subdirectory]\n", maxEntries)
	}
	if n == 0 {
		return tools.Text("[empty directory]"), nil
	}
	return tools.Text(out.String()), nil
}

// skipDir names directories whose content is rarely wanted and always large.
func skipDir(name string) bool {
	switch name {
	case ".git", "node_modules", "vendor", ".venv", "__pycache__", ".next", "dist", "target":
		return true
	default:
		return false
	}
}

type search struct{ w *Workspace }

func (*search) Definition() tools.Definition {
	return tools.Definition{ID: "fs.search", Effect: permissions.Read, Location: tools.Local, Concurrency: tools.Scoped, Idempotent: true, Untrusted: true,
		Permissions: []string{permissions.FSRead},
		Description: "Search the text of files in the workspace with a regular expression (RE2 syntax). Returns file:line: text.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["pattern"],"properties":{
			"pattern":{"type":"string","minLength":1},
			"path":{"type":"string","description":"Directory or file to search; default is the workspace"},
			"glob":{"type":"string","description":"Only file names that match, such as *.go"},
			"ignore_case":{"type":"boolean"}}}`}
}

func (*search) Scope(c tools.Call) tools.Scope { return tools.Scope{Reads: []string{scopeOf(c)}} }

func (t *search) Execute(ctx context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		pathArgs
		Pattern    string
		Glob       string
		IgnoreCase bool `json:"ignore_case"`
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	p, err := clean(a.Path)
	if err != nil {
		return tools.Result{}, err
	}
	if a.IgnoreCase {
		a.Pattern = "(?i)" + a.Pattern
	}
	re, err := regexp.Compile(a.Pattern)
	if err != nil {
		return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "invalid pattern: %v", err)
	}
	if _, err := path.Match(a.Glob, ""); err != nil {
		return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "invalid glob: %v", err)
	}
	var out strings.Builder
	matches := 0
	err = fs.WalkDir(t.w.root.FS(), p, func(name string, d fs.DirEntry, err error) error {
		if err != nil {
			if name == p {
				return err
			}
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if d.IsDir() {
			if name != p && skipDir(d.Name()) {
				return fs.SkipDir
			}
			return nil
		}
		if ok, _ := path.Match(a.Glob, d.Name()); (a.Glob != "" && !ok) || !d.Type().IsRegular() || security.IsSecretPath(name) {
			return nil
		}
		matches += t.grep(re, name, &out, maxMatches-matches)
		if matches >= maxMatches {
			return fs.SkipAll
		}
		return nil
	})
	if err != nil {
		return tools.Result{}, explain(p, err)
	}
	if matches == 0 {
		return tools.Text("[no match]"), nil
	}
	if matches >= maxMatches {
		fmt.Fprintf(&out, "[stopped at %d matches; narrow the search]\n", maxMatches)
	}
	return tools.Text(out.String()), nil
}

func (t *search) grep(re *regexp.Regexp, name string, out *strings.Builder, limit int) int {
	f, err := t.w.root.Open(name)
	if err != nil {
		return 0
	}
	defer f.Close()
	r := bufio.NewReader(io.LimitReader(f, maxFileBytes))
	if head, _ := r.Peek(1024); bytes.IndexByte(head, 0) >= 0 {
		return 0
	}
	s := bufio.NewScanner(r)
	s.Buffer(nil, 1<<20)
	n := 0
	for line := 1; s.Scan() && n < limit; line++ {
		if re.Match(s.Bytes()) {
			fmt.Fprintf(out, "%s:%d: %s\n", name, line, cut(s.Text()))
			n++
		}
	}
	return n
}

type write struct{ w *Workspace }

func (*write) Definition() tools.Definition {
	return tools.Definition{ID: "fs.write", Effect: permissions.Write, Location: tools.Local, Concurrency: tools.Scoped, Idempotent: true,
		Permissions: []string{permissions.FSWrite},
		Description: "Create a text file in the workspace or replace its whole content. To change part of a file use fs_patch.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["path","content"],"properties":{
			"path":{"type":"string","description":"Path relative to the workspace"},"content":{"type":"string"}}}`}
}

func (*write) Scope(c tools.Call) tools.Scope { return tools.Scope{Writes: []string{scopeOf(c)}} }

func (t *write) Execute(_ context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		pathArgs
		Content string
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	p, err := clean(a.Path)
	if err != nil {
		return tools.Result{}, err
	}
	mode := fs.FileMode(0o644)
	verb := "created"
	if info, err := t.w.root.Stat(p); err == nil {
		if info.IsDir() {
			return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "%s is a directory", p)
		}
		mode, verb = info.Mode().Perm(), "replaced"
	}
	if err := t.w.save(p, []byte(a.Content), mode); err != nil {
		return tools.Result{}, err
	}
	return tools.Text(fmt.Sprintf("%s %s (%d bytes, %d lines)", verb, p, len(a.Content), strings.Count(a.Content, "\n")+1)), nil
}

type patch struct{ w *Workspace }

func (*patch) Definition() tools.Definition {
	return tools.Definition{ID: "fs.patch", Effect: permissions.Write, Location: tools.Local, Concurrency: tools.Scoped,
		Permissions: []string{permissions.FSWrite},
		Description: "Replace an exact piece of text in a file of the workspace. old must appear once, unless replace_all is true. Do not include the line numbers that fs_read shows.",
		Parameters: `{"type":"object","additionalProperties":false,"required":["path","old","new"],"properties":{
			"path":{"type":"string"},"old":{"type":"string","minLength":1},"new":{"type":"string"},"replace_all":{"type":"boolean"}}}`}
}

func (*patch) Scope(c tools.Call) tools.Scope { return tools.Scope{Writes: []string{scopeOf(c)}} }

func (t *patch) Execute(_ context.Context, c tools.Call) (tools.Result, error) {
	var a struct {
		pathArgs
		Old, New   string
		ReplaceAll bool `json:"replace_all"`
	}
	if err := c.Bind(&a); err != nil {
		return tools.Result{}, err
	}
	p, err := clean(a.Path)
	if err != nil {
		return tools.Result{}, err
	}
	b, mode, err := t.w.load(p)
	if err != nil {
		return tools.Result{}, err
	}
	if !utf8.Valid(b) {
		return tools.Result{}, tools.Failf(tools.KindInvalidArguments, "%s is not UTF-8", p)
	}
	text := string(b)
	if strings.Contains(text, "\r\n") && !strings.Contains(a.Old, "\r\n") { // keep the file's line endings
		a.Old, a.New = strings.ReplaceAll(a.Old, "\n", "\r\n"), strings.ReplaceAll(a.New, "\n", "\r\n")
	}
	n := strings.Count(text, a.Old)
	switch {
	case n == 0:
		return tools.Result{}, tools.Failf(tools.KindConflict, "the text was not found in %s. Read the file again: it may have changed", p)
	case n > 1 && !a.ReplaceAll:
		return tools.Result{}, tools.Failf(tools.KindConflict, "the text appears %d times in %s. Include more lines around it, or set replace_all", n, p)
	}
	if err := t.w.save(p, []byte(strings.ReplaceAll(text, a.Old, a.New)), mode); err != nil {
		return tools.Result{}, err
	}
	return tools.Text(fmt.Sprintf("changed %s: %d replacement(s)", p, n)), nil
}
