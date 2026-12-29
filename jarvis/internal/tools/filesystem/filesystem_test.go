package filesystem

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/tools"
)

type fixture struct {
	t     *testing.T
	dir   string
	tools map[string]tools.Tool
}

func open(t *testing.T) *fixture {
	t.Helper()
	outside := t.TempDir()
	dir := filepath.Join(outside, "ws")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	f := &fixture{t, dir, map[string]tools.Tool{}}
	f.put("../secret.txt", "outside")
	if err := os.Symlink(outside, filepath.Join(dir, "escape")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("../secret.txt", filepath.Join(dir, "link.txt")); err != nil {
		t.Fatal(err)
	}
	w, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { w.Close() })
	for _, x := range w.Tools() {
		f.tools[x.Definition().ID] = x
	}
	return f
}

func (f *fixture) put(name, content string) {
	f.t.Helper()
	p := filepath.Join(f.dir, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		f.t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o640); err != nil {
		f.t.Fatal(err)
	}
}

func (f *fixture) get(name string) string {
	b, _ := os.ReadFile(filepath.Join(f.dir, name))
	return string(b)
}

func (f *fixture) run(id string, a map[string]any) (string, string) {
	f.t.Helper()
	raw, _ := json.Marshal(a)
	res, err := f.tools[id].Execute(f.t.Context(), tools.Call{Args: raw})
	kind := ""
	if err != nil {
		kind = tools.KindFailed
		var fail *tools.Failure
		if errors.As(err, &fail) {
			kind = fail.Kind
		}
	}
	return res.Text, kind
}

func TestNothingLeavesTheWorkspace(t *testing.T) {
	f := open(t)
	f.put(".env", "KEY=1")
	for _, p := range []string{"../secret.txt", "escape/secret.txt", "link.txt", "/etc/passwd", ".env", "a/../.env"} {
		if out, kind := f.run("fs.read", map[string]any{"path": p}); kind == "" {
			t.Errorf("read %s: %q", p, out)
		}
		if _, kind := f.run("fs.patch", map[string]any{"path": p, "old": "outside", "new": "changed"}); kind == "" {
			t.Errorf("patched %s", p)
		}
	}
	for _, p := range []string{"escape/new.txt", "link.txt", ".env"} {
		if _, kind := f.run("fs.write", map[string]any{"path": p, "content": "x"}); kind == "" {
			t.Errorf("wrote %s", p)
		}
	}
	if got := f.get("../secret.txt"); got != "outside" {
		t.Errorf("a file outside changed to %q", got)
	}
	if out, _ := f.run("fs.search", map[string]any{"pattern": "outside|KEY"}); out != "[no match]" {
		t.Errorf("search saw outside: %s", out)
	}
	// An absolute path is read as relative to the workspace.
	if _, kind := f.run("fs.write", map[string]any{"path": "/etc/passwd", "content": "mine"}); kind != "" || f.get("etc/passwd") != "mine" {
		t.Error("absolute path was not confined")
	}
}

func TestReadWritePatchSearch(t *testing.T) {
	f := open(t)
	f.put("a.txt", "one\ntwo\nthree\n")
	if out, _ := f.run("fs.read", map[string]any{"path": "a.txt", "offset": 2, "limit": 1}); out != "2\ttwo\n[lines 2-2 of 3; continue with offset 3]\n" {
		t.Errorf("read: %q", out)
	}
	if _, kind := f.run("fs.patch", map[string]any{"path": "a.txt", "old": "t", "new": "T"}); kind != tools.KindConflict {
		t.Errorf("ambiguous patch: %q", kind)
	}
	if _, kind := f.run("fs.patch", map[string]any{"path": "a.txt", "old": "two", "new": "2"}); kind != "" || f.get("a.txt") != "one\n2\nthree\n" {
		t.Errorf("patch gave %q (%s)", f.get("a.txt"), kind)
	}
	if info, _ := os.Stat(filepath.Join(f.dir, "a.txt")); info.Mode().Perm() != 0o640 {
		t.Errorf("mode changed to %v", info.Mode())
	}
	f.put("crlf.txt", "a\r\nb\r\n")
	if _, kind := f.run("fs.patch", map[string]any{"path": "crlf.txt", "old": "a\nb", "new": "a\nc"}); kind != "" || f.get("crlf.txt") != "a\r\nc\r\n" {
		t.Errorf("line endings: %q (%s)", f.get("crlf.txt"), kind)
	}
	f.put("bin", "a\x00b")
	if _, kind := f.run("fs.read", map[string]any{"path": "bin"}); kind != tools.KindInvalidArguments {
		t.Errorf("binary read: %q", kind)
	}
	f.put("src/x.go", "package x // THREE")
	f.put("node_modules/y.go", "three")
	if out, _ := f.run("fs.search", map[string]any{"pattern": "three", "ignore_case": true, "glob": "*.go"}); out != "src/x.go:1: package x // THREE\n" {
		t.Errorf("search: %q", out)
	}
	if out, _ := f.run("fs.list", map[string]any{"recursive": true}); !strings.Contains(out, "src/x.go") || strings.Contains(out, "node_modules/y.go") {
		t.Errorf("list: %s", out)
	}
	if entries, _ := os.ReadDir(f.dir); len(entries) > 8 {
		t.Errorf("temporary files were left behind: %v", entries)
	}
}
