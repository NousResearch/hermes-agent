package internal

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"iter"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const module = "github.com/gustavoz65/hermes-agent/jarvis/internal/"

// edges are the packages that connect the domain to the outside. Everything else is domain.
var edges = []string{"api", "app", "repository", "transport", "testdb", "testllm"}

var vendors = []string{"llm/nvidia", "llm/ollama", "llm/openaicompat"}

// rule forbids an import to every package but some.
type rule struct {
	why       string
	forbidden func(imported string) bool
	except    []string // package prefixes
}

var rules = []rule{
	{"the domain does not know who calls it or where it is stored", ours("transport", "repository", "api", "app"), edges},
	{"Go kit stays at the edge", prefix("github.com/go-kit/"), []string{"api", "transport/http"}},
	{"SQL stays in the repository", prefix("github.com/jackc/", "database/sql"), []string{"repository", "testdb"}},
	{"vendors are chosen by the composition", ours(vendors...), append([]string{"app"}, vendors...)},
	{"the browser driver stays in its tool", prefix("github.com/chromedp/"), []string{"tools/browser"}},
	{"test helpers stay in tests", ours("testdb", "testllm"), nil},
}

func ours(names ...string) func(string) bool {
	return func(imported string) bool {
		p, ok := strings.CutPrefix(imported, module)
		return ok && within(p, names)
	}
}

func prefix(names ...string) func(string) bool {
	return func(imported string) bool {
		return slices.ContainsFunc(names, func(n string) bool { return strings.HasPrefix(imported, n) })
	}
}

func within(p string, dirs []string) bool {
	return slices.ContainsFunc(dirs, func(d string) bool { return p == d || strings.HasPrefix(p, d+"/") })
}

// TestDependencyRules checks the rules of docs/architecture/GO_TARGET_ARCHITECTURE.md.
func TestDependencyRules(t *testing.T) {
	files := 0
	err := filepath.WalkDir(".", func(file string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") {
			return err
		}
		files++
		f, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		pkg := path.Dir(filepath.ToSlash(file))
		for _, spec := range f.Imports {
			imported, _ := strconv.Unquote(spec.Path.Value)
			for _, r := range rules {
				if r.forbidden(imported) && !within(pkg, r.except) {
					t.Errorf("%s imports %s: %s", file, imported, r.why)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if files < 50 {
		t.Errorf("only %d files were checked", files)
	}
}

// TestVendorNamesStayInVendorPackages keeps the model and the provider replaceable by configuration.
func TestVendorNamesStayInVendorPackages(t *testing.T) {
	allowed := append([]string{"app", "config", "testllm"}, vendors...)
	err := filepath.WalkDir(".", func(file string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") || within(path.Dir(filepath.ToSlash(file)), allowed) {
			return err
		}
		f, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.SkipObjectResolution) // comments are dropped
		if err != nil {
			return err
		}
		for name := range names(f) {
			for _, vendor := range []string{"nvidia", "kimi", "moonshot", "ollama"} {
				if strings.Contains(strings.ToLower(name), vendor) {
					t.Errorf("%s mentions %q", file, name)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// names yields the identifiers and literals of a file.
func names(f *ast.File) iter.Seq[string] {
	return func(yield func(string) bool) {
		for n := range ast.Preorder(f) {
			name := ""
			switch n := n.(type) {
			case *ast.Ident:
				name = n.Name
			case *ast.BasicLit:
				name = n.Value
			}
			if name != "" && !yield(name) {
				return
			}
		}
	}
}
