package skills

import (
	"bytes"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path"
	"runtime"
	"slices"
	"strings"
	"unicode/utf8"

	"gopkg.in/yaml.v3"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
)

// Library holds the skills found in directories chosen by the operator. Files are read when asked,
// always inside the directory of their skill.
type Library struct {
	skills map[string]bundledSkill
	roots  []*os.Root
}

type bundledSkill struct {
	Summary
	root *os.Root
	dir  string
}

const (
	maxFile  = 512 << 10
	maxFiles = 60
)

// Load finds every SKILL.md below the directories. A broken file is logged and left out.
func Load(dirs []string, log *slog.Logger) (*Library, error) {
	l := &Library{skills: map[string]bundledSkill{}}
	for _, dir := range dirs {
		root, err := os.OpenRoot(dir)
		if err != nil {
			l.Close()
			return nil, fmt.Errorf("skills directory: %w", err)
		}
		l.roots = append(l.roots, root)
		err = fs.WalkDir(root.FS(), ".", func(p string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || d.Name() != "SKILL.md" {
				return err
			}
			s, ok, err := readHeader(root, p)
			switch {
			case err != nil:
				log.Warn("skill left out", "file", path.Join(dir, p), "err", err)
			case ok && l.skills[s.Name].root == nil: // the first directory wins
				l.skills[s.Name] = s
			}
			return nil
		})
		if err != nil {
			l.Close()
			return nil, fmt.Errorf("skills directory %s: %w", dir, err)
		}
	}
	return l, nil
}

// Close releases the directories.
func (l *Library) Close() {
	for _, r := range l.roots {
		_ = r.Close()
	}
}

type header struct {
	Name        string   `yaml:"name"`
	Description string   `yaml:"description"`
	Platforms   []string `yaml:"platforms"`
}

// readHeader parses the metadata of a SKILL.md. ok is false for skills of other systems.
func readHeader(root *os.Root, p string) (s bundledSkill, ok bool, err error) {
	raw, err := readText(root, p)
	if err != nil {
		return s, false, err
	}
	meta, _, err := split(raw)
	if err != nil {
		return s, false, err
	}
	var h header
	if err := yaml.Unmarshal(meta, &h); err != nil {
		return s, false, fmt.Errorf("metadata: %w", err)
	}
	h.Description = strings.Join(strings.Fields(h.Description), " ")
	if len(h.Name) > 64 || !namePattern.MatchString(h.Name) || h.Description == "" {
		return s, false, fmt.Errorf("a name and a description are required")
	}
	if n := maxDescription; utf8.RuneCountInString(h.Description) > n {
		h.Description = string([]rune(h.Description)[:n-1]) + "…"
	}
	system := map[string]string{"darwin": "macos"}[runtime.GOOS]
	if system == "" {
		system = runtime.GOOS
	}
	if len(h.Platforms) > 0 && !slices.Contains(h.Platforms, system) {
		return s, false, nil
	}
	return bundledSkill{Summary{h.Name, h.Description, Bundled}, root, path.Dir(p)}, true, nil
}

// split separates the YAML metadata, between two lines of ---, from the Markdown.
func split(raw []byte) (meta, body []byte, err error) {
	raw = bytes.ReplaceAll(raw, []byte("\r\n"), []byte("\n"))
	rest, ok := bytes.CutPrefix(raw, []byte("---\n"))
	if !ok {
		return nil, nil, fmt.Errorf("no metadata at the start")
	}
	meta, body, ok = bytes.Cut(rest, []byte("\n---"))
	if !ok {
		return nil, nil, fmt.Errorf("the metadata does not end")
	}
	return meta, bytes.TrimLeft(body, "-\n"), nil
}

func readText(root *os.Root, p string) ([]byte, error) {
	f, err := root.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if info, err := f.Stat(); err != nil || !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", p)
	}
	raw, err := io.ReadAll(io.LimitReader(f, maxFile+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxFile || !utf8.Valid(raw) || bytes.IndexByte(raw, 0) >= 0 {
		return nil, fmt.Errorf("%s is not a text file of up to %d bytes", p, maxFile)
	}
	return raw, nil
}

func (l *Library) list() []Summary {
	if l == nil {
		return nil
	}
	out := make([]Summary, 0, len(l.skills))
	for _, s := range l.skills {
		out = append(out, s.Summary)
	}
	return out
}

func (l *Library) open(name, file string) (Document, error) {
	var s bundledSkill
	if l != nil {
		s = l.skills[name]
	}
	if s.root == nil {
		return Document{}, apperr.NotFoundf("there is no skill %q", name)
	}
	target := path.Join(s.dir, "SKILL.md")
	if file != "" {
		clean := path.Clean("/" + file)[1:]
		if security.IsSecretPath(clean) {
			return Document{}, apperr.Forbiddenf("this file cannot be read")
		}
		target = path.Join(s.dir, clean)
	}
	raw, err := readText(s.root, target)
	if err != nil {
		return Document{}, apperr.NotFoundf("cannot open that file of the skill %q", name)
	}
	if file != "" {
		return Document{Name: name, File: file, Content: string(raw)}, nil
	}
	_, body, err := split(raw)
	if err != nil {
		return Document{}, err
	}
	return Document{Name: name, Files: l.files(s), Content: string(body)}, nil
}

func (l *Library) files(s bundledSkill) []string {
	var out []string
	_ = fs.WalkDir(s.root.FS(), s.dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil //nolint:nilerr // an unreadable directory only shortens the list
		}
		if name := strings.TrimPrefix(p, s.dir+"/"); d.Type().IsRegular() && d.Name() != "SKILL.md" && !strings.HasPrefix(d.Name(), ".") {
			out = append(out, name)
		}
		if len(out) == maxFiles {
			return fs.SkipAll
		}
		return nil
	})
	return out
}
