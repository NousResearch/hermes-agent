// Package skills manages procedures written in Markdown that teach the agent how to do something.
//
// A skill is knowledge, not capability: it grants no permission and runs nothing. The format of the
// bundled files, and loading only names and descriptions until a skill is needed, come from Hermes
// Agent (MIT, Nous Research): tools/skills_tool.py. Versions and approval are new.
package skills

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/security"
)

// Origin says who wrote a version.
type Origin string

// Origins.
const (
	ByUser  Origin = "user"
	ByAgent Origin = "agent"
	Bundled Origin = "bundled" // read-only, from a directory of the operator
)

// Status is the state of a version. Only the active one is offered to the agent.
type Status string

// Version states.
const (
	Draft    Status = "draft"
	Active   Status = "active"
	Rejected Status = "rejected"
	Retired  Status = "retired"
)

// Version is one immutable text of a skill.
type Version struct {
	SkillID     uuid.UUID  `json:"skill_id"`
	Name        string     `json:"name"`
	Number      int        `json:"version"`
	Description string     `json:"description"`
	Content     string     `json:"content,omitempty"`
	Origin      Origin     `json:"origin"`
	Status      Status     `json:"status"`
	Reason      string     `json:"reason,omitempty"` // why the agent proposed it
	CreatedAt   time.Time  `json:"created_at"`
	DecidedAt   *time.Time `json:"decided_at,omitempty"`
}

// Summary is what the agent sees before it opens a skill.
type Summary struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Origin      Origin `json:"origin"`
}

// Store persists the skills of users.
type Store interface {
	ActiveSkills(ctx context.Context, user uuid.UUID) ([]Version, error)
	ActiveSkill(ctx context.Context, user uuid.UUID, name string) (Version, error)
	// AddSkillVersion creates the skill if needed. An active version retires the previous one.
	AddSkillVersion(ctx context.Context, user uuid.UUID, v Version) (Version, error)
	SkillVersions(ctx context.Context, user uuid.UUID, status Status) ([]Version, error)
	SkillVersion(ctx context.Context, user, skill uuid.UUID, version int) (Version, error)
	// DecideSkillVersion moves a draft to active or rejected; anything else is a conflict.
	DecideSkillVersion(ctx context.Context, user, skill uuid.UUID, version int, to Status) (Version, error)
	RetireSkill(ctx context.Context, user, skill uuid.UUID) error
}

// Service offers skills to the agent and lets the user manage them.
type Service struct {
	store   Store
	bundled *Library // may be nil
}

// NewService builds the service.
func NewService(s Store, bundled *Library) *Service { return &Service{s, bundled} }

const (
	maxContent     = 100_000 // characters
	maxDescription = 300
	maxDrafts      = 20
)

var namePattern = regexp.MustCompile(`^[a-z0-9]+(?:[-_][a-z0-9]+)*$`)

func check(v *Version) error {
	v.Name, v.Description, v.Content = strings.TrimSpace(v.Name), strings.TrimSpace(v.Description), strings.TrimSpace(v.Content)
	switch {
	case len(v.Name) > 64 || !namePattern.MatchString(v.Name):
		return apperr.Invalidf("the name has up to 64 lowercase letters, digits and hyphens")
	case v.Description == "" || utf8.RuneCountInString(v.Description) > maxDescription || strings.ContainsAny(v.Description, "\n\r"):
		return apperr.Invalidf("the description is one line of up to %d characters that says when to use the skill", maxDescription)
	case v.Content == "" || utf8.RuneCountInString(v.Content) > maxContent:
		return apperr.Invalidf("the content has 1 to %d characters", maxContent)
	}
	for _, text := range []string{v.Description, v.Content, v.Reason} {
		if reason, ok := security.CheckPersistent(text); !ok {
			return apperr.Invalidf("this skill was refused: %s", reason)
		}
	}
	return nil
}

// Write stores a version written by the user. It is active at once unless draft is set.
func (s *Service) Write(ctx context.Context, user uuid.UUID, name, description, content string, draft bool) (Version, error) {
	v := Version{Name: name, Description: description, Content: content, Origin: ByUser, Status: Active}
	if draft {
		v.Status = Draft
	}
	if err := check(&v); err != nil {
		return v, err
	}
	return s.store.AddSkillVersion(ctx, user, v)
}

// Propose stores a version written by the agent. It is always a draft: only the user activates it.
func (s *Service) Propose(ctx context.Context, user uuid.UUID, name, description, content, reason string) (Version, error) {
	v := Version{Name: name, Description: description, Content: content, Reason: reason, Origin: ByAgent, Status: Draft}
	if err := check(&v); err != nil {
		return v, err
	}
	drafts, err := s.store.SkillVersions(ctx, user, Draft)
	if err != nil {
		return v, err
	}
	if len(drafts) >= maxDrafts {
		return v, apperr.Conflictf("%d proposals are already waiting for the user", len(drafts))
	}
	return s.store.AddSkillVersion(ctx, user, v)
}

// Versions lists versions without their content. An empty status lists all.
func (s *Service) Versions(ctx context.Context, user uuid.UUID, status Status) ([]Version, error) {
	return s.store.SkillVersions(ctx, user, status)
}

// Version returns one version with its content.
func (s *Service) Version(ctx context.Context, user, skill uuid.UUID, number int) (Version, error) {
	return s.store.SkillVersion(ctx, user, skill, number)
}

// Decide approves or rejects a draft, by decision of the user.
func (s *Service) Decide(ctx context.Context, user, skill uuid.UUID, number int, approve bool) (Version, error) {
	to := Rejected
	if approve {
		to = Active
	}
	return s.store.DecideSkillVersion(ctx, user, skill, number, to)
}

// Retire takes a skill away from the agent. Its versions stay as history.
func (s *Service) Retire(ctx context.Context, user, skill uuid.UUID) error {
	return s.store.RetireSkill(ctx, user, skill)
}

// Available lists what the agent may open. A skill of the user hides a bundled one with its name.
func (s *Service) Available(ctx context.Context, user uuid.UUID) ([]Summary, error) {
	own, err := s.store.ActiveSkills(ctx, user)
	if err != nil {
		return nil, err
	}
	var out []Summary
	taken := map[string]bool{}
	for _, v := range own {
		out = append(out, Summary{v.Name, v.Description, v.Origin})
		taken[v.Name] = true
	}
	for _, b := range s.bundled.list() {
		if !taken[b.Name] {
			out = append(out, b)
		}
	}
	slices.SortFunc(out, func(a, b Summary) int { return cmp.Compare(a.Name, b.Name) })
	return out, nil
}

// Open returns the text of an available skill, or of a file that comes with a bundled one.
func (s *Service) Open(ctx context.Context, user uuid.UUID, name, file string) (Document, error) {
	v, err := s.store.ActiveSkill(ctx, user, name)
	switch {
	case err == nil && file != "":
		return Document{}, apperr.NotFoundf("the skill %q has no files", name)
	case err == nil:
		return Document{Name: v.Name, Version: v.Number, Content: v.Content}, nil
	case !errors.Is(err, apperr.ErrNotFound):
		return Document{}, err
	}
	return s.bundled.open(name, file)
}

// Document is the text of a skill as the agent reads it.
type Document struct {
	Name    string   `json:"name"`
	Version int      `json:"version,omitempty"`
	File    string   `json:"file,omitempty"`
	Files   []string `json:"files,omitempty"` // other files that can be opened
	Content string   `json:"content"`
}

const promptBudget = 16_000

// PromptSection lists the available skills for a system prompt.
func (s *Service) PromptSection(ctx context.Context, user uuid.UUID) (string, error) {
	all, err := s.Available(ctx, user)
	if err != nil || len(all) == 0 {
		return "", err
	}
	var b strings.Builder
	b.WriteString("# Skills\nProcedures for specific kinds of work. Before a task that one of these covers, open it with skill_view and follow it. A skill gives you knowledge, not permission.")
	for i, sk := range all {
		line := fmt.Sprintf("\n- %s: %s", sk.Name, sk.Description)
		if b.Len()+len(line) > promptBudget {
			fmt.Fprintf(&b, "\n[%d more: use skill_list]", len(all)-i)
			break
		}
		b.WriteString(line)
	}
	return b.String(), nil
}
