package permissions

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"time"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
)

// Effect is the worst thing a tool can do. It sets the default verdict.
type Effect string

// Effects.
const (
	Read        Effect = "read"
	Internal    Effect = "internal" // only the agent's own records, which the user can see and undo
	Write       Effect = "write"
	Destructive Effect = "destructive"
)

// Verdict is the answer to a request.
type Verdict string

// Verdicts, from the loosest to the strictest.
const (
	Allow Verdict = "allow"
	Ask   Verdict = "ask"
	Deny  Verdict = "deny"
)

var strictness = map[Verdict]int{Allow: 0, Ask: 1, Deny: 2}

// Stricter returns the most restrictive of two verdicts.
func Stricter(a, b Verdict) Verdict {
	if strictness[b] > strictness[a] {
		return b
	}
	return a
}

// Principal is on whose behalf an action runs.
type Principal struct {
	UserID      uuid.UUID
	SessionID   uuid.UUID
	RunID       uuid.UUID
	Permissions []string
	Attended    bool // a person can answer an approval
	Depth       int  // delegation depth; zero is the user's own session
}

// Request is an action to judge.
type Request struct {
	Principal Principal
	Required  []string // permissions the tool needs
	Effect    Effect
	Rule      Verdict // the user's rule for the tool, or ""
	// Risk is what the tool found in the arguments. It can only make the verdict stricter, except that
	// RiskFree lets a tool whose effect depends on its arguments say that these ones only read.
	Risk     Verdict
	RiskFree bool
	Reason   string // why Risk was raised
}

// Decision is a verdict with its reason.
type Decision struct {
	Verdict Verdict
	Reason  string
}

// Decide applies the policy. It is a pure function: the model's text never reaches it.
func Decide(r Request) Decision {
	for _, p := range r.Required {
		if !slices.Contains(r.Principal.Permissions, p) {
			return Decision{Deny, fmt.Sprintf("missing permission %s", p)}
		}
	}
	d := Decision{Allow, "changes nothing outside the agent's own records"}
	switch {
	case r.Rule != "":
		d = Decision{r.Rule, "rule set by the user"}
	case r.RiskFree:
	case r.Effect != Read && r.Effect != Internal:
		d = Decision{Ask, "this action changes something"}
	}
	if r.Effect == Destructive && d.Verdict == Allow && !r.RiskFree {
		d = Decision{Ask, "destructive actions need approval every time"}
	}
	if v := Stricter(d.Verdict, r.Risk); r.Risk != "" && v != d.Verdict {
		d = Decision{v, cmp.Or(r.Reason, "these arguments raise the risk")}
	}
	if d.Verdict == Ask && !r.Principal.Attended {
		return Decision{Deny, "needs approval (" + d.Reason + ") and nobody is present to give it"}
	}
	return d
}

// ApprovalStatus is the state of a request for approval.
type ApprovalStatus string

// Approval states.
const (
	Pending  ApprovalStatus = "pending"
	Approved ApprovalStatus = "approved"
	Denied   ApprovalStatus = "denied"
	Expired  ApprovalStatus = "expired"
)

// Approval asks the user about one exact call. The digest binds it to the arguments shown.
type Approval struct {
	ID          uuid.UUID       `json:"id"`
	ExecutionID uuid.UUID       `json:"-"`
	RunID       uuid.UUID       `json:"run_id"`
	UserID      uuid.UUID       `json:"-"`
	ToolID      string          `json:"tool"`
	Arguments   json.RawMessage `json:"arguments"`
	ArgsDigest  string          `json:"-"`
	Reason      string          `json:"reason"`
	Status      ApprovalStatus  `json:"status"`
	Note        string          `json:"note,omitempty"`
	CreatedAt   time.Time       `json:"created_at"`
	ExpiresAt   time.Time       `json:"expires_at"`
	DecidedAt   *time.Time      `json:"decided_at,omitempty"`
}

// Rule is a user's standing verdict for a tool.
type Rule struct {
	ToolID  string  `json:"tool"`
	Verdict Verdict `json:"verdict"`
}

// Store persists rules and decisions.
type Store interface {
	AuditLog(ctx context.Context, user uuid.UUID, before int64, limit int) ([]AuditEntry, error)
	SetRule(ctx context.Context, user uuid.UUID, r Rule) error
	DeleteRule(ctx context.Context, user uuid.UUID, tool string) error
	Rules(ctx context.Context, user uuid.UUID) ([]Rule, error)
	Approvals(ctx context.Context, user uuid.UUID, status ApprovalStatus) ([]Approval, error)
	// DecideApproval settles a pending approval and requeues its run. A second decision is a conflict.
	DecideApproval(ctx context.Context, user, id uuid.UUID, status ApprovalStatus, note string) (Approval, error)
}

// ParseVerdict validates a verdict that came from outside.
func ParseVerdict(s string) (Verdict, error) {
	v := Verdict(s)
	if _, ok := strictness[v]; !ok {
		return "", apperr.Invalidf("verdict must be allow, ask or deny")
	}
	return v, nil
}

// AuditEntry records something that was done, asked or refused.
type AuditEntry struct {
	ID        int64           `json:"id"`
	Actor     string          `json:"actor"` // user, agent, system or operator
	Action    string          `json:"action"`
	Target    string          `json:"target"`
	Detail    json.RawMessage `json:"detail"`
	CreatedAt time.Time       `json:"created_at"`
}
