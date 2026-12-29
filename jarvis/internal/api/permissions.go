package api

import (
	"context"

	"github.com/google/uuid"

	"github.com/gustavoz65/hermes-agent/jarvis/internal/apperr"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/identity"
	"github.com/gustavoz65/hermes-agent/jarvis/internal/permissions"
)

// Operations of the permission group.
const (
	OpListTools      Operation = "list_tools"
	OpSetToolPolicy  Operation = "set_tool_policy"
	OpDropToolPolicy Operation = "drop_tool_policy"
	OpAuditLog       Operation = "audit_log"
	OpListApprovals  Operation = "list_approvals"
	OpDecideApproval Operation = "decide_approval"
)

func (s *Service) permissionOperations() map[Operation]binding {
	return map[Operation]binding{
		OpListTools:      {identity.ScopeAgent, operation(s.listTools)},
		OpSetToolPolicy:  {identity.ScopeManage, operation(s.setToolPolicy)},
		OpDropToolPolicy: {identity.ScopeManage, operation(s.dropToolPolicy)},
		OpAuditLog:       {identity.ScopeManage, operation(s.auditLog)},
		OpListApprovals:  {identity.ScopeApprovals, operation(s.listApprovals)},
		OpDecideApproval: {identity.ScopeApprovals, operation(s.decideApproval)},
	}
}

// ToolInfo describes a tool to the user.
type ToolInfo struct {
	ID          string              `json:"id"`
	Description string              `json:"description"`
	Effect      permissions.Effect  `json:"effect"`
	Location    string              `json:"location"`
	Permissions []string            `json:"permissions"`
	Policy      permissions.Verdict `json:"policy,omitempty"` // the user's rule, if any
	Default     permissions.Verdict `json:"default"`
}

func (s *Service) listTools(ctx context.Context, c identity.Caller, _ Empty) (List[ToolInfo], error) {
	rules, err := s.Permissions.Rules(ctx, c.User.ID)
	if err != nil {
		return List[ToolInfo]{}, err
	}
	policy := map[string]permissions.Verdict{}
	for _, r := range rules {
		policy[r.ToolID] = r.Verdict
	}
	p := permissions.Principal{UserID: c.User.ID, Permissions: c.User.Permissions, Attended: true}
	var out []ToolInfo
	for _, id := range s.Sessions.Registry.For(ctx, p, nil) {
		d, _ := s.Sessions.Registry.Definition(id)
		def := permissions.Decide(permissions.Request{Principal: p, Required: d.Permissions, Effect: d.Effect})
		out = append(out, ToolInfo{ID: id, Description: d.Description, Effect: d.Effect, Location: string(d.Location), Permissions: d.Permissions, Policy: policy[id], Default: def.Verdict})
	}
	return list(out, nil)
}

// ToolPolicyRequest sets the user's standing rule for a tool.
type ToolPolicyRequest struct {
	Tool    string `path:"id" json:"-"`
	Verdict string `json:"verdict"`
}

func (s *Service) setToolPolicy(ctx context.Context, c identity.Caller, r ToolPolicyRequest) (permissions.Rule, error) {
	v, err := permissions.ParseVerdict(r.Verdict)
	if err != nil {
		return permissions.Rule{}, err
	}
	d, ok := s.Sessions.Registry.Definition(r.Tool)
	if !ok {
		return permissions.Rule{}, apperr.NotFoundf("there is no tool %q", r.Tool)
	}
	if v == permissions.Allow && d.Effect == permissions.Destructive {
		return permissions.Rule{}, apperr.Invalidf("%s is destructive and always asks", d.ID)
	}
	rule := permissions.Rule{ToolID: d.ID, Verdict: v}
	return rule, s.Permissions.SetRule(ctx, c.User.ID, rule)
}

func (s *Service) dropToolPolicy(ctx context.Context, c identity.Caller, r ToolPolicyRequest) (Empty, error) {
	return Empty{}, s.Permissions.DeleteRule(ctx, c.User.ID, r.Tool)
}

// AuditRequest pages the audit log backwards.
type AuditRequest struct {
	Before int64 `query:"before" json:"-"`
	Limit  int   `query:"limit" json:"-"`
}

func (s *Service) auditLog(ctx context.Context, c identity.Caller, r AuditRequest) (List[permissions.AuditEntry], error) {
	return list(s.Permissions.AuditLog(ctx, c.User.ID, r.Before, limitOr(r.Limit, 50, 200)))
}

// ListApprovalsRequest filters approvals by status; empty lists all.
type ListApprovalsRequest struct {
	Status string `query:"status" json:"-"`
}

func (s *Service) listApprovals(ctx context.Context, c identity.Caller, r ListApprovalsRequest) (List[permissions.Approval], error) {
	return list(s.Permissions.Approvals(ctx, c.User.ID, permissions.ApprovalStatus(r.Status)))
}

// DecideApprovalRequest answers an approval.
type DecideApprovalRequest struct {
	ID       uuid.UUID `path:"id" json:"-"`
	Decision string    `json:"decision"` // approve or deny
	Note     string    `json:"note"`     // shown to the model when denied
}

func (s *Service) decideApproval(ctx context.Context, c identity.Caller, r DecideApprovalRequest) (permissions.Approval, error) {
	status, ok := map[string]permissions.ApprovalStatus{"approve": permissions.Approved, "deny": permissions.Denied}[r.Decision]
	if !ok {
		return permissions.Approval{}, apperr.Invalidf("decision must be approve or deny")
	}
	if len(r.Note) > 1000 {
		return permissions.Approval{}, apperr.Invalidf("the note has at most 1000 characters")
	}
	a, err := s.Permissions.DecideApproval(ctx, c.User.ID, r.ID, status, r.Note)
	if err == nil {
		s.Runner.Wake()
	}
	return a, err
}
