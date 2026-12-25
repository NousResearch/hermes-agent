/** `conflict`: rules changed meanwhile. `not-yours`: agent is not owned by the person signed in here. */
export type PortalRulesSaved = { kind: 'conflict' | 'not-yours' } | { kind: 'saved'; revision: string }

export type PortalAccountRemoved = { kind: 'not-found' | 'not-yours' | 'removed' }

export type PortalAccountRenamed =
  | { alias: string; kind: 'renamed' }
  | { kind: 'alias-taken' | 'invalid-alias' | 'not-found' | 'not-yours' }

export interface PortalMemberPolicySnapshot {
  connectors?: readonly string[]
  disabledConnectors?: readonly string[]
  mode: 'allow' | 'deny' | 'deny-all' | 'unrestricted'
  revision: string
}

export interface PortalConnectorRulesBridge {
  saveTools: (change: {
    agentId: string
    connector: string
    disabledTools: string[]
    expectedRevision: string
  }) => Promise<PortalRulesSaved>
  turnAppOn: (change: {
    agentId: string
    connector: string
    memberLayer?: PortalMemberPolicySnapshot
  }) => Promise<PortalRulesSaved>
  removeAccount?: (change: { agentId: string; connectionId: string }) => Promise<PortalAccountRemoved>
  renameAccount?: (change: { agentId: string; alias: string; connectionId: string }) => Promise<PortalAccountRenamed>
}
