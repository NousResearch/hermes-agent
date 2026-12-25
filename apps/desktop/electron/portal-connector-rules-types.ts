// The person's own rules for a connected app, saved over their Portal login by electron/portal-connector-rules.ts.
// They apply to every agent of theirs, on top of what each agent was given.

/** `conflict`: the rules changed meanwhile. `not-yours`: the agent is not one of the person signed in here. */
export type PortalRulesSaved = { kind: 'conflict' | 'not-yours' } | { kind: 'saved'; revision: string }

/** Both write only when `agentId`, the agent a gateway's login names, belongs to the person signed in here. */
export interface PortalConnectorRulesBridge {
  /** Replaces the list of an app's tools that are off. */
  saveTools: (change: {
    agentId: string
    connector: string
    disabledTools: string[]
    expectedRevision: string
  }) => Promise<PortalRulesSaved>
  /** Lifts an app that is off for every agent. */
  turnAppOn: (change: { agentId: string; connector: string }) => Promise<PortalRulesSaved>
}
