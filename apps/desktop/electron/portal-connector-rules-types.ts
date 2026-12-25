// The person's own rules for a connected app, saved over their Portal login by electron/portal-connector-rules.ts.
// They apply to every agent of theirs, on top of what each agent was given.

export type PortalRulesSaved = { kind: 'conflict' } | { kind: 'saved'; revision: string }

export interface PortalConnectorRulesBridge {
  /** Replaces the list of an app's tools that are off. `conflict`: the rules changed since `expectedRevision`. */
  saveTools: (change: {
    connector: string
    disabledTools: string[]
    expectedRevision: string
  }) => Promise<PortalRulesSaved>
  /** Lifts an app that is off for every agent. `conflict`: the rules changed meanwhile. */
  turnAppOn: (connector: string) => Promise<PortalRulesSaved>
}
