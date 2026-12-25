// What each of a person's agents may do with each of their connected accounts, as the renderer sees it.
// electron/portal-agent-access.ts reads and changes it over the person's own Portal login.

import type { PortalGrantPermissions } from './portal-grants-types'

export interface PortalAccessAccount {
  /** The Portal's own account id. It is not the connection id the gateway lists. */
  id: string
  connector: string
  label: string
  mailbox: null | string
  /** False: `label` is the vendor's handle, which means nothing to a person. */
  named: boolean
  /** False: the account must be reconnected before any agent can use it. */
  usable: boolean
}

export interface PortalAccessProfile {
  /** `default` is the agent itself. Every other profile follows it until it is customized. */
  profile: string
  customized: boolean
  /** By account id. */
  accounts: Record<string, PortalGrantPermissions>
}

export interface PortalAccessAgent {
  id: string
  kind: 'hosted' | 'install'
  name: string
  createdAt: string
  revoked: boolean
  profiles: PortalAccessProfile[]
}

/**
 * `off`: this Portal has no agent access for this person, so nothing about it is shown.
 * `signed-out`: this app has no Portal login that may change access.
 */
export type PortalAccessRead =
  | { kind: 'access'; accounts: PortalAccessAccount[]; agents: PortalAccessAgent[] }
  | { kind: 'off' }
  | { kind: 'signed-out' }

/** `applying`: saved, but agents may keep the earlier access for a moment. Sending the same access again is safe. */
export type PortalAccessApplied = 'applying' | 'now'

export interface PortalAccessChange {
  accountId: string
  agentId: string
  /** All false takes the account away. */
  permissions: PortalGrantPermissions
  profile: string
}

export interface PortalAgentAccessBridge {
  read: () => Promise<PortalAccessRead>
  set: (change: PortalAccessChange) => Promise<PortalAccessApplied>
  /** Drops a named profile's own access, so it follows `default` again. */
  followDefault: (agentId: string, profile: string) => Promise<PortalAccessApplied>
  /** Which Cloud agent answers at each gateway address, as this app's own login last saw it. A saved connection can
   *  outlive the agent it was made for. */
  agentsAt: (urls: string[]) => Promise<(null | string)[]>
}
