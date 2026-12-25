import type { PortalGrantPermissions } from './portal-grants-types'

export interface PortalAccessAccount {
  id: string
  connector: string
  label: string
  mailbox: null | string
  named: boolean
  usable: boolean
}

export interface PortalAccessProfile {
  profile: string
  customized: boolean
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

export type PortalAccessRead =
  | { kind: 'access'; accounts: PortalAccessAccount[]; agents: PortalAccessAgent[] }
  | { kind: 'off' }
  | { kind: 'signed-out' }

/** `applying`: saved, but agents may keep the earlier access for a moment. Sending the same access again is safe. */
export type PortalAccessApplied = 'applying' | 'now'

export interface PortalAccessChange {
  accountId: string
  agentId: string
  permissions: PortalGrantPermissions
  profile: string
}

export interface PortalAgentAccessBridge {
  read: () => Promise<PortalAccessRead>
  set: (change: PortalAccessChange) => Promise<PortalAccessApplied>
  followDefault: (agentId: string, profile: string) => Promise<PortalAccessApplied>
  revokeAgent?: (agentId: string) => Promise<PortalAccessApplied>
  /** A saved connection can outlive the agent it was made for. */
  agentsAt: (urls: string[]) => Promise<(null | string)[]>
}
