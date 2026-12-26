export type PortalGrantPermissions = Record<'delete' | 'read' | 'watch' | 'write', boolean>
export type PortalGrantStatus = 'approved' | 'denied' | 'expired' | 'pending'

export interface PortalGrantAccount {
  id: string
  label: string
  mailbox: null | string
}

export interface PortalGrantRequest {
  accounts: PortalGrantAccount[]
  agentName: string
  connector: string
  permissions: PortalGrantPermissions
  status: PortalGrantStatus
}

export interface PortalGrantApproval {
  accountId: string
  permissions: PortalGrantPermissions
  requestId: string
}

/** `other-portal`: the request is on a Portal this app does not use, so nothing was opened. */
export type PortalGrantPage = 'opened' | 'other-portal'

/** `signed-out`: this app has no Portal login that may answer, so the person answers in the browser. */
export type PortalGrantRead = { kind: 'request'; request: PortalGrantRequest } | { kind: 'signed-out' }
