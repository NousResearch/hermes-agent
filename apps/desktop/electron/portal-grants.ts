/**
 * The person's half of an agent's access request, on their own Portal login (client `hermes-desktop`).
 *
 * An agent holds only a request id. The account names, and the right to approve, are reachable solely with this
 * login, which stays in the main process: the renderer gets the parsed request and never a token.
 */

import type { IpcMain } from 'electron'

import { readStatusCode } from './api-transport'
import type {
  PortalGrantAccount,
  PortalGrantPermissions,
  PortalGrantRead,
  PortalGrantRequest,
  PortalGrantStatus
} from './portal-grants-types'

const STATUSES: readonly PortalGrantStatus[] = ['approved', 'denied', 'expired', 'pending']

export interface PortalGrantsDeps {
  portalBaseUrl: () => string
  accessToken: () => Promise<null | string>
  /** A JSON request authorized by `bearer`; a status of 400 or more rejects with that status. */
  request: (url: string, options: { bearer: string; body?: unknown; method: 'GET' | 'POST' }) => Promise<unknown>
}

function record(value: unknown): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error('Nous Portal sent an access request this app cannot read.')
  }

  return Object.fromEntries(Object.entries(value))
}

function text(value: unknown): string {
  if (typeof value !== 'string' || !value) {
    throw new Error('Nous Portal sent an access request this app cannot read.')
  }

  return value
}

function permissionsOf(value: unknown): PortalGrantPermissions {
  const raw = record(value)

  return { delete: raw.delete === true, read: raw.read === true, watch: raw.watch === true, write: raw.write === true }
}

function statusOf(value: unknown): PortalGrantStatus {
  const status = STATUSES.find(candidate => candidate === record(value).status)

  if (!status) {
    throw new Error('Nous Portal sent an access request this app cannot read.')
  }

  return status
}

function accountOf(value: unknown): PortalGrantAccount {
  const raw = record(value)

  return { id: text(raw.id), label: text(raw.label), mailbox: typeof raw.mailbox === 'string' ? raw.mailbox : null }
}

function requestOf(value: unknown): PortalGrantRequest {
  const raw = record(value)

  return {
    accounts: Array.isArray(raw.accounts) ? raw.accounts.map(accountOf) : [],
    agentName: text(record(raw.agent).name),
    connector: text(raw.connector),
    permissions: permissionsOf(raw.permissions),
    status: statusOf(raw)
  }
}

/** The id goes into a URL the person's login is sent to, so nothing but an id gets through. */
function requestIdOf(value: unknown): string {
  if (typeof value !== 'string' || !/^[\w-]{1,128}$/.test(value)) {
    throw new Error('Not an access request id.')
  }

  return value
}

export function createPortalGrants(deps: PortalGrantsDeps) {
  const url = (requestId: string, action = '') => `${deps.portalBaseUrl()}/api/v1/grants/requests/${requestId}${action}`

  async function decide(requestId: string, action: '/approve' | '/deny', body: unknown): Promise<PortalGrantStatus> {
    const token = await deps.accessToken()

    if (!token) {
      throw new Error('Sign in to Nous Portal to answer this request.')
    }

    try {
      return statusOf(await deps.request(url(requestId, action), { bearer: token, body, method: 'POST' }))
    } catch (error) {
      // Answered somewhere else first: what stands is what the Portal says now.
      if (readStatusCode(error) === 409) {
        return statusOf(await deps.request(url(requestId), { bearer: token, method: 'GET' }))
      }

      throw error
    }
  }

  return {
    async read(requestId: unknown): Promise<PortalGrantRead> {
      const id = requestIdOf(requestId)
      const token = await deps.accessToken()

      if (!token) {
        return { kind: 'signed-out' }
      }

      try {
        return { kind: 'request', request: requestOf(await deps.request(url(id), { bearer: token, method: 'GET' })) }
      } catch (error) {
        // A login from before `grants:approve` cannot answer here; the person can, on the Portal's page.
        if (readStatusCode(error) === 403) {
          return { kind: 'signed-out' }
        }

        throw error
      }
    },

    async approve(approval: unknown): Promise<PortalGrantStatus> {
      const { accountId, permissions, requestId } = record(approval)

      return decide(requestIdOf(requestId), '/approve', {
        account_id: text(accountId),
        permissions: permissionsOf(permissions)
      })
    },

    deny: async (requestId: unknown): Promise<PortalGrantStatus> => decide(requestIdOf(requestId), '/deny', {})
  }
}

export function registerPortalGrantsIpc(
  ipcMain: Pick<IpcMain, 'handle'>,
  grants: ReturnType<typeof createPortalGrants>
): void {
  ipcMain.handle('hermes:portal-grants:read', (_event, requestId) => grants.read(requestId))
  ipcMain.handle('hermes:portal-grants:approve', (_event, approval) => grants.approve(approval))
  ipcMain.handle('hermes:portal-grants:deny', (_event, requestId) => grants.deny(requestId))
}
