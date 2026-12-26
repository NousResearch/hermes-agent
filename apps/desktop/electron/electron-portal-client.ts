/**
 * Unified Electron main-process Nous Portal client on the person's own OAuth login (`hermes-desktop`).
 *
 * Keeps tokens in the main process, refreshes automatically once on 401, handles 429 Retry-After
 * gracefully, and scrubs every transport error so raw Portal bodies (which can quote account mailboxes)
 * never reach the renderer.
 */

import type { IpcMain } from 'electron'

import { type JsonCacheValue, readStatusCode } from './api-transport'
import type { NativeAccessTokenOptions } from './native-access-token'
import type {
  PortalGrantAccount,
  PortalGrantPage,
  PortalGrantPermissions,
  PortalGrantRead,
  PortalGrantRequest,
  PortalGrantStatus
} from './portal-grants-types'
import { isPortalRateLimited, retryAfterSeconds } from './portal-oauth'

export type PortalHttpMethod = 'DELETE' | 'GET' | 'PATCH' | 'POST' | 'PUT'

export interface PortalRequestOptions {
  body?: unknown
  method: PortalHttpMethod
}

export interface ElectronPortalClientDeps {
  accessToken: (options?: NativeAccessTokenOptions) => Promise<null | string>
  now?: () => number
  openExternal: (url: string) => Promise<void>
  portalBaseUrl: () => string
  request: (url: string, options: PortalRequestOptions & { bearer: string }) => Promise<JsonCacheValue>
}

export class PortalRateLimitError extends Error {
  readonly retryAfterSeconds: number
  readonly statusCode = 429

  constructor(retryAfter: number) {
    super(`Too many requests to Nous Portal. Try again in ${retryAfter} seconds.`)
    this.name = 'PortalRateLimitError'
    this.retryAfterSeconds = retryAfter
  }
}

export const PORTAL_ID_RE = /^[\w-]{1,128}$/

const GRANT_STATUSES: readonly PortalGrantStatus[] = ['approved', 'denied', 'expired', 'pending']

export function failPortal(message: string): never {
  throw new Error(message)
}

export function jsonRecord(value: unknown, message: string): Record<string, JsonCacheValue> {
  if (!(value instanceof Object) || Array.isArray(value)) {
    failPortal(message)
  }

  return value as Record<string, JsonCacheValue>
}

export function nonEmptyText(value: unknown, message: string): string {
  return typeof value === 'string' && value.length > 0 ? value : failPortal(message)
}

export function textList(value: unknown, message: string): string[] {
  return Array.isArray(value) ? value.map(item => nonEmptyText(item, message)) : failPortal(message)
}

export function boolFlag(value: unknown, message: string): boolean {
  return value === true || value === false ? value : failPortal(message)
}

export function portalId(value: unknown, message: string): string {
  const key = nonEmptyText(value, message)

  return PORTAL_ID_RE.test(key) ? key : failPortal(message)
}

export function parsePermissions(value: unknown, message: string, strict = false): PortalGrantPermissions {
  const raw = jsonRecord(value, message)

  if (!strict) {
    return {
      delete: raw.delete === true,
      read: raw.read === true,
      watch: raw.watch === true,
      write: raw.write === true
    }
  }

  const read = boolFlag(raw.read, message)
  const watch = boolFlag(raw.watch, message)

  if (watch && !read) {
    failPortal(message)
  }

  return { delete: boolFlag(raw.delete, message), read, watch, write: boolFlag(raw.write, message) }
}

/** Never rethrow raw transport errors: invalid-JSON / HTTP error bodies can quote account mailboxes. */
export function scrubPortalError(fallbackMessage: string, error: unknown, nowMs = Date.now()): never {
  if (error instanceof PortalRateLimitError) {
    throw error
  }

  if (isPortalRateLimited(error)) {
    throw new PortalRateLimitError(retryAfterSeconds(error, nowMs))
  }

  throw new Error(fallbackMessage)
}

export function createPersonRequest(deps: Pick<ElectronPortalClientDeps, 'accessToken' | 'portalBaseUrl' | 'request'>) {
  return async (path: string, options: PortalRequestOptions): Promise<null | { answer: JsonCacheValue; bearer: string }> => {
    const bearer = await deps.accessToken()

    if (!bearer) {
      return null
    }

    const attempt = (token: string) => deps.request(deps.portalBaseUrl() + path, { ...options, bearer: token })

    try {
      return { answer: await attempt(bearer), bearer }
    } catch (error) {
      if (readStatusCode(error) !== 401) {
        throw error
      }
    }

    const renewed = await deps.accessToken({ forceRefresh: true, rejectedAccessToken: bearer })

    return renewed && renewed !== bearer ? { answer: await attempt(renewed), bearer: renewed } : null
  }
}

const BAD_GRANT = 'Nous Portal sent an access request this app cannot read.'
const GRANT_UNREACHABLE = 'Nous Portal could not be reached for this access request.'

function statusOf(value: unknown): PortalGrantStatus {
  const status = GRANT_STATUSES.find(candidate => candidate === jsonRecord(value, BAD_GRANT).status)

  return status ?? failPortal(BAD_GRANT)
}

function grantAccountOf(value: unknown): PortalGrantAccount {
  const raw = jsonRecord(value, BAD_GRANT)

  return {
    id: nonEmptyText(raw.id, BAD_GRANT),
    label: nonEmptyText(raw.label, BAD_GRANT),
    mailbox: typeof raw.mailbox === 'string' ? raw.mailbox : null
  }
}

function grantRequestOf(value: unknown): PortalGrantRequest {
  const raw = jsonRecord(value, BAD_GRANT)

  return {
    accounts: Array.isArray(raw.accounts) ? raw.accounts.map(grantAccountOf) : [],
    agentName: nonEmptyText(jsonRecord(raw.agent, BAD_GRANT).name, BAD_GRANT),
    connector: nonEmptyText(raw.connector, BAD_GRANT),
    permissions: parsePermissions(raw.permissions, BAD_GRANT),
    status: statusOf(raw)
  }
}

export function createElectronPortalClient(deps: ElectronPortalClientDeps) {
  const now = () => deps.now?.() ?? Date.now()
  const send = createPersonRequest(deps)
  const grantPath = (requestId: string, action = '') => `/api/v1/grants/requests/${requestId}${action}`

  async function decideGrant(requestId: string, action: '/approve' | '/deny', body: unknown): Promise<PortalGrantStatus> {
    try {
      const sent = await send(grantPath(requestId, action), { body, method: 'POST' })

      if (!sent) {
        throw new Error('Sign in to Nous Portal to answer this request.')
      }

      return statusOf(sent.answer)
    } catch (error) {
      if (error instanceof Error && error.message.startsWith('Sign in')) {
        throw error
      }

      // Answered somewhere else first: what stands is what the Portal says now.
      if (readStatusCode(error) === 409) {
        try {
          const current = await send(grantPath(requestId), { method: 'GET' })

          if (!current) {
            throw new Error('Sign in to Nous Portal to answer this request.')
          }

          return statusOf(current.answer)
        } catch (followUp) {
          scrubPortalError(GRANT_UNREACHABLE, followUp, now())
        }
      }

      scrubPortalError(GRANT_UNREACHABLE, error, now())
    }
  }

  const grants = {
    async read(requestId: unknown): Promise<PortalGrantRead> {
      const id = portalId(requestId, 'Not an access request id.')

      try {
        const sent = await send(grantPath(id), { method: 'GET' })

        return sent ? { kind: 'request', request: grantRequestOf(sent.answer) } : { kind: 'signed-out' }
      } catch (error) {
        // A login from before `grants:approve` cannot answer here; the person can, on the Portal's page.
        if (readStatusCode(error) === 401 || readStatusCode(error) === 403) {
          return { kind: 'signed-out' }
        }

        if (error instanceof Error && error.message === BAD_GRANT) {
          throw error
        }

        scrubPortalError(GRANT_UNREACHABLE, error, now())
      }
    },

    async approve(approval: unknown): Promise<PortalGrantStatus> {
      const { accountId, permissions, requestId } = jsonRecord(approval, BAD_GRANT)

      return decideGrant(portalId(requestId, 'Not an access request id.'), '/approve', {
        account_id: nonEmptyText(accountId, BAD_GRANT),
        permissions: parsePermissions(permissions, BAD_GRANT)
      })
    },

    deny: async (requestId: unknown): Promise<PortalGrantStatus> =>
      decideGrant(portalId(requestId, 'Not an access request id.'), '/deny', {}),

    // SAFETY: portalId parses the renderer's value; agentAddress is only origin-compared against portalBaseUrl.
    async openPage(requestId: unknown, agentAddress?: unknown): Promise<PortalGrantPage> {
      const page = new URL(`${deps.portalBaseUrl()}/grants/${portalId(requestId, 'Not an access request id.')}`)

      if (agentAddress !== undefined && !(URL.canParse(String(agentAddress)) && new URL(String(agentAddress)).origin === page.origin)) {
        return 'other-portal'
      }

      await deps.openExternal(page.href)

      return 'opened'
    }
  }

  return { grants }
}

export type ElectronPortalClient = ReturnType<typeof createElectronPortalClient>

export function registerElectronPortalIpc(ipcMain: Pick<IpcMain, 'handle'>, client: ElectronPortalClient): void {
  ipcMain.handle('hermes:portal-grants:read', (_event, requestId) => client.grants.read(requestId))
  ipcMain.handle('hermes:portal-grants:approve', (_event, approval) => client.grants.approve(approval))
  ipcMain.handle('hermes:portal-grants:deny', (_event, requestId) => client.grants.deny(requestId))
  ipcMain.handle('hermes:portal-grants:open-page', (_event, requestId, agentAddress) =>
    client.grants.openPage(requestId, agentAddress)
  )
}
