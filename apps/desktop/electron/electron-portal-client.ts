/**
 * Unified Electron main-process Nous Portal client on the person's own OAuth login (`hermes-desktop`).
 *
 * Keeps tokens in the main process, refreshes automatically once on 401, handles 429 Retry-After
 * gracefully, and scrubs every transport error so raw Portal bodies (which can quote account mailboxes)
 * never reach the renderer.
 */

import crypto from 'node:crypto'

import type { IpcMain } from 'electron'

import { PROFILE_ID_ARG_RE } from '../../shared/src/profile-id'

import { type JsonCacheValue, readJsonErrorBody, readStatusCode } from './api-transport'
import type { NativeAccessTokenOptions } from './native-access-token'
import type {
  PortalAccessAccount,
  PortalAccessAgent,
  PortalAccessApplied,
  PortalAccessProfile,
  PortalAgentAccessBridge
} from './portal-agent-access-types'
import type {
  PortalAccountRemoved,
  PortalAccountRenamed,
  PortalConnectorRulesBridge,
  PortalMemberPolicySnapshot,
  PortalRulesSaved
} from './portal-connector-rules-types'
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
  agentIdFor?: (url: string) => null | string
  now?: () => number
  openExternal: (url: string) => Promise<void>
  portalBaseUrl: () => string
  request: (url: string, options: PortalRequestOptions & { bearer: string }) => Promise<JsonCacheValue>
}

export class PortalRateLimitError extends Error {
  readonly retryAfterSeconds: number
  readonly statusCode = 429

  constructor(retryAfter: number) {
    super(`Too many tries. Try again in ${retryAfter}s.`)
    this.retryAfterSeconds = retryAfter
  }
}

export const PORTAL_ID_RE = /^[\w-]{1,128}$/

const GRANTS_PATH = '/api/v1/grants'
const POLICY_PATH = '/api/v1/connectors/policy'
const ACCOUNTS_PATH = '/api/v1/connectors/accounts'
const GRANT_STATUSES: readonly PortalGrantStatus[] = ['approved', 'denied', 'expired', 'pending']
const OWNED_AGENTS_TTL_MS = 60_000

const BAD_GRANT = 'Nous Portal sent an access request this app cannot read.'
const GRANT_UNREACHABLE = "Can't reach Nous Portal. Try again."
const BAD_ACCESS = 'Invalid agent access data for Nous Portal.'
const ACCESS_UNREACHABLE = "Can't reach Nous Portal. Try again."
const BAD_RULES = 'Invalid connector rules for Nous Portal.'
const RULES_FAILED = 'Nous Portal did not save the connector rules.'
const ACCOUNT_FAILED = 'Nous Portal could not update the connected account.'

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

export function profileName(value: unknown, message: string): string {
  const name = nonEmptyText(value, message)

  return PROFILE_ID_ARG_RE.test(name) ? name : failPortal(message)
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

export function tokenHash(bearer: string): string {
  return crypto.createHash('sha256').update(bearer).digest('hex')
}

export function createPersonRequest(deps: Pick<ElectronPortalClientDeps, 'accessToken' | 'portalBaseUrl' | 'request'>) {
  return async (
    path: string,
    options: PortalRequestOptions
  ): Promise<null | { answer: JsonCacheValue; bearer: string }> => {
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

type PersonSend = ReturnType<typeof createPersonRequest>
type PinnedAsk = (path: string, options: PortalRequestOptions) => Promise<Record<string, JsonCacheValue>>

interface OwnedAgentsStore {
  clear: () => void
  has: (bearer: string, agentId: string) => boolean
  remember: (bearer: string, ids: Iterable<string>) => void
}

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

function accessProfileOf(value: JsonCacheValue): PortalAccessProfile {
  const raw = jsonRecord(value, BAD_ACCESS)
  const accounts = Object.entries(jsonRecord(raw.accounts, BAD_ACCESS)).map(
    ([key, permissions]) => [portalId(key, BAD_ACCESS), parsePermissions(permissions, BAD_ACCESS, true)] as const
  )

  return {
    accounts: Object.fromEntries(accounts),
    customized: boolFlag(raw.customized, BAD_ACCESS),
    profile: profileName(raw.profile, BAD_ACCESS)
  }
}

function accessAgentOf(value: JsonCacheValue): PortalAccessAgent {
  const raw = jsonRecord(value, BAD_ACCESS)
  const { kind, profiles } = raw

  if ((kind !== 'install' && kind !== 'hosted') || !Array.isArray(profiles)) {
    failPortal(BAD_ACCESS)
  }

  return {
    createdAt: nonEmptyText(raw.createdAt, BAD_ACCESS),
    id: portalId(raw.id, BAD_ACCESS),
    kind,
    name: nonEmptyText(raw.name, BAD_ACCESS),
    // A profile this app could not name in a request is left out; the rest of the agent stays usable.
    profiles: profiles
      .filter(entry => PROFILE_ID_ARG_RE.test(String(jsonRecord(entry, BAD_ACCESS).profile)))
      .map(accessProfileOf),
    revoked: boolFlag(raw.revoked, BAD_ACCESS)
  }
}

function accessAccountOf(value: JsonCacheValue): PortalAccessAccount {
  const raw = jsonRecord(value, BAD_ACCESS)

  return {
    connector: nonEmptyText(raw.connector, BAD_ACCESS),
    id: portalId(raw.id, BAD_ACCESS),
    label: nonEmptyText(raw.label, BAD_ACCESS),
    mailbox: raw.mailbox === null ? null : nonEmptyText(raw.mailbox, BAD_ACCESS),
    named: boolFlag(raw.named, BAD_ACCESS),
    usable: boolFlag(raw.usable, BAD_ACCESS)
  }
}

function appOnBody(body: Record<string, JsonCacheValue> | PortalMemberPolicySnapshot, connector: string) {
  switch (body.mode) {
    case 'allow':
      return { connectors: [...new Set([...textList(body.connectors, BAD_RULES), connector])] }
    case 'deny':
      return { disabledConnectors: textList(body.disabledConnectors, BAD_RULES).filter(slug => slug !== connector) }
    case 'deny-all':
      return { connectors: [connector] }
    case 'unrestricted':
      return { disabledConnectors: [] }
    default:
      return failPortal(BAD_RULES)
  }
}

/** The one 409 that means rules changed; Portal also answers 409 when no organization is chosen. */
const isPolicyConflict = (error: unknown) =>
  readStatusCode(error) === 409 && readJsonErrorBody(error)?.error === 'policy_changed'

function createGrantsApi(deps: ElectronPortalClientDeps, send: PersonSend, now: () => number) {
  const grantPath = (requestId: string, action = '') => `${GRANTS_PATH}/requests/${requestId}${action}`

  async function decide(requestId: string, action: '/approve' | '/deny', body: unknown): Promise<PortalGrantStatus> {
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

  return {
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

      return decide(portalId(requestId, 'Not an access request id.'), '/approve', {
        account_id: nonEmptyText(accountId, BAD_GRANT),
        permissions: parsePermissions(permissions, BAD_GRANT)
      })
    },

    deny: async (requestId: unknown): Promise<PortalGrantStatus> =>
      decide(portalId(requestId, 'Not an access request id.'), '/deny', {}),

    // SAFETY: portalId parses the renderer's value; agentAddress is only origin-compared against portalBaseUrl.
    async openPage(requestId: unknown, agentAddress?: unknown): Promise<PortalGrantPage> {
      const page = new URL(`${deps.portalBaseUrl()}/grants/${portalId(requestId, 'Not an access request id.')}`)

      if (
        agentAddress !== undefined &&
        !(URL.canParse(String(agentAddress)) && new URL(String(agentAddress)).origin === page.origin)
      ) {
        return 'other-portal'
      }

      await deps.openExternal(page.href)

      return 'opened'
    }
  }
}

function createAgentAccessApi(
  deps: ElectronPortalClientDeps,
  send: PersonSend,
  owned: OwnedAgentsStore,
  now: () => number
): PortalAgentAccessBridge {
  const profilePath = (agentId: string, profile: string) =>
    `${GRANTS_PATH}/agents/${portalId(agentId, BAD_ACCESS)}/profiles/${profileName(profile, BAD_ACCESS)}`

  async function writeAccess(path: string, options: PortalRequestOptions): Promise<PortalAccessApplied> {
    const sent = await send(path, options).catch(error => scrubPortalError(ACCESS_UNREACHABLE, error, now()))

    if (!sent) {
      throw new Error('Sign in to Nous Portal to change agent access.')
    }

    const { applied } = jsonRecord(sent.answer, BAD_ACCESS)

    return applied === 'now' || applied === 'applying' ? applied : failPortal(BAD_ACCESS)
  }

  return {
    async read() {
      try {
        const sent = await send(GRANTS_PATH, { method: 'GET' })

        if (!sent) {
          return { kind: 'signed-out' }
        }

        const { accounts, agents } = jsonRecord(sent.answer, BAD_ACCESS)

        if (!Array.isArray(accounts) || !Array.isArray(agents)) {
          failPortal(BAD_ACCESS)
        }

        const parsedAgents = agents.map(accessAgentOf)
        owned.remember(
          sent.bearer,
          parsedAgents.filter(agent => !agent.revoked).map(agent => agent.id)
        )

        return { accounts: accounts.map(accessAccountOf), agents: parsedAgents, kind: 'access' }
      } catch (error) {
        switch (readStatusCode(error)) {
          case 401:
          case 403:
            return { kind: 'signed-out' }
          case 404:
            return { kind: 'off' }
          default:
            return scrubPortalError(ACCESS_UNREACHABLE, error, now())
        }
      }
    },

    async set({ accountId, agentId, permissions, profile }) {
      return writeAccess(`${profilePath(agentId, profile)}/accounts/${portalId(accountId, BAD_ACCESS)}`, {
        body: { permissions: parsePermissions(permissions, BAD_ACCESS, true) },
        method: 'PUT'
      })
    },

    async followDefault(agentId, profile) {
      if (profile === 'default') {
        failPortal(BAD_ACCESS)
      }

      return writeAccess(profilePath(agentId, profile), { method: 'DELETE' })
    },

    async revokeAgent(agentId) {
      const applied = await writeAccess(`${GRANTS_PATH}/agents/${portalId(agentId, BAD_ACCESS)}`, {
        method: 'DELETE'
      })
      owned.clear()

      return applied
    },

    async agentsAt(urls) {
      return urls.map(url => deps.agentIdFor?.(String(url)) ?? null)
    }
  }
}

function createConnectorRulesApi(
  deps: ElectronPortalClientDeps,
  owned: OwnedAgentsStore,
  now: () => number
): PortalConnectorRulesBridge {
  /** Pins one login across ownership check and write so signing in as someone else mid-flight cannot mix principals. */
  async function withOwnedAgent<T>(
    agentId: string,
    work: (ask: PinnedAsk) => Promise<T>,
    onNotYours: () => T
  ): Promise<T> {
    let login: null | string | undefined

    const pinned = createPersonRequest({
      ...deps,
      accessToken: async options => (login = login && !options?.forceRefresh ? login : await deps.accessToken(options))
    })

    const ask: PinnedAsk = async (path, options) => {
      const sent = await pinned(path, options)

      if (!sent) {
        failPortal(BAD_RULES)
      }

      login = sent.bearer

      return jsonRecord(sent.answer, BAD_RULES)
    }

    const initialBearer = (login = await deps.accessToken())

    if (!initialBearer) {
      failPortal(BAD_RULES)
    }

    if (!owned.has(initialBearer, agentId)) {
      const { agents } = await ask(GRANTS_PATH, { method: 'GET' })

      if (!Array.isArray(agents)) {
        failPortal(BAD_RULES)
      }

      const ids = agents
        .map(agent => jsonRecord(agent, BAD_RULES))
        .filter(agent => agent.revoked !== true && typeof agent.id === 'string')
        .map(agent => String(agent.id))

      if (login) {
        owned.remember(login, ids)
      }

      if (!ids.includes(agentId)) {
        return onNotYours()
      }
    }

    return work(ask)
  }

  async function savePolicy(
    agentId: string,
    write: (ask: PinnedAsk) => Promise<Record<string, JsonCacheValue>>
  ): Promise<PortalRulesSaved> {
    try {
      return await withOwnedAgent<PortalRulesSaved>(
        portalId(agentId, BAD_RULES),
        async ask => ({ kind: 'saved', revision: nonEmptyText((await write(ask)).revision, BAD_RULES) }),
        () => ({ kind: 'not-yours' })
      )
    } catch (error) {
      if (isPolicyConflict(error)) {
        return { kind: 'conflict' }
      }

      scrubPortalError(RULES_FAILED, error, now())
    }
  }

  return {
    saveTools: ({ agentId, connector, disabledTools, expectedRevision }) =>
      savePolicy(agentId, ask =>
        ask(POLICY_PATH, {
          body: {
            expectedRevision: nonEmptyText(expectedRevision, BAD_RULES),
            scope: 'member',
            tools: { [nonEmptyText(connector, BAD_RULES)]: textList(disabledTools, BAD_RULES) }
          },
          method: 'PUT'
        })
      ),

    turnAppOn: ({ agentId, connector, memberLayer }) =>
      savePolicy(agentId, async ask => {
        const slug = nonEmptyText(connector, BAD_RULES)

        if (memberLayer) {
          return ask(POLICY_PATH, {
            body: {
              ...appOnBody(memberLayer, slug),
              expectedRevision: nonEmptyText(memberLayer.revision, BAD_RULES),
              scope: 'member'
            },
            method: 'PUT'
          })
        }

        const { layers } = await ask(POLICY_PATH, { method: 'GET' })
        const own = Array.isArray(layers)
          ? layers.map(l => jsonRecord(l, BAD_RULES)).find(l => l.kind === 'member')
          : undefined

        return own
          ? ask(POLICY_PATH, {
              body: {
                ...appOnBody(jsonRecord(own.body, BAD_RULES), slug),
                expectedRevision: nonEmptyText(own.revision, BAD_RULES),
                scope: 'member'
              },
              method: 'PUT'
            })
          : failPortal(BAD_RULES)
      }),

    async removeAccount({ agentId, connectionId }): Promise<PortalAccountRemoved> {
      const id = portalId(connectionId, ACCOUNT_FAILED)

      try {
        return await withOwnedAgent<PortalAccountRemoved>(
          portalId(agentId, ACCOUNT_FAILED),
          async ask => {
            await ask(`${ACCOUNTS_PATH}/${id}`, { method: 'DELETE' })

            return { kind: 'removed' }
          },
          () => ({ kind: 'not-yours' })
        )
      } catch (error) {
        if (readStatusCode(error) === 404 && readJsonErrorBody(error)?.error === 'connection_not_found') {
          return { kind: 'not-found' }
        }

        scrubPortalError(ACCOUNT_FAILED, error, now())
      }
    },

    async renameAccount({ agentId, alias, connectionId }): Promise<PortalAccountRenamed> {
      const id = portalId(connectionId, ACCOUNT_FAILED)
      const nextAlias = nonEmptyText(alias, ACCOUNT_FAILED)

      try {
        return await withOwnedAgent<PortalAccountRenamed>(
          portalId(agentId, ACCOUNT_FAILED),
          async ask => {
            const answer = await ask(`${ACCOUNTS_PATH}/${id}`, { body: { alias: nextAlias }, method: 'PATCH' })

            return { alias: typeof answer.alias === 'string' ? answer.alias : nextAlias, kind: 'renamed' }
          },
          () => ({ kind: 'not-yours' })
        )
      } catch (error) {
        const status = readStatusCode(error)
        const code = readJsonErrorBody(error)?.error

        if (status === 409 && code === 'alias_taken') {
          return { kind: 'alias-taken' }
        }

        if (status === 404 && code === 'connection_not_found') {
          return { kind: 'not-found' }
        }

        if (status === 400 && code === 'invalid_alias') {
          return { kind: 'invalid-alias' }
        }

        scrubPortalError(ACCOUNT_FAILED, error, now())
      }
    }
  }
}

export function createElectronPortalClient(deps: ElectronPortalClientDeps) {
  const now = () => deps.now?.() ?? Date.now()
  const send = createPersonRequest(deps)
  let cache: { expiresAt: number; hash: string; ids: Set<string> } | null = null

  const owned: OwnedAgentsStore = {
    clear: () => {
      cache = null
    },
    has: (bearer, agentId) =>
      Boolean(cache && cache.expiresAt > now() && cache.hash === tokenHash(bearer) && cache.ids.has(agentId)),
    remember: (bearer, ids) => {
      cache = { expiresAt: now() + OWNED_AGENTS_TTL_MS, hash: tokenHash(bearer), ids: new Set(ids) }
    }
  }

  return {
    agentAccess: createAgentAccessApi(deps, send, owned, now),
    connectorRules: createConnectorRulesApi(deps, owned, now),
    grants: createGrantsApi(deps, send, now),
    hasCachedOwnedAgent: owned.has,
    rememberOwnedAgents: owned.remember
  }
}

export type ElectronPortalClient = ReturnType<typeof createElectronPortalClient>

export function registerElectronPortalIpc(ipcMain: Pick<IpcMain, 'handle'>, client: ElectronPortalClient): void {
  ipcMain.handle('hermes:portal-grants:read', (_event, requestId) => client.grants.read(requestId))
  ipcMain.handle('hermes:portal-grants:approve', (_event, approval) => client.grants.approve(approval))
  ipcMain.handle('hermes:portal-grants:deny', (_event, requestId) => client.grants.deny(requestId))
  ipcMain.handle('hermes:portal-grants:open-page', (_event, requestId, agentAddress) =>
    client.grants.openPage(requestId, agentAddress)
  )
  ipcMain.handle('hermes:portal-agent-access:read', () => client.agentAccess.read())
  ipcMain.handle('hermes:portal-agent-access:set', (_event, change) => client.agentAccess.set(change))
  ipcMain.handle('hermes:portal-agent-access:follow-default', (_event, agentId, profile) =>
    client.agentAccess.followDefault(agentId, profile)
  )
  ipcMain.handle('hermes:portal-agent-access:revoke-agent', (_event, agentId) =>
    client.agentAccess.revokeAgent!(agentId)
  )
  ipcMain.handle('hermes:portal-agent-access:agents-at', (_event, urls) => client.agentAccess.agentsAt(urls))
  ipcMain.handle('hermes:portal-connector-rules:save-tools', (_event, change) => client.connectorRules.saveTools(change))
  ipcMain.handle('hermes:portal-connector-rules:turn-app-on', (_event, change) => client.connectorRules.turnAppOn(change))
  ipcMain.handle('hermes:portal-connector-rules:remove-account', (_event, change) =>
    client.connectorRules.removeAccount!(change)
  )
  ipcMain.handle('hermes:portal-connector-rules:rename-account', (_event, change) =>
    client.connectorRules.renameAccount!(change)
  )
}
