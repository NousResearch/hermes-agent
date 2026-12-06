/**
 * cloud-accounts.ts
 *
 * Desktop's own Nous Portal accounts (client `hermes-desktop`), any number at once. A portal
 * token is pinned to ONE team, so the unit is an account: one person (`sub`) in one team
 * (`org_id`), keyed `${sub}:${org_id}`. Each account is its own portal session (its own
 * single-flight refresh), its own discovery bindings and its own exchange:
 *
 *   - tokens live in the shared native token store under
 *     `<portal>/hermes-desktop-accounts/<encoded account id>` (accountTokenKey);
 *   - a second sign-in landing on an existing key REPLACES that session's tokens;
 *   - an account's bindings (cloud-agent-auth registry) are its own file, and its exchange
 *     only ever uses its own session: a binding can never mint for another account;
 *   - the single session earlier builds stored under the bare portal URL is moved to its
 *     account key on first load (and its bindings file with it).
 *
 * All I/O is injected so the lifecycle unit-tests without Electron.
 */

import type http from 'node:http'

import { readStatusCode } from './api-transport'
import { type CloudAgentAuth, type CloudAgentRegistry, type CloudAgentRegistryIo, createCloudAgentAuth, createCloudAgentRegistry } from './cloud-agent-auth'
import { cloudLoginRequiredError } from './cloud-auth-errors'
import { trimCloudOrg } from './cloud-discovery'
import type { CloudCreateBody, CloudMachineApi, CloudMachineRow } from './cloud-machine-api'
import { CLOUD_CREATE_TIMEOUT_MS, trimMachineRows } from './cloud-machine-api'
import type { CloudAccount, CloudOrg } from './cloud-machines-types'
import type { NativeTokenSet } from './native-oauth'
import { PORTAL_ACCOUNT_SCOPE, PORTAL_CLIENT_ID, PORTAL_TOKEN_PROVIDER, portalTokenIdentity } from './portal-oauth'
import { createPortalSession, type PortalSession } from './portal-session'
import { shellMessages } from './shell-wording'

const ACCOUNT_KEY_SEGMENT = 'hermes-desktop-accounts'

export interface AccountTokenStore {
  load: (key: string) => NativeTokenSet | null
  store: (key: string, tokens: NativeTokenSet) => void
  clear: (key: string) => void
  /** Every key in the store (already normalized). */
  keys: () => string[]
}

/** Agent bearer storage the per-account cloud-agent-auth writes through (the coordinator). */
export interface AgentTokenSink {
  store: (baseUrl: string, tokens: NativeTokenSet) => void
  clear: (baseUrl: string) => void
  load: (baseUrl: string) => NativeTokenSet | null
  urls: () => string[]
}

export interface DesktopAccountsDeps {
  portalBaseUrl: () => string
  normalizeKey: (url: string) => string
  tokens: AccountTokenStore
  agentTokens: AgentTokenSink
  /** Non-secret account facts (team name, label): `{accounts: {id: {label, org}}}`. */
  meta: CloudAgentRegistryIo
  /** One bindings file per account. */
  registryIo: (accountId: string) => CloudAgentRegistryIo
  /** The bindings file earlier builds wrote for the single session, or null. */
  legacyRegistryIo?: () => CloudAgentRegistryIo | null
  postJson: (url: string, body: unknown, opts?: { timeoutMs?: number }) => Promise<any>
  /** Cookieless JSON fetch with a bearer; throws an httpStatusError on >= 400. */
  fetchJson: (url: string, token: null, opts: { method: string; bearer: string; body?: unknown; headers?: Record<string, string>; timeoutMs?: number }) => Promise<any>
  openExternal: (url: string) => Promise<void>
  createServer?: typeof http.createServer
  log?: (line: string) => void
  nowMs?: () => number
}

export interface DesktopAccount {
  id: string
  session: PortalSession
  registry: CloudAgentRegistry
  auth: CloudAgentAuth
  api: CloudMachineApi
  /** GET /api/agents with this account's bearer (one forced refresh on a 401). */
  list: () => Promise<{ machines: CloudMachineRow[]; org: CloudOrg | null }>
  describe: () => CloudAccount
}

interface AccountMeta {
  label: null | string
  org: CloudOrg | null
}

const trimBase = (url: string) => String(url).trim().replace(/\/+$/, '')

export function accountTokenKey(portalBaseUrl: string, accountId: string): string {
  return `${trimBase(portalBaseUrl)}/${ACCOUNT_KEY_SEGMENT}/${encodeURIComponent(accountId)}`
}

export function createDesktopAccounts(deps: DesktopAccountsDeps) {
  const log = deps.log ?? (() => undefined)
  const portal = () => trimBase(deps.portalBaseUrl())
  const keyFor = (id: string) => deps.normalizeKey(accountTokenKey(portal(), id))
  const accounts = new Map<string, DesktopAccount>()
  let loaded = false
  let metaCache: null | Record<string, AccountMeta> = null

  const readMeta = (): Record<string, AccountMeta> => {
    if (!metaCache) {
      try {
        const parsed = JSON.parse(deps.meta.readText())

        metaCache = parsed && typeof parsed.accounts === 'object' && parsed.accounts ? parsed.accounts : {}
      } catch {
        metaCache = {}
      }
    }

    return metaCache!
  }

  const writeMeta = (next: Record<string, AccountMeta>) => {
    metaCache = next

    try {
      deps.meta.writeText(JSON.stringify({ version: 1, accounts: next }))
    } catch {
      // Display facts only; the next listing restores them.
    }
  }

  const updateMeta = (id: string, patch: Partial<AccountMeta>) => {
    const current = readMeta()
    const previous: AccountMeta = current[id] ?? { label: null, org: null }
    writeMeta({ ...current, [id]: { ...previous, ...patch } })
  }

  function bearerFetch(session: PortalSession) {
    return async (url: string, opts: { method: string; body?: unknown; headers?: Record<string, string>; timeoutMs?: number }) => {
      let bearer = await session.getPortalAccessToken()

      if (!bearer) {
        throw cloudLoginRequiredError(shellMessages.cloudNotSignedIn())
      }

      try {
        return await deps.fetchJson(url, null, { ...opts, bearer })
      } catch (error) {
        if (readStatusCode(error) !== 401) {
          throw error
        }

        const rotated = await session.getPortalAccessToken({ forceRefresh: true, rejectedAccessToken: bearer })

        if (!rotated || rotated === bearer) {
          throw cloudLoginRequiredError(shellMessages.cloudSessionExpired(), error)
        }

        bearer = rotated

        return deps.fetchJson(url, null, { ...opts, bearer })
      }
    }
  }

  function makeAccount(id: string, orgId: string): DesktopAccount {
    const key = keyFor(id)

    const session = createPortalSession({
      resolvePortalBaseUrl: portal,
      loadTokens: () => deps.tokens.load(key),
      storeTokens: (_portal, tokens) => deps.tokens.store(key, tokens),
      clearTokens: () => deps.tokens.clear(key),
      postJson: deps.postJson,
      openExternal: deps.openExternal,
      createServer: deps.createServer,
      rememberLog: log,
      scope: PORTAL_ACCOUNT_SCOPE
    })

    const registry = createCloudAgentRegistry(deps.registryIo(id), deps.normalizeKey)
    registry.setOrgId(orgId)
    const fetchWithBearer = bearerFetch(session)
    const agentsUrl = () => `${portal()}/api/agents`

    const list = async () => {
      const body = await fetchWithBearer(agentsUrl(), { method: 'GET', timeoutMs: 15_000 })
      const org = trimCloudOrg(body?.org)

      if (org) {
        updateMeta(id, { org })
      }

      return { machines: trimMachineRows(body), org }
    }

    const auth = createCloudAgentAuth({
      normalizeBaseUrl: deps.normalizeKey,
      registry,
      exchangeForAgent: agentId => session.exchangeForAgent(agentId),
      storeAgentTokens: deps.agentTokens.store,
      clearAgentTokens: deps.agentTokens.clear,
      listStoredTokenUrls: deps.agentTokens.urls,
      loadStoredTokens: deps.agentTokens.load,
      clearPortalSession: () => session.logout(),
      discoverAgents: async () => (await list()).machines,
      log,
      nowMs: deps.nowMs
    })

    const api: CloudMachineApi = {
      eligibility: () => fetchWithBearer(`${agentsUrl()}/eligibility`, { method: 'GET', timeoutMs: 15_000 }),
      create: (body: CloudCreateBody, idempotencyKey: string) =>
        fetchWithBearer(agentsUrl(), {
          method: 'POST',
          body,
          headers: { 'Idempotency-Key': idempotencyKey },
          timeoutMs: CLOUD_CREATE_TIMEOUT_MS
        }),
      get: machineId => fetchWithBearer(`${agentsUrl()}/${encodeURIComponent(machineId)}`, { method: 'GET', timeoutMs: 15_000 }),
      start: machineId =>
        fetchWithBearer(`${agentsUrl()}/${encodeURIComponent(machineId)}/start`, { method: 'POST', body: {}, timeoutMs: 60_000 })
    }

    const describe = (): CloudAccount => {
      const stored = session.storedTokens()
      const identity = stored ? portalTokenIdentity(stored.accessToken) : null
      const meta = readMeta()[id]
      const [userId] = splitAccountId(id)

      return {
        id,
        userId,
        label: identity?.label ?? meta?.label ?? null,
        org: meta?.org ?? { id: orgId, slug: null, name: orgId, isPersonal: false, role: 'MEMBER' },
        canCreate: Boolean(identity?.scopes.includes('agents:write')),
        source: 'desktop',
        canConnect: true
      }
    }

    return { id, session, registry, auth, api, list, describe }
  }

  /** Move the single session earlier builds kept under the bare portal URL to its account key. */
  function migrateLegacySession(): void {
    const legacyKey = deps.normalizeKey(portal())
    const tokens = deps.tokens.load(legacyKey)

    if (!tokens || tokens.provider !== PORTAL_TOKEN_PROVIDER) {
      return
    }

    const identity = portalTokenIdentity(tokens.accessToken)

    if (!identity) {
      log('[cloud] kept an earlier Hermes Cloud sign-in that names no account; sign in again to list it')

      return
    }

    const id = `${identity.userId}:${identity.orgId}`
    deps.tokens.store(keyFor(id), tokens)
    deps.tokens.clear(legacyKey)

    const legacy = deps.legacyRegistryIo?.()

    if (legacy) {
      try {
        deps.registryIo(id).writeText(legacy.readText())
        legacy.writeText(JSON.stringify({ version: 2, orgId: null, agents: {} }))
      } catch {
        // No earlier bindings: the first listing records them.
      }
    }

    updateMeta(id, { label: identity.label })
    log('[cloud] moved the earlier Hermes Cloud sign-in to its account')
  }

  function load(): void {
    if (loaded) {
      return
    }

    loaded = true
    migrateLegacySession()
    const prefix = deps.normalizeKey(accountTokenKey(portal(), 'x')).replace(/x$/, '')

    for (const key of deps.tokens.keys()) {
      if (!key.startsWith(prefix)) {
        continue
      }

      const id = decodeURIComponent(key.slice(prefix.length))
      const [, orgId] = splitAccountId(id)

      if (orgId && !accounts.has(id)) {
        accounts.set(id, makeAccount(id, orgId))
      }
    }
  }

  function list(): DesktopAccount[] {
    load()

    return [...accounts.values()].filter(account => account.session.hasLivePortalSession())
  }

  function get(id: string): DesktopAccount | null {
    load()
    const account = accounts.get(id)

    return account && account.session.hasLivePortalSession() ? account : null
  }

  // The pending browser sign-in (one at a time, like the PR's single session).
  let pendingLogin: null | PortalSession = null

  /**
   * Browser sign-in for one more account. The flow runs against a scratch session; the token
   * set it lands names the account (`sub` + `org_id`), and is then installed on that
   * account's session, replacing an existing one's tokens.
   */
  async function addAccount(): Promise<{ account: DesktopAccount | null; cancelled: boolean }> {
    load()
    const scratch = new Map<string, NativeTokenSet>()

    const flow = createPortalSession({
      resolvePortalBaseUrl: portal,
      loadTokens: key => scratch.get(key) ?? null,
      storeTokens: (key, tokens) => scratch.set(key, tokens),
      clearTokens: key => scratch.delete(key),
      postJson: deps.postJson,
      openExternal: deps.openExternal,
      createServer: deps.createServer,
      rememberLog: log,
      scope: PORTAL_ACCOUNT_SCOPE
    })

    pendingLogin?.cancelLogin()
    pendingLogin = flow

    try {
      const result = await flow.login()
      const tokens = [...scratch.values()][0]

      if (result.cancelled || !result.signedIn || !tokens) {
        return { account: null, cancelled: true }
      }

      const identity = portalTokenIdentity(tokens.accessToken)

      if (!identity) {
        throw new Error('Hermes Cloud returned a sign-in that names no account or team.')
      }

      const id = `${identity.userId}:${identity.orgId}`
      const account = accounts.get(id) ?? makeAccount(id, identity.orgId)
      accounts.set(id, account)
      account.session.adoptTokens(tokens)
      updateMeta(id, { label: identity.label })
      log('[cloud] signed in a Hermes Cloud account')

      return { account, cancelled: false }
    } finally {
      if (pendingLogin === flow) {
        pendingLogin = null
      }
    }
  }

  /** Revoke, forget the session and its bindings; bearers minted from it are cleared. */
  async function removeAccount(id: string): Promise<boolean> {
    load()
    const account = accounts.get(id)

    if (!account) {
      return false
    }

    const refreshToken = account.session.storedTokens()?.refreshToken

    if (refreshToken) {
      try {
        await deps.postJson(`${portal()}/api/oauth/revoke`, { token: refreshToken, client_id: PORTAL_CLIENT_ID }, { timeoutMs: 10_000 })
      } catch (error) {
        log(`[cloud] could not revoke a Hermes Cloud sign-in: ${error instanceof Error ? error.message : String(error)}`)
      }
    }

    for (const url of account.registry.urls()) {
      deps.agentTokens.clear(url)
    }

    account.registry.clear()
    account.session.logout()
    accounts.delete(id)
    const { [id]: _dropped, ...rest } = readMeta()
    writeMeta(rest)

    return true
  }

  return {
    load,
    list,
    get,
    addAccount,
    removeAccount,
    cancelLogin: () => pendingLogin?.cancelLogin() ?? false,
    pendingAuthorizeUrl: () => pendingLogin?.pendingAuthorizeUrl() ?? null
  }
}

export type DesktopAccounts = ReturnType<typeof createDesktopAccounts>

/** `${userId}:${orgId}`; the user id is the part before the LAST colon-free org id. */
export function splitAccountId(id: string): [string, string] {
  const at = id.lastIndexOf(':')

  return at > 0 ? [id.slice(0, at), id.slice(at + 1)] : [id, '']
}
