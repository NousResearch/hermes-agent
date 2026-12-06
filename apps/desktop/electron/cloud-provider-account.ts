/**
 * cloud-provider-account.ts
 *
 * The `provider` account: this install's own Nous Portal login (the model-provider sign-in,
 * client `hermes-cli`), held by the LOCAL gateway, which lists, mints machine tokens and
 * creates through `/api/cloud/agents*` (GATEWAY_CONTRACT.md). No browser step on Desktop.
 *
 *   - it exists while `GET /api/cloud/agents` answers 200; a 409 `portal_signin_required`
 *     means the install is not signed in to Nous (no provider account);
 *   - its id is `${account.userId}:${org.id}`; when that changes (another login), every
 *     binding and bearer minted under the previous one is dropped;
 *   - `canConnect` turns false when a token call answers 409 `exchange_unsupported` (an older
 *     portal), `canCreate` when a write answers 403 `insufficient_scope`; both last until
 *     the next app start;
 *   - the token audience is the machine id from the provider listing only (the same
 *     cloud-agent-auth bindings the desktop accounts use), never renderer input.
 */

import { readStatusCode } from './api-transport'
import type { AgentTokenSink } from './cloud-accounts'
import { type CloudAgentAuth, type CloudAgentRegistry, createCloudAgentAuth } from './cloud-agent-auth'
import { cloudLoginRequiredError } from './cloud-auth-errors'
import { trimCloudOrg } from './cloud-discovery'
import { CLOUD_CREATE_TIMEOUT_MS, cloudErrorCode, type CloudMachineApi, type CloudMachineRow, trimMachineRows } from './cloud-machine-api'
import type { CloudAccount, CloudOrg } from './cloud-machines-types'
import type { NativeTokenSet } from './native-oauth'
import { parseAgentTokenResponse } from './portal-oauth'

export interface LocalGatewayRequest {
  method: string
  body?: unknown
  headers?: Record<string, string>
  timeoutMs?: number
}

export interface ProviderAccountDeps {
  /** The local gateway REST call, or null when the local backend is not running as the
   *  delegate route (Desktop never spawns one just to list machines). */
  localGateway: () => null | ((path: string, request: LocalGatewayRequest) => Promise<any>)
  registry: CloudAgentRegistry
  normalizeBaseUrl: (url: string) => string
  agentTokens: AgentTokenSink
  log?: (line: string) => void
  nowMs?: () => number
}

export const PROVIDER_CONNECT_UNSUPPORTED_MESSAGE =
  'This Nous login cannot connect to machines yet. Add the account on the Machines page to connect.'

const AGENTS = '/api/cloud/agents'

export function createProviderAccount(deps: ProviderAccountDeps) {
  const log = deps.log ?? (() => undefined)
  const nowSeconds = () => Math.floor((deps.nowMs?.() ?? Date.now()) / 1_000)
  let account: CloudAccount | null = null
  let canCreate = true
  let canConnect = true

  const gateway = () => {
    const call = deps.localGateway()

    if (!call) {
      throw cloudLoginRequiredError('This device is not running Hermes, so its Nous login cannot be used.')
    }

    return call
  }

  const describe = (): CloudAccount | null => (account ? { ...account, canCreate, canConnect } : null)

  function adopt(next: CloudAccount | null): void {
    if (next?.id !== account?.id && deps.registry.urls().length > 0) {
      log('[cloud] the Nous login changed; dropping the previous login\'s machine tokens')

      for (const url of deps.registry.urls()) {
        deps.agentTokens.clear(url)
      }

      deps.registry.clear()
    }

    // The registry's org fence stays unset: a listing reconciled after this always comes
    // from the login that answered it.
    account = next
  }

  /** List through the local gateway; null = no provider account (not signed in / no local). */
  async function list(): Promise<null | { machines: CloudMachineRow[]; org: CloudOrg | null }> {
    const call = deps.localGateway()

    if (!call) {
      return null
    }

    let body: any

    try {
      body = await call(AGENTS, { method: 'GET', timeoutMs: 20_000 })
    } catch (error) {
      if (readStatusCode(error) === 409 && cloudErrorCode(error) === 'portal_signin_required') {
        adopt(null)

        return null
      }

      throw error
    }

    const org = trimCloudOrg(body?.org)
    const userId = typeof body?.account?.userId === 'string' ? body.account.userId : ''

    if (!org || !userId) {
      // An older gateway (no account block) or a login that needs a team pick: it lists
      // nothing Desktop can key, so there is no provider account to show.
      adopt(null)

      return null
    }

    adopt({
      id: `${userId}:${org.id}`,
      userId,
      label: typeof body.account.label === 'string' && body.account.label ? body.account.label : null,
      org,
      canCreate,
      source: 'provider',
      canConnect
    })

    return { machines: trimMachineRows(body), org }
  }

  async function exchange(machineId: string): Promise<NativeTokenSet> {
    if (!canConnect) {
      throw cloudLoginRequiredError(PROVIDER_CONNECT_UNSUPPORTED_MESSAGE)
    }

    try {
      const body = await gateway()(`${AGENTS}/${encodeURIComponent(machineId)}/token`, { method: 'POST', body: {}, timeoutMs: 20_000 })

      return parseAgentTokenResponse(body, machineId, nowSeconds())
    } catch (error) {
      if (readStatusCode(error) === 409 && cloudErrorCode(error) === 'exchange_unsupported') {
        canConnect = false
        log('[cloud] the Nous login cannot mint machine tokens on this portal; Connect offers a Desktop sign-in')

        throw cloudLoginRequiredError(PROVIDER_CONNECT_UNSUPPORTED_MESSAGE, error)
      }

      throw error
    }
  }

  const auth: CloudAgentAuth = createCloudAgentAuth({
    normalizeBaseUrl: deps.normalizeBaseUrl,
    registry: deps.registry,
    exchangeForAgent: exchange,
    storeAgentTokens: deps.agentTokens.store,
    clearAgentTokens: deps.agentTokens.clear,
    listStoredTokenUrls: deps.agentTokens.urls,
    loadStoredTokens: deps.agentTokens.load,
    clearPortalSession: () => undefined,
    discoverAgents: async () => {
      const listing = await list()

      if (!listing) {
        throw cloudLoginRequiredError('Sign in to Nous Portal to reach your machines.')
      }

      return listing.machines
    },
    log,
    nowMs: deps.nowMs
  })

  const write = async (path: string, request: LocalGatewayRequest) => {
    try {
      return await gateway()(path, request)
    } catch (error) {
      if (readStatusCode(error) === 403 && cloudErrorCode(error) === 'insufficient_scope') {
        canCreate = false
      }

      throw error
    }
  }

  const api: CloudMachineApi = {
    eligibility: () => gateway()(`${AGENTS}/eligibility`, { method: 'GET', timeoutMs: 20_000 }),
    create: (body, idempotencyKey) =>
      write(AGENTS, { method: 'POST', body, headers: { 'Idempotency-Key': idempotencyKey }, timeoutMs: CLOUD_CREATE_TIMEOUT_MS }),
    get: machineId => gateway()(`${AGENTS}/${encodeURIComponent(machineId)}`, { method: 'GET', timeoutMs: 20_000 }),
    start: machineId => write(`${AGENTS}/${encodeURIComponent(machineId)}/start`, { method: 'POST', body: {}, timeoutMs: 60_000 })
  }

  return {
    describe,
    list,
    exchange,
    auth,
    api,
    registry: deps.registry,
    /** A live provider account that can mint machine tokens. */
    canMint: () => Boolean(account && canConnect)
  }
}

export type ProviderAccount = ReturnType<typeof createProviderAccount>
