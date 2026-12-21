/**
 * cloud-gateway-machines.ts
 *
 * Hermes Cloud rows the LOCAL gateway saved (V2: the gateway holds every Nous account, its
 * machine listings and the auto-saved rows; Electron only dials them):
 *
 *   - LISTING: `GET /api/cloud/machines` on the local gateway, cached and fetched at most
 *     once per 60 s (a token confirmation that misses the machine may re-list once sooner);
 *     a gateway that answers 404 (an older runtime without the route) is asked again only
 *     once the local gateway is another one (restarted, updated, new endpoint), or every
 *     10 min (a restart Desktop's cached descriptor has not seen yet);
 *   - BEARER: a row with `cloudAccountId` + `cloudMachineId` gets its machine pass from
 *     `POST /api/cloud/agents/{machineId}/token?account=<accountId>`, but only while that
 *     account's listing names the machine at the row's URL (the audience comes from the
 *     portal-backed listing, never from the row or the renderer alone);
 *   - ROSTER: a sleeping or not-running machine is never asked for `/api/profiles` (that
 *     wakes it); its last-known agents are shown instead. A cold-start enumeration that
 *     deferred a row while the listing was still in flight is told when that listing
 *     confirms the machine awake (`onDeferredRosterReady`), so the shown agents recover
 *     without a window focus.
 *
 * No local gateway (a remote-primary desktop that never spawns one): such rows fall back to
 * the system-browser sign-in (cloud-agent-auth.ts) and the roster treats them as
 * connect-on-demand. `createCloudTokenRouter` picks the path per URL for the native-token
 * coordinator (native-token-coordinator-deps.ts).
 */

import { readJsonErrorBody, readStatusCode } from './api-transport'
import { cloudDashboardUrlAllowed } from './cloud-agent-auth'
import {
  cloudAgentAccessLostError,
  cloudDiscoveryUnavailableError,
  cloudExchangeRateLimitedError,
  cloudMachineNotRunningError,
  cloudSignInRequiredError,
  isCloudSignInRequired
} from './cloud-auth-errors'
import { NativeAuthChangedError } from './native-access-token'
import type { NativeTokenSet } from './native-oauth'
import { parseAgentTokenResponse } from './portal-oauth'

export interface LocalGatewayRequest {
  method: string
  body?: unknown
  timeoutMs?: number
}

export type LocalGatewayCall = (path: string, request: LocalGatewayRequest) => Promise<any>

export interface CloudRowIds {
  accountId: string
  machineId: string
  /** The saved row's id: a sign-in refusal names it, as the Webapp relay's does. */
  connectionId?: string
}

export interface GatewayCloudMachinesDeps {
  /** The local gateway's REST, or null when Desktop would have to spawn a backend to ask. */
  localGateway: () => LocalGatewayCall | null
  /** Which local gateway is running (endpoint instance, origin, booted commit), without starting
   *  one; null when unknown. A listing route that answered 404 is asked again once this changes. */
  localGatewayInstance?: () => Promise<null | string>
  /** The local gateway, started if it is not running: only a pass a Cloud row's dial needs asks for
   *  it (a remote-primary desktop whose primary is a gateway-saved Cloud machine); never a listing. */
  startLocalGateway?: () => LocalGatewayCall
  /** The machine-sync ids of the saved cloud row at this URL, or null. */
  rowIdsFor: (baseUrl: string) => CloudRowIds | null
  normalizeBaseUrl: (url: string) => string
  nowMs?: () => number
  log?: (line: string) => void
  /** True unless the user's own open asked (a dial carrying `wake`): boot, polls, reconnect backoff
   *  and REST reads never re-ask a refused login. */
  background?: () => boolean
  /** A roster enumeration deferred a cloud row because its listing had not settled in time, and
   *  that in-flight listing then named the row's machine awake: the renderer must re-enumerate
   *  instead of waiting for a window focus. Never fired from a new listing, so a sleeping machine
   *  is never woken. */
  onDeferredRosterReady?: () => void
}

interface ListedMachine {
  id: string
  dashboardUrl: null | string
  status: string
  isSleeping: boolean | null
}

interface ListedAccount {
  machines: ListedMachine[]
  current: boolean
}

interface Listing {
  /** accountId → machines of its last successful listing; absent = never listed. */
  accounts: Map<string, ListedAccount>
  fetchedAt: number
}

export const LISTING_MAX_AGE_MS = 60_000

/** A gateway that 404'd the listing is asked again this often even when Desktop sees no new instance. */
export const ROUTE_MISSING_RETRY_MS = 10 * 60_000
const CONFIRM_RELIST_MS = 5_000
const ROSTER_LISTING_WAIT_MS = 1_500

function parseMachine(raw: any): ListedMachine | null {
  if (typeof raw?.id !== 'string' || !raw.id || raw.missing === true) {
    return null
  }

  const dashboardUrl =
    typeof raw.dashboardUrl === 'string' && raw.dashboardUrl && cloudDashboardUrlAllowed(raw.dashboardUrl)
      ? raw.dashboardUrl
      : null

  return {
    id: raw.id,
    dashboardUrl,
    status: typeof raw.status === 'string' ? raw.status : '',
    isSleeping: typeof raw.isSleeping === 'boolean' ? raw.isSleeping : null
  }
}

/** The local gateway's token-route refusal codes (it never answers 401): a new Nous sign-in (typed
 *  as the relay's `cloud_signin_required` with the code as its reason), or access lost. */
const SIGN_IN_REFUSALS = new Set([
  'portal_signin_required',
  'exchange_unsupported',
  'insufficient_scope',
  'cloud_scope_required',
  'org_selection_required'
])

const ACCESS_LOST_REFUSALS = new Set(['invalid_grant', 'invalid_target', 'unknown_account'])

/** A token-route failure as the coordinator classifies it: auth rejections clear the bearer and
 *  stop retrying; a 429 stays transient with the gateway's backoff. */
function classifyGatewayMintError(error: unknown, ids: CloudRowIds): unknown {
  const body = readJsonErrorBody(error)
  const detail =
    body?.detail && typeof body.detail === 'object' && !Array.isArray(body.detail)
      ? (body.detail as Record<string, unknown>)
      : body
  const code = typeof detail?.code === 'string' ? detail.code : ''

  if (readStatusCode(error) === 429) {
    return cloudExchangeRateLimitedError(
      typeof detail?.retryAfterSeconds === 'number' ? detail.retryAfterSeconds : 30,
      error
    )
  }

  if (SIGN_IN_REFUSALS.has(code)) {
    const message = typeof detail?.message === 'string' ? detail.message : ''

    return cloudSignInRequiredError(ids.connectionId ?? '', code, message, error)
  }

  return ACCESS_LOST_REFUSALS.has(code) ? cloudAgentAccessLostError(error) : error
}

/** The CloudMachinesSnapshot fields this module reads; an account never listed is left out. */
export function parseListing(body: any, fetchedAt = 0): Listing {
  const accounts = new Map<string, ListedAccount>()

  for (const entry of Array.isArray(body?.accounts) ? body.accounts : []) {
    const id = entry?.account?.id

    if (typeof id === 'string' && id && typeof entry?.listedAt === 'number') {
      const machines = Array.isArray(entry.machines) ? entry.machines : []
      accounts.set(id, {
        machines: machines.map(parseMachine).filter((m: ListedMachine | null): m is ListedMachine => m !== null),
        current: !entry.error && entry.state !== 'error' && entry.state !== 'loading'
      })
    }
  }

  return { accounts, fetchedAt }
}

/** A local gateway descriptor's instance for `localGatewayInstance`: a restart, an update or another
 *  endpoint changes it. */
export function gatewayInstanceKey(
  connection: null | {
    baseUrl?: string
    gatewayEndpoint?: { code_sha?: null | string; instance_id?: string }
  }
): null | string {
  const endpoint = connection?.gatewayEndpoint

  return connection
    ? JSON.stringify([connection.baseUrl ?? '', endpoint?.instance_id ?? '', endpoint?.code_sha ?? ''])
    : null
}

const awake = (machine: ListedMachine) => machine.isSleeping !== true && machine.status === 'RUNNING'

/** Portal lifecycles a dial cannot wake (asleep machines list RUNNING + isSleeping). */
const NOT_STARTABLE = new Set(['ERROR', 'FAILED', 'STOPPED', 'STOPPING'])

export function createGatewayCloudMachines(deps: GatewayCloudMachinesDeps) {
  const now = () => deps.nowMs?.() ?? Date.now()
  let listing: Listing | null = null
  let attemptedAt = -Infinity
  let flight: null | Promise<Listing | null> = null
  /** The gateway instance whose listing route answered 404, and when; null while none has. */
  let routeMissing: null | { at: number; on: null | string } = null
  /** binding (account, machine, row) -> the sign-in refusal its last mint met (cleared by the next good mint). */
  const refusedLogins = new Map<string, unknown>()
  /** Rows whose enumeration deferred them (a cold start's first pull raced the listing, or the
   *  cached one was stale/sleeping). A listing that later names one awake is what tells the
   *  renderer to re-enumerate; rows are read only after a listing already asked for settled. */
  const deferredRosterRows = new Map<string, { accountId: string; machineId: string }>()

  /** Whether a settled listing names this row's machine awake (only a current account confirms). */
  function listedAwake(found: Listing | null, accountId: string, machineId: string): boolean {
    const account = found?.accounts.get(accountId)

    if (!account?.current) {
      return false
    }

    const machine = account.machines.find(m => m.id === machineId)

    return machine !== undefined && awake(machine)
  }

  /** After a listing settles: one notification per settlement that confirms a deferred row awake.
   *  A sleeping row stays deferred (a later listing may find it awake); nothing is re-asked. */
  function announceDeferredAwake(found: Listing) {
    let ready = false

    for (const [row, { accountId, machineId }] of deferredRosterRows) {
      if (listedAwake(found, accountId, machineId)) {
        deferredRosterRows.delete(row)
        ready = true
      }
    }

    if (ready) {
      deps.onDeferredRosterReady?.()
    }
  }

  function relist(call: LocalGatewayCall): Promise<Listing | null> {
    attemptedAt = now()
    // Read before the call: a gateway replaced while the 404 is in flight must not inherit it.
    const askedInstance = deps.localGatewayInstance?.() ?? Promise.resolve(null)
    flight ??= call('/api/cloud/machines', { method: 'GET', timeoutMs: 5_000 })
      .then(body => {
        listing = parseListing(body, now())
        announceDeferredAwake(listing)

        return listing
      })
      .catch(async error => {
        // A missing capability, not a transient failure: retrying cannot make an older runtime grow it.
        if (readStatusCode(error) === 404) {
          routeMissing = { at: now(), on: await askedInstance.catch(() => null) }
          deps.log?.('[cloud] local gateway has no machine listing (an older runtime); not asking it again')

          return listing
        }

        deps.log?.(
          `[cloud] local gateway machine listing failed: ${error instanceof Error ? error.message : String(error)}`
        )

        return listing
      })
      .finally(() => (flight = null))

    return flight
  }

  /** The cached listing, re-listed when older than `maxAgeMs`; null without a gateway. */
  async function currentListing(maxAgeMs = LISTING_MAX_AGE_MS, call = deps.localGateway()): Promise<Listing | null> {
    if (!call) {
      return null
    }

    if (now() - attemptedAt < maxAgeMs) {
      return flight ?? listing
    }

    // Held in a local: overlapping checks await the identity, and another may clear the record meanwhile.
    const missing = routeMissing

    if (missing) {
      const fresh = now() - missing.at < ROUTE_MISSING_RETRY_MS

      if (fresh && ((await deps.localGatewayInstance?.()) ?? null) === missing.on) {
        return listing
      }

      if (routeMissing === missing) {
        routeMissing = null
      }
    }

    return relist(call)
  }

  const sameUrl = (a: null | string, b: string) => a !== null && deps.normalizeBaseUrl(a) === deps.normalizeBaseUrl(b)

  /** undefined = that account has no listing yet; null = listed, but not at this URL. */
  function listedAt(found: Listing | null, ids: CloudRowIds, baseUrl: string): ListedMachine | null | undefined {
    const machines = found?.accounts.get(ids.accountId)?.machines

    return machines && (machines.find(m => m.id === ids.machineId && sameUrl(m.dashboardUrl, baseUrl)) ?? null)
  }

  /** Whether the coordinator should mint this URL's bearer through the local gateway. */
  const routes = (baseUrl: string) =>
    deps.rowIdsFor(baseUrl) !== null && (deps.localGateway() !== null || deps.startLocalGateway !== undefined)

  /** The gateway a pass for a Cloud row asks: the running one, else started for that dial. */
  const dialGateway = () => deps.localGateway() ?? deps.startLocalGateway?.() ?? null

  /** The row's machine as a FRESH listing of its account names it (`POST .../refresh`: the gateway
   *  asks the Portal now). Only a refresh that succeeded with that account current confirms
   *  anything; a failed one, or an account whose discovery errored, is "could not confirm" (the
   *  dial may be retried), never the cached state it would otherwise fall back to. */
  async function confirmedFresh(call: LocalGatewayCall, ids: CloudRowIds, baseUrl: string) {
    await flight

    try {
      const body = await call('/api/cloud/machines/refresh', {
        method: 'POST',
        body: { accountId: ids.accountId },
        timeoutMs: 10_000
      })
      const fresh = parseListing(body, now())

      if (fresh.accounts.get(ids.accountId)?.current) {
        listing = fresh
        attemptedAt = now()

        return listedAt(fresh, ids, baseUrl)
      }
    } catch (error) {
      deps.log?.(`[cloud] machine refresh failed: ${error instanceof Error ? error.message : String(error)}`)
    }

    throw cloudDiscoveryUnavailableError()
  }

  /** The exchange audience: the row's machine id, once its account's listing confirms it. */
  async function confirmedMachineId(baseUrl: string): Promise<null | string> {
    const ids = deps.rowIdsFor(baseUrl)

    if (!ids) {
      return null
    }

    const call = dialGateway()
    let machine = listedAt(await currentListing(LISTING_MAX_AGE_MS, call), ids, baseUrl)

    // Saved from a listing newer than ours (a machine just created): re-list once, sooner.
    if (!machine) {
      machine = listedAt(await currentListing(CONFIRM_RELIST_MS, call), ids, baseUrl)
    }

    // Listed stopped (the user may have started it since): the gateway asks the Portal afresh before
    // the USER is told so; its cached listing could keep saying stopped for a minute. A background
    // dial never asks the Portal for it (it keeps the cached answer).
    if (machine && call && !deps.background?.() && NOT_STARTABLE.has(machine.status.toUpperCase())) {
      machine = await confirmedFresh(call, ids, baseUrl)
    }

    if (machine === undefined) {
      throw cloudDiscoveryUnavailableError()
    }

    if (machine === null) {
      throw cloudAgentAccessLostError()
    }

    // Stopped or failed is not asleep: no dial wakes it, so the user sees why at once.
    if (NOT_STARTABLE.has(machine.status.toUpperCase())) {
      throw cloudMachineNotRunningError(machine.status)
    }

    return machine.id
  }

  const isBindingCurrent = (baseUrl: string, machineId: string) => deps.rowIdsFor(baseUrl)?.machineId === machineId

  /** The machine pass for a confirmed binding (`confirmedMachineId` first). Never logged.
   *  `rejectedToken` (a pass the machine just answered 401 to) is never handed back: the gateway's
   *  pass cache re-mints exactly that one. */
  async function mint(baseUrl: string, machineId: string, rejectedToken?: string): Promise<NativeTokenSet> {
    const ids = deps.rowIdsFor(baseUrl)
    const call = dialGateway()

    if (!ids || ids.machineId !== machineId) {
      throw cloudAgentAccessLostError()
    }

    if (!call) {
      throw cloudDiscoveryUnavailableError()
    }

    // Parked like the Webapp's dial: a login the portal refused is re-asked only by the user's own
    // open (a row click, a manual reconnect, Sign in to Nous then the next click), never by boot,
    // background polls or automatic redials.
    // Keyed by the whole binding: the same machine reassigned to another account or row is a new ask.
    const binding = JSON.stringify([ids.accountId, machineId, ids.connectionId ?? ''])
    const parked = refusedLogins.get(binding)

    if (parked && deps.background?.()) {
      throw parked
    }

    const path = `/api/cloud/agents/${encodeURIComponent(machineId)}/token?account=${encodeURIComponent(ids.accountId)}`
    let body: any

    try {
      body = await call(path, { method: 'POST', body: rejectedToken ? { rejectedToken } : {}, timeoutMs: 20_000 })
    } catch (error) {
      const classified = classifyGatewayMintError(error, ids)

      if (isCloudSignInRequired(classified)) {
        refusedLogins.set(binding, classified)
      }

      throw classified
    }

    refusedLogins.delete(binding)

    const current = deps.rowIdsFor(baseUrl)

    if (current?.accountId !== ids.accountId || current.machineId !== machineId) {
      throw new NativeAuthChangedError()
    }

    return {
      ...parseAgentTokenResponse(body, machineId, Math.floor(now() / 1_000)),
      machinePassSource: { accountId: ids.accountId, machineId }
    }
  }

  /** Whether the roster must not call `/api/profiles` on this cloud row right now. */
  async function shouldDeferRoster(connection: { cloudAccountId?: string; cloudMachineId?: string }): Promise<boolean> {
    const accountId = connection.cloudAccountId
    const machineId = connection.cloudMachineId

    if (!accountId || !machineId) {
      return false
    }

    const slowListing = Promise.withResolvers<null>()
    const timer = setTimeout(() => slowListing.resolve(null), ROSTER_LISTING_WAIT_MS)

    // A listing still in flight past the timeout defers this row, but settles soon after: the
    // record below turns that settle into the re-enumeration notification.
    const waited = await Promise.race([currentListing(), slowListing.promise])

    clearTimeout(timer)

    const active = waited ?? listing
    const row = `${accountId}\0${machineId}`

    if (active && now() - active.fetchedAt < LISTING_MAX_AGE_MS && listedAwake(active, accountId, machineId)) {
      deferredRosterRows.delete(row)

      return false
    }

    deferredRosterRows.set(row, { accountId, machineId })

    return true
  }

  /** A Nous sign-in succeeded: every parked refusal is stale (the next ask, background too, may mint). */
  const forgetRefusedLogins = () => refusedLogins.clear()

  return { routes, confirmedMachineId, isBindingCurrent, mint, shouldDeferRoster, forgetRefusedLogins }
}

export type GatewayCloudMachines = ReturnType<typeof createGatewayCloudMachines>

/** The per-URL cloud strategy the native-token coordinator consults. */
export interface CloudTokenRoute {
  isCloudAgentUrl: (baseUrl: string) => boolean
  confirmedCloudAgentId: (baseUrl: string) => Promise<null | string>
  isCloudBindingCurrent: (baseUrl: string, agentId: string) => boolean
  /** `rejectedToken`: the bearer the gateway just refused (a forced re-exchange), never returned. */
  exchangeForAgent: (agentId: string, baseUrl: string, rejectedToken?: string) => Promise<NativeTokenSet>
  hasLivePortalSession: (baseUrl: string) => boolean
}

/** Gateway-saved rows mint through the local gateway; everything else through `portal`. */
export function createCloudTokenRouter(gateway: GatewayCloudMachines, portal: CloudTokenRoute): CloudTokenRoute {
  const viaGateway: CloudTokenRoute = {
    isCloudAgentUrl: () => true,
    confirmedCloudAgentId: gateway.confirmedMachineId,
    isCloudBindingCurrent: gateway.isBindingCurrent,
    exchangeForAgent: (agentId, baseUrl, rejectedToken) => gateway.mint(baseUrl, agentId, rejectedToken),
    hasLivePortalSession: () => true
  }

  const via = (baseUrl: string) => (gateway.routes(baseUrl) ? viaGateway : portal)

  return {
    isCloudAgentUrl: baseUrl => via(baseUrl).isCloudAgentUrl(baseUrl),
    confirmedCloudAgentId: baseUrl => via(baseUrl).confirmedCloudAgentId(baseUrl),
    isCloudBindingCurrent: (baseUrl, agentId) => via(baseUrl).isCloudBindingCurrent(baseUrl, agentId),
    exchangeForAgent: (agentId, baseUrl, rejectedToken) =>
      via(baseUrl).exchangeForAgent(agentId, baseUrl, rejectedToken),
    hasLivePortalSession: baseUrl => via(baseUrl).hasLivePortalSession(baseUrl)
  }
}
