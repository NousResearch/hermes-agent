import {
  type ConnectionState,
  decideLivenessForceClose,
  type GatewayEvent,
  isGatewayReauthRequired,
  LIVENESS_REPROBE_DELAY_MS,
  probeGatewayLiveness,
  reconnectBackoffDelayMs,
  registryBackendScopeKey,
  type ServerRequest
} from '@hermes/shared'
import { batch } from 'nanostores'

import { canonicalOwnerProfile } from '@/api/canonical-protocol'
import { type GatewayDialTarget, setConnectionAnswering } from '@/api/client'
import { stopPin, USER_STOP } from '@/api/pending-stops'
import type { HermesConnection } from '@/global'
import { HermesGateway } from '@/hermes'
import { translateNow } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { errorKind, traceIdentityChange } from '@/lib/identity-trace'
import { isPermanentLocalGatewayEnsureError } from '@/lib/local-gateway-ensure-failure'
import { RECONNECT_ATTEMPT_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import { cloudDialFailure } from '@/store/cloud-dial-failure'
import { assertCloudMachineAwake, cloudMachineAsleep } from '@/store/cloud-machine-sleep'
import { reportConnectionSocket, retireConnectionSocket } from '@/store/connection-sockets'
import { recordSecondaryWire } from '@/store/connection-wire'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { publishActiveConnection, publishRider, republishPrimaryConnection } from '@/store/gateway-active-connection'
import {
  armStallReviveTimer,
  backgroundDialCoolingDown,
  clearStallReviveTimer,
  connectionDialCoolingDown,
  forgetStallParks,
  isMissingConnectionError,
  isMissingProfileError,
  isStalledDialError,
  noteFastDialFailure,
  notePersonDialStarted,
  noteSecondaryCloudOutcome,
  parkStalledSecondary,
  permanentDialLoss,
  type PersonRevival,
  recordDialFailure,
  recordSecondaryDisconnect,
  resetDialBudget,
  restoreUnattemptedRevival,
  reviveDueStallPark,
  revivePersonRequest,
  reviveStallParkNow,
  SECONDARY_STALLED_DIAL_BUDGET
} from '@/store/gateway-dial-failures'
import { isKeptRoute } from '@/store/gateway-kept-routes'
import { $primaryGatewayRoute, notePrimaryGatewaySwap } from '@/store/gateway-primary-route'
import type { RegistryConfig } from '@/store/gateway-registry-config'
import { gatewayState } from '@/store/gateway-registry-state'
import { publishRequestConnection } from '@/store/gateway-request-scope'
import {
  forgetPrimaryRiders,
  isPrimaryRegistryRoute,
  isPrimaryRider,
  notePrimaryRider,
  pinStopBeforeLookup,
  primaryBackendRoute,
  primaryIdentity,
  ridesPrimaryBackend,
  sharedPrimaryConnection,
  sharedPrimaryRoute
} from '@/store/gateway-shared-route'
import {
  ACTIVATION_LEASE_MS,
  ACTIVE_GATEWAY_OPEN_WAIT_MS,
  clearSecondaryLivenessReprobe,
  clearTimer,
  dialRoute,
  getFocusedRuntimeId,
  isLegacySecondary,
  isOpen,
  joinedDialOpened,
  mintSecondaryWsUrl,
  normKey,
  parksUntilOpen,
  parksUntilSignIn,
  routeOpened,
  type Secondary, secondaryDialTarget,
  wakingDial
} from '@/store/gateway-socket-entry'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'
import {
  cancelTurnLeaseRelease,
  hasTurnLeaseForScope,
  releaseTurnLeasesForScope,
  retainGatewayForSessionTurnNow,
  turnLeaseKey
} from '@/store/gateway-turn-leases'
import { notifyError, RECOVERY_ACTIONS } from '@/store/notifications'
import { markNativeNotifyBaseline } from '@/store/notify-baseline'
import { refreshServedAgent } from '@/store/served-agent-refresh'
import { setGatewayState } from '@/store/session'
import { stampSecondaryProfileOwner } from '@/store/session-event-provenance'
export { useGatewayActivationEpoch } from '@/store/gateway-activation-epoch'

// ── Multi-profile gateway routing ──────────────────────────────────────────
// Concurrent sessions across profiles need concurrent sockets: the renderer's
// event handler is already session-keyed, so the only thing stopping two
// profiles streaming at once was the single swapping socket. We keep that one
// socket as the PRIMARY (window) backend — owned by use-gateway-boot, with all
// its boot-progress / sleep-wake machinery — and add one persistent SECONDARY
// socket per *other* profile that has live work. Every socket feeds the same
// handleGatewayEvent, so background sessions keep painting. Single-profile users
// only ever have the primary, so their path is byte-for-byte unchanged.

// Dial intent callers attach to a user-initiated open. The canonical
// `hermes gateway ensure` path has no local slot pool, so the hint changes
// nothing about the dial itself; it survives as the option shape the SDK,
// Settings scopes and session creation pass so an explicit user gesture stays
// distinguishable from ambient hydration at the call site.
export type SpawnPriority = 'foreground' | 'background'

export interface GatewayRequestOptions {
  onServed?: (gateway: HermesGateway) => void
  spawnPriority?: SpawnPriority
}

// ── Secondary (pool) backends ──────────────────────────────────────────────
// All mutable singletons live in one HMR-stable container (gateway-registry-state.ts).
const g = gatewayState()

// Dev HMR can hand a newer module an older state-container shape. Keep the
// generation ledger lazy so an already-open socket still survives the update.
const openedSecondaryScopes = (): Set<string> => (g.openedSecondaryScopes ??= new Set<string>())
// Dev-HMR states predate this field, so read it through the same lazy accessor pattern.
const reactivatingScopes = (): Set<string> => (g.reactivatingScopes ??= new Set<string>())

// Re-exported as a stable binding: the atom instance lives in `g`, so every hot
// reload of this module hands back the SAME atom subscribers are already wired
// to. (A fresh `atom()` per reload would orphan existing subscriptions.)
export const $gateway = g.$gateway

// The profile the ACTIVE gateway is actually routed to. Registry-owned: the
// only writer is applyActive(), which sets it in the same synchronous step
// that selects the socket — so a consumer that reads this and then calls
// activeGateway() always gets a matching (profile, socket) pair. Renderer
// surfaces (store/profile.ts's $activeGatewayProfile) mirror this atom
// instead of writing their own copy.
export const $activeGatewayRoute = g.$activeProfile

/** Bare profile name the active gateway serves (never a composite scope). */
export function activeGatewayProfileKey(): string {
  return g.$activeProfile.get()
}

/** Never dials or asks main: the socket a request for (connectionId, profile) would ride (`primary:<profile>` for the
 *  window primary and profiles known to share its backend, else the pooled scope), and that socket only while open. */
export function gatewayRouteState(
  connectionId: null | string,
  profile: string
): { gateway: HermesGateway | null; key: string; open: boolean } {
  const key = normKey(profile)
  const scope = registryBackendScopeKey(connectionId, key)
  const onPrimary = key === g.primaryProfile && (scope === key || isPrimaryRegistryRoute(connectionId, key))
  const primary = onPrimary || isPrimaryRider(scope)
  const gateway = primary ? g.primaryGateway : (g.secondaries.get(scope)?.gateway ?? null)

  return { gateway: isOpen(gateway) ? gateway : null, key: primary ? `primary:${key}` : scope, open: isOpen(gateway) }
}

export function configureGatewayRegistry(cfg: RegistryConfig): void {
  g.config = cfg
}

/**
 * Feed a synthetic event through the exact same fan-out a real socket frame
 * takes (`config.onEvent` → the desktop's `handleGatewayEvent`). Used by
 * dev-only tooling to exercise the real event branches (e.g. the credit-notice
 * demo) without a backend that can produce the event on demand. No-op until a
 * registry is configured.
 */
export function emitLocalGatewayEvent(event: GatewayEvent): void {
  g.config?.onEvent(event)
}

/** A server→client request tagged with the registry source it arrived from (like `GatewayEvent.profile`). */
export interface ScopedServerRequest extends ServerRequest {
  connectionId?: string
  profile: string
}

/**
 * Route a server→client request into the registry handler with its source tags.
 * Fail fast, never swallow: the backend blocks on this answer (clarify waits
 * its full 3600s deadline). Without a registry there is nobody to answer —
 * returning `false` lets the channel answer -32601 immediately instead of
 * stalling the turn (it also fires the client's `onUnhandledRequest` sink).
 */
function dispatchServerRequest(request: ServerRequest, profile: string, connectionId: null | string): boolean {
  if (!g.config?.onServerRequest) {
    return false
  }

  g.config.onServerRequest({
    ...request,
    ...(connectionId ? { connectionId } : {}),
    profile: canonicalOwnerProfile(request) ?? profile
  })

  return true
}

/** Hand a primary-socket server request to the registry, tagged with that socket's own connection. */
export const dispatchPrimaryServerRequest = (request: ServerRequest, profile: string): boolean =>
  dispatchServerRequest(request, profile, primaryConnectionId())

/** Registry source currently served by the window primary socket, when known. */
function primaryConnectionId(): null | string {
  return $primaryGatewayRoute.get().connectionId
}

export function setPrimaryGateway(gateway: HermesGateway | null, profile = 'default'): void {
  const next = normKey(profile)
  notePrimaryGatewaySwap(g.primaryGateway !== gateway, g.primaryProfile !== next)

  // Route identity is exact-scope, never bare-name (#93892 follow-up): when
  // the active route IS the primary and the primary re-homes to another
  // profile, the active key must follow it. Leaving the old bare profile name
  // behind lets a later same-named LOCAL secondary inherit the active-route
  // spare in pruneSecondaryGateways — a remote tile keep-set of composite
  // scopes then appears to "pin" that unrelated local socket forever.
  if (g.activeKey === g.primaryProfile) {
    g.activeKey = next
  }

  g.primaryGateway = gateway
  g.primaryProfile = next

  if (g.activeKey === g.primaryProfile) {
    publishRequestConnection(primaryConnectionId(), g.primaryProfile)
  }
}

export function setPrimaryGatewayConnectionId(
  connectionId: null | string | undefined,
  mode: 'local' | 'remote' | null | undefined = undefined,
  profile?: string
): void {
  // Every caller publishes the window's OWN primary socket (boot, reconnect,
  // connection apply, HMR survivor), so record it even while a secondary is
  // foregrounded. Refusing it there left the primary route naming the
  // machine the primary socket had just left, and owner routing then sent
  // that machine's requests to the other one. What belongs to the active
  // scope is the AMBIENT request connection (#95628), which moves only while
  // the primary is in front.
  const id = (connectionId ?? '').trim() || null
  const primaryMode = mode === 'local' || mode === 'remote' ? mode : null
  $primaryGatewayRoute.set({ connectionId: id, mode: primaryMode })

  // A re-home names the profile the primary will serve on its new machine;
  // pairing the new connection with the OLD machine's primary profile let a
  // scope listener (the version poller) ask that machine for a profile it
  // does not have while the ticket/connect was in flight.
  if (g.activeKey === g.primaryProfile) {
    publishRequestConnection(id, profile ? normKey(profile) : g.primaryProfile)
  }
}

/**
 * Mode of the socket this window already dialed for `(connectionId, profile)`,
 * following gatewayForProfile's precedence: the primary socket when it serves
 * that profile, else a secondary's own descriptor. Null until one is dialed.
 */
export function dialedGatewayModeFor(connectionId: null | string, profile: string): 'local' | 'remote' | null {
  const id = String(connectionId ?? '').trim() || null
  const key = normKey(profile)

  const primary = $primaryGatewayRoute.get()

  if (key === g.primaryProfile && (!id || id === primary.connectionId) && primary.mode) {
    return primary.mode
  }

  const mode = g.secondaries.get(registryBackendScopeKey(id, key))?.connection?.mode

  return mode === 'local' || mode === 'remote' ? mode : null
}

/** Publish the registry source owned by the window primary socket: the connection it now dials for. */
export function setPrimaryGatewayConnection(connection: GatewayDialTarget | null, profile?: string): void {
  g.primaryDialTarget = connection
  setPrimaryGatewayConnectionId(connection?.connectionId, connection?.mode, profile)
}

function traceAgentRoute(scope: string, via: string): void {
  traceIdentityChange('gateway-route', scope, `via=${via} primary=${primaryConnectionId() ?? '-'}/${g.primaryProfile}`)
}

async function requestOnPrimaryGateway<T>(
  method: string,
  params: Record<string, unknown>,
  timeoutMs?: number,
  signal?: AbortSignal
): Promise<{ gateway: HermesGateway; result: T }> {
  const gateway = g.primaryGateway

  if (!gateway || !isOpen(gateway)) {
    throw new Error('Hermes gateway unavailable')
  }

  const result = await (timeoutMs === undefined && signal === undefined
    ? gateway.request<T>(method, params)
    : gateway.request<T>(method, params, timeoutMs, signal))
  return { gateway, result }
}

export function isActivePrimary(): boolean {
  return g.activeKey === g.primaryProfile
}

/** The profile this window's primary socket serves (its own record, not main's). */
export function primaryGatewayProfile(): string {
  return g.primaryProfile
}

/** Changes on every active route selection, including same-profile source swaps. */
export function gatewayActivationEpoch(): number {
  return Number.isFinite($gatewayActivationEpoch.get()) ? $gatewayActivationEpoch.get() : 0
}

export function activeGateway(): HermesGateway | null {
  if (g.activeKey === g.primaryProfile) {
    return g.primaryGateway
  }

  // A named scope resolves to ITS socket or nothing. Falling back to the
  // primary here would silently route calls (sends, session ops, roster
  // requests) to the WRONG backend whenever the scope's entry is gone —
  // teardown sites keep the invariant "activeKey always resolves" by
  // re-pointing the active key at the primary when they evict it.
  return g.secondaries.get(g.activeKey)?.gateway ?? null
}

/** Passive ordering barrier for a runtime's transcript reads. Inspect only
 * existing sockets: waiting must never dial, activate, or retain a backend.
 * Each client names its own replaying runtime IDs; no ambient route is used
 * to decide which session's events are safe to paint over. A pruned
 * secondary keeps its closed socket's watermarks but will never reopen to
 * replay them, so it must not veto reads forever. */
export function pendingSessionReplay(runtimeId: string): Promise<boolean> | undefined {
  const reconnectable = [...g.secondaries.values()].filter(entry => entry.wantOpen)
  const clients = new Set([g.primaryGateway, ...reconnectable.map(entry => entry.gateway)])

  // A closed socket's false means only that IT cannot replay yet. When another
  // open socket already serves this runtime, that socket orders the read.
  const servedOpen = [...clients].some(client => isOpen(client) && client?.getSeqWatermarks?.()[runtimeId] != null)

  const pending = [...clients].flatMap(client => {
    if (servedOpen && !isOpen(client)) {
      return []
    }

    // A dev-HMR survivor can predate the barrier method.
    const barrier = client?.sessionReplayBarrier?.(runtimeId)

    return barrier ? [barrier] : []
  })

  return pending.length ? Promise.all(pending).then(results => results.every(Boolean)) : undefined
}

/**
 * The registry connection serving the gateway the user is currently looking
 * at. A registry-backed primary takes its identity from the published primary
 * connection, falling back to Electron's active descriptor until that is set;
 * a true legacy primary (no resolved connectionId) and profile-keyed local
 * secondaries remain null. Event consumers pair this with the event's own
 * `connectionId` tag so "from the active profile" really means "from the active SOURCE":
 * two connected gateways can both expose a 'default' profile, and a bare
 * profile comparison attributed gateway B's 'default' activity to gateway A.
 */
export function activeGatewayConnectionId(): null | string {
  if (g.activeKey === g.primaryProfile) {
    return primaryConnectionId() ?? (g.config?.activeConnectionId?.()?.trim() || null)
  }

  return g.secondaries.get(g.activeKey)?.connectionId ?? null
}

function activeRouteProfile(): string {
  return g.activeKey === g.primaryProfile
    ? g.primaryProfile
    : (g.secondaries.get(g.activeKey)?.profile ?? g.primaryProfile)
}

/** The (connection, bare profile) the active socket serves, read from the
 *  registry itself. A $gateway listener can run before applyActive publishes
 *  the route's profile ($activeGatewayRoute), so pairing activeGatewayConnectionId()
 *  with that atom there named the new gateway with the OLD route's profile. */
export function activeGatewayRoute(): { connectionId: null | string; profile: string } {
  return { connectionId: activeGatewayConnectionId(), profile: activeRouteProfile() }
}

// Mirror a backend's connection state into the composer state only for the backend the user is
// looking at, so a background reconnect never flips the foreground enabled/disabled state.
function reportGatewayState(profile: string, state: ConnectionState): void {
  noteGatewaySocketState()

  // Any socket opening replays parked prompts; hold OS notifications so a
  // launch/reconnect doesn't alert about state that already existed.
  if (state === 'open') {
    markNativeNotifyBaseline()
  }

  if (normKey(profile) === g.activeKey) {
    setGatewayState(state)
  }
}

export function reportPrimaryGatewayState(state: ConnectionState): void {
  reportGatewayState(g.primaryProfile, state)
}

function setActive(profile: string): void {
  const activationEpoch = beginGatewayActivation()
  applyActive(profile, activationEpoch)
}

function beginGatewayActivation(): number {
  $gatewayActivationEpoch.set(gatewayActivationEpoch() + 1)

  return $gatewayActivationEpoch.get()
}

// `shownProfile`: the profile the window keeps showing while the route is the
// shared primary socket (the mirror would otherwise publish the primary's).
// Requests name it too, so pages and session lists keep asking for it.
function applyActive(profile: string, activationEpoch: number, shownProfile?: string, registryOwner?: string): boolean {
  if (gatewayActivationEpoch() !== activationEpoch) {
    return false
  }

  g.activeKey = normKey(profile)

  // Publish the BARE profile this route serves, in the same synchronous step
  // as the socket selection. activeKey may be a composite registry scope
  // (connectionId::profile); consumers route RPCs by profile, so resolve it
  // through the secondary's own record. This atom is the single source of
  // truth for "which profile is the active gateway on" — every eviction /
  // fallback path funnels through applyActive, so the published profile can
  // never linger on a backend that is no longer selected (#89206).
  const routeProfile = activeRouteProfile()
  const shown = shownProfile ?? routeProfile

  // One notification frame for the whole route: a $gateway listener (the
  // display-toggle auto-push) notified before the profile half was published
  // read the NEW socket's connection with the OLD route's profile and wrote
  // config to a profile the user never switched to.
  batch(() => {
    const gateway = activeGateway()
    g.$gateway.set(gateway)
    setGatewayState(gateway?.connectionState ?? 'closed')
    // The registry connection (null: local pool) moves with the profile it serves.
    publishRequestConnection(activeGatewayConnectionId(), shown)
    g.$activeProfile.set(routeProfile)
    g.config?.onActiveRouteChanged?.(shown)

    if (g.activeKey === g.primaryProfile && shown === g.primaryProfile) {
      republishPrimaryConnection(registryOwner, shown)
    }
  })

  traceIdentityChange(
    'gateway-route',
    'active',
    `key=${g.activeKey} via=${g.activeKey === g.primaryProfile ? 'primary' : 'secondary'} conn=${activeGatewayConnectionId() ?? '-'} profile=${routeProfile}${shown === routeProfile ? '' : ` shown=${shown}`}`
  )

  return true
}

// Route `shownProfile` onto the shared primary socket: the window shows it,
// with its own descriptor, in the frame that selects the socket, as a dedicated
// secondary does. Publishing the primary's profile first moved every
// profile-scoped surface (locale reload, status, config, sidebar) to the
// primary and back on each open of a chat that rides it. Both doors use it.
function activateSharedPrimary(
  activationEpoch: number,
  shownProfile: string,
  connection: HermesConnection | null
): boolean {
  let activated = false

  batch(() => {
    activated = applyActive(g.primaryProfile, activationEpoch, normKey(shownProfile))

    if (activated) {
      publishRider(connection)
    }
  })

  return activated
}

async function openSecondary(entry: Secondary, wake = false): Promise<void> {
  const desktop = window.hermesDesktop

  const reauthError = g.reauthFailures.get(entry.scope)?.error

  if (reauthError) {
    throw reauthError
  }

  if (!desktop) {
    return
  }

  if (entry.connectPromise) {
    if (await joinedDialOpened(entry, wake)) {
      return
    }

    return openSecondary(entry, wake)
  }

  const dial = (async () => {
    // A secondary can be reopened directly by the next routed user action, without passing through
    // reconnectSecondary(). Its previous backend may have been respawned, so every stored→runtime
    // binding for this exact scope is process-local stale state. Invalidate BEFORE connect publishes
    // `open`: otherwise an eager route effect / submit can send the old runtime id in the narrow
    // window between the new socket opening and post-connect cleanup.
    //
    // Dynamic import keeps the existing session-states → gateway module cycle
    // open. Awaiting it is intentional: correctness at the generation boundary
    // outranks the single local-module microtask this adds to a reconnect.
    const openedScopes = openedSecondaryScopes()
    const reopening = entry.lastOpenedAt > 0 || entry.connection !== null || openedScopes.has(entry.scope)
    let reconcileBusyAfterOpen: null | (() => void) = null

    if (reopening) {
      try {
        const { reconcileBusyStatesOnReconnect, resetRouteOwnedTileRuntimeBindings, resetTileRuntimeBindings } =
          await import('@/store/session-states')

        const scope = { connectionId: entry.connectionId || 'local', profile: entry.profile }

        // Only the window's ambient gateway carries un-owned tiles and the main
        // thread. A background route (e.g. a relay request lease that disposed
        // its socket after the last tick) can only have minted runtimes for
        // tiles that name it as their owner route.
        if (g.activeKey === entry.scope) {
          resetTileRuntimeBindings(scope)
        } else {
          resetRouteOwnedTileRuntimeBindings(scope)
        }

        reconcileBusyAfterOpen = () => reconcileBusyStatesOnReconnect(entry.scope)
      } catch {
        // Best effort for partial test/HMR graphs. Production always loads the
        // real store; a failed import must not make the transport unrecoverable.
      }
    }

    // Registry-scoped entries dial through getConnectionFor when the bridge has it. Local/legacy
    // entries retain the existing getConnection path. Both are IPC round-trips into the main process
    // with no timeout of their own (#93454): a wedged main-process round-trip otherwise hangs this
    // await forever, latching entry.connectPromise so every routed action against this secondary
    // (SSH terminal, messaging DELETE, session send, …) never settles either. Bound the same way
    // use-gateway-boot.ts bounds the primary's equivalent awaits.
    //
    // Registry routes (including pooled conn:local entries) get the source-switch
    // budget for bring-up. Legacy pooled profiles keep the reconnect-class budget.
    const conn =
      entry.connectionId && desktop.getConnectionFor
        ? await withTimeout(
            dialRoute(desktop.getConnectionFor, entry, wake),
            SOURCE_SWITCH_DIAL_TIMEOUT_MS,
            `Timed out connecting to profile "${entry.profile}"`
          )
        : await withTimeout(
            desktop.getConnection(entry.profile),
            RECONNECT_ATTEMPT_TIMEOUT_MS,
            `Timed out connecting to profile "${entry.profile}"`
          )

    entry.connection = conn

    const wsDeps =
      entry.connectionId && desktop.getGatewayWsUrlFor
        ? {
            getGatewayWsUrl: () =>
              desktop.getGatewayWsUrlFor!({ connectionId: entry.connectionId, profile: entry.profile, wake })
          }
        : entry.connectionId
          ? {}
          : desktop

    const wsUrl = await mintSecondaryWsUrl(entry, wake, wsDeps, conn)

    try {
      entry.unansweredRequest = false
      await entry.gateway.connect(wsUrl)
    } catch (error) {
      // Log the dial target for support, but RETHROW THE ORIGINAL ERROR —
      // reconnectSecondary classifies failures by message ("No connection
      // with id", "no longer exists") to fail-stop permanent conditions, and
      // wrapping here would break that. Callers decide surfacing (#81094).
      console.error('[gateway] dial failed for', `scope="${entry.scope}"`, `profile="${entry.profile}":`, error)
      throw error
    }

    entry.lastOpenedAt = Date.now()
    // A fresh socket owes nothing to a previous socket's missed pings.
    entry.livenessProbeFailures = 0
    clearSecondaryLivenessReprobe(entry)
    openedScopes.add(entry.scope)
    routeOpened(entry)

    try {
      reconcileBusyAfterOpen?.()
    } catch {
      // The socket is already open. A best-effort UI-state reconcile must not
      // turn that successful transport recovery into a reported dial failure.
    }

    if (!entry.wantOpen) {
      entry.gateway.close('dial finished after the route was disposed')

      return
    }

    if (g.activeKey === entry.scope) {
      publishActiveConnection(conn)
    }
  })()
  const pending = wakingDial(entry, wake, dial)

  entry.connectPromise = pending
  entry.connectWakes = wake

  try {
    await pending
    noteSecondaryCloudOutcome(entry, null)
  } catch (error) {
    if (parksUntilSignIn(error) && g.secondaries.get(entry.scope) === entry) {
      g.reauthFailures.set(entry.scope, { connectionId: entry.connectionId, error })
      entry.wantOpen = false
      clearTimer(entry)
    }

    // Parked here, where every dial lands, so not even the first scheduled redial runs; so is a
    // Cloud machine's real failure (stopped), recorded for every surface to read.
    if (noteSecondaryCloudOutcome(entry, error) || parksUntilOpen(error)) {
      entry.wantOpen = false
      clearTimer(entry)
    }

    throw error
  } finally {
    if (entry.connectPromise === pending) {
      entry.connectPromise = null
    }
  }
}

/**
 * True only for a clicked Stop: `session.interrupt` whose USER_STOP marker is `true` (what the Stop
 * button and a tile's Stop set; see stop-turn.ts) or the pin object the routing layer swaps in for it
 * before this point (pinStopBeforeLookup, gateway-shared-route.ts, which runs first on this path). A
 * missing marker, `false`, a string or any other value is not a person. The method name alone proves
 * nothing: a bot round's or a session removal's interrupt carries no marker. This is a guard against
 * mistakes and loops, not a trust boundary: any code in the renderer can set the marker. A prompt is
 * revived only by its own lease retain (retainGatewayForAgent with userTurn). Steer and redirect carry
 * no person marker in this build, so they meet the park like any request.
 */
function isPersonRequest(method: string, params: Record<string, unknown>): boolean {
  return (
    method === 'session.interrupt' &&
    ((params as Record<PropertyKey, unknown>)[USER_STOP] === true || stopPin(params) !== null)
  )
}

/** Returns what a person's request revived of a parked scope (its one dial must be counted by the caller), or null. */
function rearmSecondary(
  entry: Secondary,
  priority: SpawnPriority = 'foreground',
  personRequest = false
): null | PersonRevival {
  const reauthError = g.reauthFailures.get(entry.scope)?.error

  if (priority !== 'foreground') {
    if (reauthError) {
      throw reauthError
    }

    // A person's marked Stop, steer or redirect, or a prompt's lease retain, revives a parked scope for
    // ONE dial, at most once per PERSON_REVIVE_MIN_INTERVAL_MS, instead of waiting out the park. Polls
    // and unmarked requests still meet the park, and a scope parked for a refusal stays parked.
    if (!entry.wantOpen) {
      const revival = personRequest ? revivePersonRequest(entry) : null

      if (revival) {
        return revival
      }

      throw new Error(`Backend for "${entry.profile}" is parked; open it to retry.`)
    }

    return null
  }

  // Polling must not lift parking or refill the retry budget.
  g.reauthFailures.delete(entry.scope)
  g.dialFailures.delete(entry.scope)

  resetDialBudget(entry, true)

  return null
}

/** Dial a request's secondary if it is down. Both request paths (a plain profile via
 *  gatewayForProfile, a registry route via requestGatewayForAgent) used to dial straight past
 *  the reconnect ladder, and openSecondary only coalesces CONCURRENT dials, so a poller against
 *  a scope whose socket accepts and then dies redialed once per tick (session.control.read on a
 *  cross-profile session, #121865). After a failure, background callers fail fast and leave
 *  redialing to scheduleReconnect; a user action (foreground) still dials at once. */
async function openSecondaryForRequest(
  entry: Secondary,
  spawnPriority: SpawnPriority,
  onDialStarted?: () => void
): Promise<void> {
  if (isOpen(entry.gateway)) {
    return
  }

  assertCloudMachineAwake(entry.connectionId, spawnPriority === 'foreground' || g.activeKey === entry.scope)

  if (spawnPriority !== 'foreground' && (backgroundDialCoolingDown(entry.scope) || connectionDialCoolingDown(entry))) {
    scheduleReconnect(entry)
    throw new Error(`Backend for "${entry.profile}" is reconnecting; retry after it settles.`)
  }

  try {
    onDialStarted?.()
    await openSecondary(entry, spawnPriority === 'foreground')
  } catch (error) {
    recordDialFailure(entry, error)
    throw error
  }
}

function scheduleReconnect(entry: Secondary): void {
  if (entry.gateway.signedOut || entry.reconnecting || entry.reconnectTimer !== null || !entry.wantOpen) {
    return
  }

  // Full-jitter exponential backoff — same shape (and same reason: avoid a
  // reconnect storm against a restarting gateway) as the primary's.
  const delay = reconnectBackoffDelayMs(entry.reconnectAttempt)
  entry.reconnectAttempt += 1
  entry.reconnectTimer = setTimeout(() => {
    entry.reconnectTimer = null
    void reconnectSecondary(entry)
  }, delay)
}

/** *wake*: the user's Reconnect, which joins (and redoes with wake) a ladder dial in flight; the ladder never wakes. */
async function reconnectSecondary(entry: Secondary, wake = false): Promise<void> {
  if (
    ((entry.gateway.signedOut || entry.reconnecting) && !wake) ||
    !entry.wantOpen ||
    isOpen(entry.gateway) ||
    (g.activeKey !== entry.scope && cloudMachineAsleep(entry.connectionId))
  ) {
    return
  }

  // A sibling profile scope of this connection just failed: its gateway is the one this dial would
  // reach (and mint a ws-ticket from). Wait out that window on this ladder's next rung.
  if (connectionDialCoolingDown(entry)) {
    scheduleReconnect(entry)

    return
  }

  entry.reconnecting = true

  try {
    await openSecondary(entry, wake)
  } catch (error) {
    // Failed retries restart cooldown so pollers cannot slip between ladder attempts.
    recordDialFailure(entry, error)

    if (isGatewayReauthRequired(error)) {
      notifyError(error, translateNow('boot.errors.gatewaySignInRequired'), { action: RECOVERY_ACTIONS.openGateways() })

      return
    }

    // Fail-stop: a permanent loss (permanentDialLoss) evicts the entry instead of an infinite retry loop.
    const lost = permanentDialLoss(entry, error)

    if (lost) {
      entry.reconnecting = false
      disposeSecondary(entry, lost)

      if (g.secondaries.get(entry.scope) === entry) {
        g.secondaries.delete(entry.scope)
      }

      restoreActiveToPrimaryIfEvicted()

      return
    }

    // Permanent refusals stay parked until an explicit open, recovery signal or connection edit.
    if (isPermanentLocalGatewayEnsureError(error)) {
      console.warn('[gateway] parking scope="%s": local gateway ensure refused permanently', entry.scope, error)
      resetDialBudget(entry, false)
    } else if (isStalledDialError(error)) {
      // Fast failures between stalls must not refill the budget.
      entry.stalledDials += 1

      if (entry.stalledDials >= SECONDARY_STALLED_DIAL_BUDGET) {
        console.warn(
          `[gateway] parking scope="${entry.scope}" after ${entry.stalledDials} stalled dials; the keeper retries it slowly`
        )
        parkStalledSecondary(entry)
        armLeasedReviveTimer(entry)
      }
    } else if (!wake && noteFastDialFailure(entry)) {
      // A fast failure of an automatic redial of a kept route (the user's Reconnect is `wake`) used
      // the budget up. The keeper revives the route; a running turn's lease revives it too.
      armLeasedReviveTimer(entry)
    }
    // Still wantOpen → fall through to the backoff below.
  } finally {
    entry.reconnecting = false

    if (entry.wantOpen && !isOpen(entry.gateway)) {
      scheduleReconnect(entry)
    }
  }
}

/**
 * The dial a person's request made after reviving a parked scope failed: count it, so the scope parks
 * again and a loop of failing requests cannot dial once per request. Refusals are left alone (the dial
 * already parked the scope for the user, or the ladder disposes it).
 */
function countFailedPersonDial(entry: Secondary, error: unknown): void {
  if (
    isGatewayReauthRequired(error) ||
    isPermanentLocalGatewayEnsureError(error) ||
    isMissingProfileError(error) ||
    (entry.connectionId && isMissingConnectionError(error))
  ) {
    return
  }

  if (isStalledDialError(error)) {
    entry.stalledDials += 1

    if (entry.wantOpen && entry.stalledDials >= SECONDARY_STALLED_DIAL_BUDGET) {
      parkStalledSecondary(entry)
      armLeasedReviveTimer(entry)
    }

    return
  }

  if (noteFastDialFailure(entry)) {
    armLeasedReviveTimer(entry)
  }
}

/**
 * A person's revived request failed. Failed AFTER a dial started: count it, so the scope parks again.
 * Failed BEFORE any dial (a cooldown, a sleeping Cloud machine): nothing was tried, so the park is
 * restored exactly and the person-revival interval is not spent.
 */
function settlePersonRevival(
  entry: Secondary,
  revival: null | PersonRevival,
  dialStarted: boolean,
  error: unknown
): void {
  if (!revival) {
    return
  }

  if (dialStarted) {
    countFailedPersonDial(entry, error)

    return
  }

  clearTimer(entry) // the cooldown branch may have scheduled a ladder retry for the revived scope
  restoreUnattemptedRevival(entry, revival)
  armLeasedReviveTimer(entry)
}

/** A parked scope (fast-failure or stall park) that a running turn holds is revived on its own timer, so a keeper that has let go of the route cannot strand the turn. */
function armLeasedReviveTimer(entry: Secondary): void {
  if (g.secondaries.get(entry.scope) !== entry) {
    return // disposed or replaced: never arm a timer for an entry that has left the map
  }

  armStallReviveTimer(entry, () => {
    if (g.secondaries.get(entry.scope) !== entry || entry.wantOpen || !hasTurnLeaseForScope(entry.scope)) {
      return
    }

    // The timer is the retry falling due; reviving by clock again could miss by a millisecond.
    if (reviveStallParkNow(entry)) {
      void reconnectSecondary(entry)
    }
  })
}

function createSecondary(profile: string, connectionId: null | string = null): Secondary {
  // Stall probe reads the forced-wake probe's work signal (#95327); `entry` is set before it runs.
  const gateway = new HermesGateway({
    closeLogTarget: () => entry.connection,
    dialTarget: () => secondaryDialTarget(entry), focusedRuntimeId: getFocusedRuntimeId,
    role: 'secondary',
    workingSessionCount: () => secondaryWorkCount(entry)
  })
  const scope = registryBackendScopeKey(connectionId, profile)

  const entry: Secondary = {
    scope,
    profile,
    connectionId,
    connection: null,
    gateway,
    lastOpenedAt: 0,
    openedAt: null,
    activeRequests: 0,
    connectPromise: null,
    connectWakes: false,
    offEvent: () => {},
    offRequest: () => {},
    offState: () => {},
    reconnectTimer: null,
    reconnectAttempt: 0,
    livenessProbeFailures: 0,
    livenessReprobeTimer: null,
    stalledDials: 0,
    fastDials: 0,
    fastParked: false,
    stallReviveTimer: null,
    personReviveAt: null,
    revivedFromPark: false,
    stallParks: 0,
    stallRetryAt: null,
    reconnecting: false,
    pendingConnectionRedial: false,
    retained: false,
    relayRetainCount: 0,
    wantOpen: true,
    activationLeaseUntil: 0
  }

  // Canonical adapters prove the owner from their attachment; legacy pooled
  // sockets prove it through this closure. Stamp before registry fan-in,
  // never promote an arbitrary wire `profile` field into ownership.
  entry.offEvent = gateway.onEvent(event => {
    if (event.type === 'gateway.ready') {
      recordSecondaryWire(connectionId, entry.connection, gateway.sessionWire)
    }
    const scopedEvent = stampSecondaryProfileOwner(
      { ...event, ...(connectionId ? { connectionId } : {}) },
      canonicalOwnerProfile(event) ?? profile
    )

    g.config?.onEvent(scopedEvent)
    releaseTerminalTurnLease(entry.scope, event)
  })
  entry.offRequest = gateway.onRequest?.(request => dispatchServerRequest(request, profile, connectionId)) ?? (() => {})
  entry.offState = gateway.onState(state => {
    reportGatewayState(scope, state)
    setConnectionAnswering(connectionId, state === 'open')
    reportConnectionSocket(gateway, connectionId, state)

    if (state === 'open') {
      forgetStallParks(entry)
      entry.openedAt = Date.now()
      clearTimer(entry)
    } else if (state === 'closed' || state === 'error') {
      recordSecondaryDisconnect(entry)

      if (!entry.wantOpen && entry.stallRetryAt !== null) {
        armLeasedReviveTimer(entry)
      }

      // A transport drop does not settle a running turn. Its lease must keep
      // the route alive so reconnect can replay missed events and receive the
      // terminal event. Actual disposal releases orphaned leases below.
      if (entry.wantOpen) {
        scheduleReconnect(entry)
      }
    }
  })

  g.secondaries.set(scope, entry)

  return entry
}

// Resolve and open `profile`'s socket WITHOUT changing the active gateway.
// Shared global-remote profiles intentionally return the primary socket plus a
// request-scope flag; dedicated local/remote profiles use their pooled socket.
type ProfileRoute = {
  gateway: HermesGateway | null
  key: string
  release: (reason?: string, answered?: boolean) => void
  scopeProfile: boolean
}

// The primary profile's route needs no lookup: answered without an await (see retainGatewayForSessionTurnNow).
const primaryProfileRoute = (key: string): null | ProfileRoute =>
  key === g.primaryProfile ? { gateway: g.primaryGateway, key, release: () => undefined, scopeProfile: false } : null

async function gatewayForProfile(
  profile: string,
  leaseRequest = false,
  spawnPriority: SpawnPriority = 'background'
): Promise<ProfileRoute> {
  const key = normKey(profile)
  const noRelease = () => undefined

  if (key === g.primaryProfile) {
    return { gateway: g.primaryGateway, key, release: noRelease, scopeProfile: false }
  }

  // sharedPrimaryRoute is itself a dial into main (it joins the primary's boot), so a
  // cooling-down scope has to be held back before it, not just before openSecondary.
  const existing = g.secondaries.get(key)
  await refreshServedAgent(null, key, spawnPriority)

  if (spawnPriority !== 'foreground' && !(existing && isOpen(existing.gateway)) && backgroundDialCoolingDown(key)) {
    throw new Error(`Backend for "${key}" is reconnecting; retry after it settles.`)
  }

  // A failed route lookup is this scope's failed dial: it opens the same cooldown a refused
  // secondary would, so a background poller cannot re-probe a booting gateway every tick.
  const owner = primaryIdentity(key)
  const rides = await sharedPrimaryRoute(key).catch((error: unknown) => {
    recordDialFailure({ connectionId: null, scope: key }, error)
    throw error
  })

  if (notePrimaryRider(owner, key, rides)) {
    return { gateway: g.primaryGateway, key, release: noRelease, scopeProfile: true }
  }

  const entry = g.secondaries.get(key) ?? createSecondary(key)

  // Existing dev-HMR entries predate the request lease/ownership fields.
  if (!Number.isFinite(entry.activeRequests)) {
    entry.activeRequests = 0
  }

  if (typeof entry.retained !== 'boolean') {
    entry.retained = true
  }

  if (!leaseRequest) {
    entry.retained = true
  }

  rearmSecondary(entry, spawnPriority)

  if (leaseRequest) {
    entry.activeRequests += 1
  }

  let released = false

  const release = (reason = 'request lease released', answered?: boolean) => {
    if (!released && leaseRequest) {
      released = true
      entry.activeRequests = Math.max(0, entry.activeRequests - 1)
      const routine = noteOneOff(entry, answered)

      if (idleDisposable(entry)) {
        disposeSecondary(entry, reason, routine)

        if (g.secondaries.get(entry.scope) === entry) {
          g.secondaries.delete(entry.scope)
        }
      }
    }
  }

  try {
    await openSecondaryForRequest(entry, spawnPriority)
  } catch (error) {
    release('request lease dial failed')
    throw error
  }

  return { gateway: entry.gateway, key, release, scopeProfile: false }
}

/** Send a gateway RPC through a named Desktop profile without foregrounding it. A global-remote route
 *  shares the primary socket and needs an explicit profile; a pooled backend is already scoped. */
export async function requestGatewayForProfile<T>(
  profile: string,
  method: string,
  params: Record<string, unknown> = {},
  timeoutMs?: number,
  signal?: AbortSignal,
  { spawnPriority = 'background', onServed }: GatewayRequestOptions = {}
): Promise<T> {
  params = pinStopBeforeLookup(method, params, normKey(profile))
  const route = primaryProfileRoute(normKey(profile)) ?? (await gatewayForProfile(profile, true, spawnPriority))
  let answered = false

  try {
    if (!route.gateway) {
      throw new Error(`Hermes gateway unavailable for profile "${route.key}"`)
    }

    const routedParams = route.scopeProfile ? { ...params, profile: route.key } : params

    // Preserve the two-argument call shape for requests without a deadline.
    const result = await (timeoutMs === undefined && signal === undefined
      ? route.gateway.request<T>(method, routedParams)
      : route.gateway.request<T>(method, routedParams, timeoutMs, signal))

    // A served RPC proves the backend answers, not just accepts, so it clears the dial history.
    // Lease requests dispose their entry right after, before a close could prove the socket stable.
    g.dialFailures.delete(route.key)
    onServed?.(route.gateway)
    answered = true

    return result
  } finally {
    route.release(`one-off request ${method} ${answered ? 'answered' : 'failed'}`, answered)
  }
}

// Background callers back off a failed LOCAL owner lookup only: a remote primary may still serve the scope.
async function probePrimaryRider(
  connectionId: null | string,
  key: string,
  scope: string,
  spawnPriority: SpawnPriority
): Promise<boolean> {
  const probeFailed = $primaryGatewayRoute.get().mode === 'local' && g.dialFailures.get(scope)?.ownerProbe

  if (spawnPriority !== 'foreground' && probeFailed && backgroundDialCoolingDown(scope)) {
    throw new Error(`Backend for "${key}" is reconnecting; retry after it settles.`)
  }

  const owner = primaryIdentity(scope)
  const rides = await ridesPrimaryBackend(connectionId, key).catch((error: unknown) => {
    recordDialFailure({ connectionId, scope }, error, true)
    throw error
  })

  return notePrimaryRider(owner, scope, rides)
}

/**
 * Send a gateway RPC through one registry source without activating it. The
 * composite (connectionId, profile) pool key prevents same-named agents on two
 * sources from sharing a socket. Only null/empty ids retain the v1 profile
 * resolver; explicit `local` is a registry source and must use getConnectionFor.
 */
export async function requestGatewayForAgent<T>(
  connectionId: null | string,
  profile: string,
  method: string,
  params: Record<string, unknown> = {},
  timeoutMs?: number,
  signal?: AbortSignal,
  { spawnPriority = 'background', onServed }: GatewayRequestOptions = {}
): Promise<T> {
  const key = normKey(profile)
  const scope = registryBackendScopeKey(connectionId, key)

  if (scope === key) {
    return requestGatewayForProfile<T>(key, method, params, timeoutMs, signal, { spawnPriority, onServed })
  }

  // The exact primary owner already has a socket; different sources/profiles
  // must retain their route to avoid sending sessions to the wrong backend.
  if (isPrimaryRegistryRoute(connectionId, key)) {
    traceAgentRoute(scope, 'primary')

    return requestGatewayForProfile<T>(key, method, params, timeoutMs, signal, { spawnPriority, onServed })
  }

  params = pinStopBeforeLookup(method, params, key, scope)
  await refreshServedAgent(connectionId, key, spawnPriority)

  if (await probePrimaryRider(connectionId, key, scope, spawnPriority)) {
    traceAgentRoute(scope, 'primary-shared')

    const { gateway, result } = await requestOnPrimaryGateway<T>(method, { ...params, profile: key }, timeoutMs, signal)
    g.dialFailures.delete(scope)
    onServed?.(gateway)

    return result
  }

  traceAgentRoute(scope, 'secondary')

  if (!window.hermesDesktop?.getConnectionFor) {
    throw new Error('This Desktop build cannot dial registry connections. Update Hermes Desktop.')
  }

  const entry = g.secondaries.get(scope) ?? createSecondary(key, connectionId)

  // Existing dev-HMR entries predate request leases/ownership.
  if (!Number.isFinite(entry.activeRequests)) {
    entry.activeRequests = 0
  }

  if (typeof entry.retained !== 'boolean') {
    entry.retained = true
  }

  const revival = rearmSecondary(entry, spawnPriority, isPersonRequest(method, params))
  let dialStarted = false
  entry.activeRequests += 1
  let answered = false

  try {
    try {
      await openSecondaryForRequest(entry, spawnPriority, () => {
        dialStarted = true

        if (revival) {
          notePersonDialStarted(entry)
        }
      })
    } catch (error) {
      settlePersonRevival(entry, revival, dialStarted, error)

      throw error
    }

    const result = await (timeoutMs === undefined && signal === undefined
      ? entry.gateway.request<T>(method, params)
      : entry.gateway.request<T>(method, params, timeoutMs, signal))

    g.dialFailures.delete(entry.scope)
    onServed?.(entry.gateway)
    answered = true

    return result
  } finally {
    entry.activeRequests = Math.max(0, entry.activeRequests - 1)
    const routine = noteOneOff(entry, answered)

    if (!drainPendingConnectionRedial(entry) && idleDisposable(entry)) {
      disposeSecondary(entry, `one-off request ${method} ${answered ? 'answered' : 'failed'}`, routine)

      if (g.secondaries.get(entry.scope) === entry) {
        g.secondaries.delete(entry.scope)
      }
    }
  }
}

// ── Bot-relay socket retention (#93594) ─────────────────────────────────────
// The desktop bot relay RPCs EVERY registered connection on its drain loop. Each of those calls runs
// through requestGatewayForAgent's per-request lease, so a connection with no other consumer dialed a
// fresh WebSocket and tore it down again on every tick — a connect/disconnect pair per connection per
// tick flooding the gateway logs. While the relay is active, its routes hold a counted retention that
// keeps the pooled socket (and its existing scheduleReconnect/backoff machinery) alive across ticks;
// stopBotRelay (and plugin dispose) releases it, restoring the dispose-at-refcount-0 behavior.

/**
 * True when a foreground surface (mounted tile / primary thread) is bound to
 * this entry's scope (#93892). Registry-scoped entries match on their
 * composite key only; local/legacy entries also match on the bare profile —
 * the same key language pruneSecondaryGateways' keep-set speaks.
 */
function foregroundPinned(entry: Secondary): boolean {
  const scopes = g.config?.foregroundScopes?.()

  if (!scopes) {
    return false
  }

  return scopes.has(entry.scope) || (!entry.connectionId && scopes.has(entry.profile))
}

/** The bot relay holds a lease on this socket (retainGatewayForRelay); a kept route is not a lease. */
const relayLeased = (entry: Secondary): boolean => entry.relayRetainCount > 0

/** Pinned open against idle dispose: a relay lease or a kept route (gateway-kept-routes). Edits use relayLeased. */
function pinnedOpen(entry: Secondary): boolean {
  return relayLeased(entry) || isKeptRoute(entry.connectionId, entry.profile)
}

/** Record a one-off request's outcome (*answered* undefined = not a one-off) on its socket; returns whether its
 *  close is routine: answered, and no earlier request on this dial went unanswered (a later success on a
 *  shared socket must not hide an earlier failure from the close line). */
function noteOneOff(entry: Secondary, answered: boolean | undefined): boolean {
  entry.unansweredRequest ||= answered === false

  return answered === true && !entry.unansweredRequest
}

/** No request, retain, pin, foreground surface or active route holds this socket: idle dispose may close it. */
const idleDisposable = (entry: Secondary): boolean =>
  entry.activeRequests === 0 && !entry.retained && !pinnedOpen(entry) && !foregroundPinned(entry) && g.activeKey !== entry.scope

/**
 * Finish a material-edit redial once no request, relay lease or foreground surface owns the old socket (a keep
 * pin never defers it). Removal bypasses this drain: a deleted source must fail-stop immediately.
 */
function drainPendingConnectionRedial(entry: Secondary): boolean {
  if (
    entry.pendingConnectionRedial !== true ||
    entry.activeRequests > 0 ||
    relayLeased(entry) ||
    foregroundPinned(entry) ||
    g.secondaries.get(entry.scope) !== entry
  ) {
    return false
  }

  entry.pendingConnectionRedial = false
  const wasActive = g.activeKey === entry.scope
  disposeSecondary(entry, 'connection edited: redial')
  g.secondaries.delete(entry.scope)
  reopenAfterRedial(entry, wasActive)

  return true
}

// Re-open a redialed scope after its entry left the map. An active scope's
// re-activation is asynchronous, and until it lands
// restoreActiveToPrimaryIfEvicted sees an active scope with no entry, calls
// setActive(primary) and bumps the activation epoch — which turns this redial's
// own applyActive(epoch) into a no-op. The window would then sit on the primary
// backend with the redial silently discarded, after nothing more than an edit
// to the connection being viewed. Mark the scope for the pruner while the
// re-activation is in flight; the finally clears it on both outcomes so a
// redial that never lands still falls back.
function reopenAfterRedial(entry: Secondary, wasActive: boolean): void {
  if (!wasActive) {
    void openGatewayForAgent(entry.connectionId, entry.profile).catch(() => undefined)

    return
  }

  reactivatingScopes().add(entry.scope)
  void ensureGatewayForAgent(entry.connectionId, entry.profile, { wake: false })
    .catch(() => undefined)
    .finally(() => {
      reactivatingScopes().delete(entry.scope)
    })
}

/**
 * Pin the pooled socket for one relay route open across drain ticks. Returns
 * a once-only release. Local routes (null/empty or explicit `local` source)
 * are deliberately EXEMPT and get a no-op release: a relay pin would keep a
 * local socket open past the point where retireLocalProfileGateways means to
 * drop it (see that note). Local relay traffic is
 * either the primary socket (no churn) or a short-lived local dial — never
 * the remote reconnect flood this retention exists to stop.
 */
export function retainGatewayForRelay(connectionId: null | string, profile: string): () => void {
  const key = normKey(profile)
  const connection = String(connectionId ?? '').trim()

  if (!connection || connection === 'local') {
    return () => undefined
  }

  const scope = registryBackendScopeKey(connection, key)
  const entry = g.secondaries.get(scope) ?? createSecondary(key, connection)

  if (!Number.isFinite(entry.relayRetainCount)) {
    entry.relayRetainCount = 0
  }

  entry.relayRetainCount += 1

  if (!g.reauthFailures.has(entry.scope)) {
    rearmSecondary(entry)
  }

  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    entry.relayRetainCount = Math.max(0, (entry.relayRetainCount || 0) - 1)

    if (!drainPendingConnectionRedial(entry) && idleDisposable(entry) && g.secondaries.get(entry.scope) === entry) {
      disposeSecondary(entry, 'bot relay lease released')
      g.secondaries.delete(entry.scope)
    }
  }
}

/**
 * Hold `profile`'s socket open across a multi-RPC sequence without activating
 * it (#93602). Every requestGatewayForProfile/requestGatewayForAgent call is a
 * per-request lease: at refcount 0 a non-retained secondary is disposed, so a
 * session-scoped sequence (session.create → attach → prompt.submit) minted a
 * runtime id on a socket that closed between calls — the gateway detached the
 * session on WS disconnect and the next RPC hit 4001 "not in memory". Callers
 * acquire this lease before the first session-scoped RPC and release it in a
 * `finally`; the refcount keeps the socket (and the session it minted) alive
 * for the whole sequence. Primary/shared-primary routes return a no-op release.
 *
 * `spawnPriority` follows requestGatewayForAgent: the retain is the FIRST dial
 * of a session-create gesture, so a user click passes 'foreground' here.
 */
export async function retainGatewayForAgent(
  connectionId: null | string,
  profile: string,
  { spawnPriority = 'background', userTurn = false }: { spawnPriority?: SpawnPriority; userTurn?: boolean } = {}
): Promise<() => void> {
  const key = normKey(profile)
  const scope = registryBackendScopeKey(connectionId, key)

  if (scope === key) {
    // Plain-profile route: gatewayForProfile's request lease IS the retain —
    // hold it until the caller releases.
    const route = await gatewayForProfile(key, true, spawnPriority)

    return route.release
  }

  await refreshServedAgent(connectionId, key, spawnPriority)

  if (isPrimaryRegistryRoute(connectionId, key) || (await ridesPrimaryBackend(connectionId, key))) {
    // Primary socket stays open for the window lifetime — no secondary to hold.
    return () => undefined
  }

  if (!window.hermesDesktop?.getConnectionFor) {
    // No registry dialing in this build — nothing to hold; the request path
    // will throw its own actionable error.
    return () => undefined
  }

  const existing = g.secondaries.get(scope)
  const dialAllowed = isOpen(existing?.gateway ?? null) || userTurn || spawnPriority === 'foreground'
  assertCloudMachineAwake(connectionId, dialAllowed || g.activeKey === scope)
  const entry = existing ?? createSecondary(key, connectionId)

  // Existing dev-HMR entries predate request leases/ownership.
  if (!Number.isFinite(entry.activeRequests)) {
    entry.activeRequests = 0
  }

  if (typeof entry.retained !== 'boolean') {
    entry.retained = true
  }

  const revival = rearmSecondary(entry, spawnPriority, userTurn)
  entry.activeRequests += 1

  let released = false

  const release = () => {
    if (released) {
      return
    }

    released = true
    entry.activeRequests = Math.max(0, entry.activeRequests - 1)

    if (drainPendingConnectionRedial(entry)) {
      return
    }

    if (idleDisposable(entry)) {
      disposeSecondary(entry, 'retained request sequence released')

      if (g.secondaries.get(entry.scope) === entry) {
        g.secondaries.delete(entry.scope)
      }
    }
  }

  let dialStarted = false

  try {
    if (!isOpen(entry.gateway)) {
      dialStarted = true

      if (revival) {
        notePersonDialStarted(entry)
      }

      await openSecondary(entry, userTurn || spawnPriority === 'foreground')
    }
  } catch (error) {
    settlePersonRevival(entry, revival, dialStarted, error)

    release()
    throw error
  }

  return release
}

import { acceptExecutionEvent } from '@/lib/execution-authority'

const TURN_LEASE_SETTLE_DELAY_MS = 500
const turnExecutionAuthorities = new Map()

/**
 * Keep a routed Desktop prompt's socket alive after prompt.submit ACKs.
 *
 * Routed requests normally own a per-request lease. prompt.submit ACKs as soon
 * as the background turn starts, so releasing that lease at RPC completion
 * detaches the runtime session while the model is still working; the gateway's
 * 20-second orphan guard then interrupts it as `client_gone`. Hold one lease per
 * (route, runtime session) until message.complete/session.info settles the turn.
 */
export async function retainGatewayForSessionTurn(
  connectionId: null | string,
  profile: string,
  sessionId: string
): Promise<() => void> {
  const held = retainGatewayForSessionTurnNow(connectionId, profile, sessionId)

  if (held) {
    return held
  }

  const scope = registryBackendScopeKey(connectionId, normKey(profile))
  const key = turnLeaseKey(scope, sessionId)

  const releaseRoute = await retainGatewayForAgent(connectionId, profile, { userTurn: true })

  // Only a Secondary's own terminal-event listener releases this lease, so a route with no
  // Secondary can never release one: retainGatewayForAgent and gatewayForProfile both hand back a
  // no-op exactly when the route rides the primary socket (shared-remote collapse, shared-primary
  // route, or a build without registry dialing), and none of those creates an entry. Storing the
  // key there leaves the same phantom the primary-profile guard above avoids, and it would suppress
  // the real hold once that route IS dialed as a secondary — which the shared-remote probe
  // explicitly expects ("prefer the primary until a later probe can prove isolation"). Decide by
  // outcome rather than re-probing every no-op case.
  if (!g.secondaries.has(scope)) {
    releaseRoute()

    return () => undefined
  }

  // Re-check after the await: the guard above the retain ran before it, so a second submit for the
  // same (route, session) can arrive while this one suspends and both pass it. Only the release
  // stored in the map is ever invoked — releaseTerminalTurnLease does `g.turnLeases.get(key)?.()` —
  // so the loser's hold would never be released and the socket could never be reclaimed.
  if (g.turnLeases.has(key)) {
    releaseRoute()

    return () => undefined
  }

  let released = false

  const release = () => {
    if (released) {
      return
    }

    released = true

    if (g.turnLeases.get(key) === release) {
      g.turnLeases.delete(key)
    }

    cancelTurnLeaseRelease(key)
    releaseRoute()
  }

  g.turnLeases.set(key, release)

  return release
}

function releaseTerminalTurnLease(scope: string, event: GatewayEvent): void {
  const sessionId = String(event.session_id || '').trim()

  if (!sessionId) {
    return
  }

  const key = turnLeaseKey(scope, sessionId)

  if (!acceptExecutionEvent(turnExecutionAuthorities, key, event.type, event)) {
    return
  }

  if (
    event.type === 'message.start' ||
    (event.type === 'session.info' && (event.payload as Record<string, unknown>)?.running === true)
  ) {
    // The gateway emits settled session.info before immediately chaining a
    // queued/goal follow-up. Keep the same route alive for that next turn.
    cancelTurnLeaseRelease(key)

    return
  }

  if (event.type === 'session.reclaimed') {
    g.turnLeases.get(key)?.()

    return
  }

  const payload = event.payload as Record<string, unknown> | undefined

  if (event.type === 'session.info' && payload?.running === false && !g.turnLeaseReleaseTimers.has(key)) {
    // session.info(false) is the authoritative settled edge, but auto-followup
    // emits message.start immediately after it. A short debounce lets that
    // frame cancel release while still reclaiming ordinary completed turns.
    g.turnLeaseReleaseTimers.set(
      key,
      setTimeout(() => {
        g.turnLeaseReleaseTimers.delete(key)
        g.turnLeases.get(key)?.()
      }, TURN_LEASE_SETTLE_DELAY_MS)
    )
  }
}

// Open `profile`'s socket WITHOUT making it active — the hover-intent pre-warm
// (store/profile). Runs the same spawn + connect chain as a real switch, so by
// click time ensureGatewayForProfile finds an open socket and just activates
// it. No scheduleReconnect on failure: a hover is speculative, so a dead
// backend must not start a background retry loop — the real switch owns retry
// and error UX. An already-open (or primary) profile is a no-op.
export async function openGatewayForProfile(
  profile: string,
  { spawnPriority = 'background' }: { spawnPriority?: SpawnPriority } = {}
): Promise<void> {
  await gatewayForProfile(profile, false, spawnPriority)
}

// Null agents use legacy routing; explicit `local` agents need the registry getConnectionFor bridge.

// Pending picks lease against pruning (#89622); pre-warms do not. The keeper
// joins the automatic retry ladder without rearming parked entries or resetting backoff.
export async function openGatewayForAgent(
  connectionId: null | string,
  profile: string,
  {
    activationLease = false,
    automaticReconnect = false,
    spawnPriority = 'background'
  }: { activationLease?: boolean; automaticReconnect?: boolean; spawnPriority?: SpawnPriority } = {}
): Promise<void> {
  const scope = registryBackendScopeKey(connectionId, profile)

  if (scope === normKey(profile) || isPrimaryRegistryRoute(connectionId, profile)) {
    return openGatewayForProfile(profile, { spawnPriority })
  }

  await refreshServedAgent(connectionId, profile, spawnPriority)

  if (await ridesPrimaryBackend(connectionId, profile)) {
    if (!isOpen(g.primaryGateway)) {
      throw new Error('Hermes gateway unavailable')
    }

    return
  }

  if (!window.hermesDesktop?.getConnectionFor) {
    throw new Error('This Desktop build cannot dial registry connections. Update Hermes Desktop.')
  }

  const existing = g.secondaries.get(scope)
  const dialAllowed = isOpen(existing?.gateway ?? null) || spawnPriority === 'foreground'
  assertCloudMachineAwake(connectionId, dialAllowed || g.activeKey === scope)
  const entry = existing ?? createSecondary(profile, connectionId)
  entry.retained = true

  if (automaticReconnect) {
    reviveDueStallPark(entry)

    if (!entry.connectPromise && entry.reconnectTimer === null) {
      await reconnectSecondary(entry)
    }

    return
  }

  rearmSecondary(entry, spawnPriority)

  if (activationLease) {
    // Activation releases this; an abandoned pick lets it expire.
    entry.activationLeaseUntil = Date.now() + ACTIVATION_LEASE_MS
  }

  if (isOpen(entry.gateway)) {
    return
  }

  try {
    await openSecondary(entry, spawnPriority === 'foreground')
  } catch (error) {
    if (activationLease) {
      entry.activationLeaseUntil = 0
    }

    throw error
  }
}

// An activation is the user's own open (rail switch, session resume): it may wake a Cloud machine.
export async function ensureGatewayForAgent(
  connectionId: null | string,
  profile: string,
  { signal, wake = true }: { signal?: AbortSignal; wake?: boolean } = {}
): Promise<boolean> {
  const scope = registryBackendScopeKey(connectionId, profile)

  if (scope === normKey(profile) || isPrimaryRegistryRoute(connectionId, profile)) {
    if (signal?.aborted) {
      return false
    }

    await ensureGatewayForProfile(profile, { registryOwner: connectionId && isPrimaryRegistryRoute(connectionId, profile) ? connectionId : undefined })

    return !signal?.aborted
  }

  const activationEpoch = beginGatewayActivation()
  const primaryRoute = await primaryBackendRoute(connectionId, profile)

  if (primaryRoute.rides) {
    // A retained primary can be open while the foreground still points at a
    // different source. Reusing its socket must also move the active route.
    if (!isOpen(g.primaryGateway) || signal?.aborted) {
      return false
    }

    return activateSharedPrimary(activationEpoch, profile, primaryRoute.connection)
  }

  if (!window.hermesDesktop?.getConnectionFor) {
    throw new Error('This Desktop build cannot dial registry connections. Update Hermes Desktop.')
  }

  let entry = g.secondaries.get(scope)

  if (!entry) {
    entry = createSecondary(profile, connectionId)
  }

  entry.retained = true
  rearmSecondary(entry)
  // Lease the entry against the live-work pruner for the whole dial: the
  // switch target is not yet active and has no live sessions, so a prune
  // recompute firing mid-spawn would otherwise dispose it and this
  // activation would fail (#89622).
  entry.activationLeaseUntil = Date.now() + ACTIVATION_LEASE_MS

  if (!isOpen(entry.gateway)) {
    clearTimer(entry)
    entry.reconnectAttempt = 0

    try {
      await openSecondary(entry, wake)
    } catch {
      scheduleReconnect(entry)
    }
  }

  // The activation is settling either way — release the prune lease.
  entry.activationLeaseUntil = 0

  // A timed-out owner may leave the dial running, but it no longer has the
  // right to move the foreground route when that work eventually settles.
  if (signal?.aborted) {
    return false
  }

  // A source edit/remove may dispose this entry while its dial is still in
  // flight. Only the still-registered, still-owned activation may publish --
  // and only when the WebSocket actually reached open: entry.connection is
  // set BEFORE the dial completes in openSecondary, so a transient first-dial
  // failure (caught above, left for scheduleReconnect) must not count as a
  // successful activation just because a connection descriptor exists
  // (issue #92265).
  const activated =
    entry.wantOpen &&
    g.secondaries.get(scope) === entry &&
    Boolean(entry.connection) &&
    isOpen(entry.gateway) &&
    applyActive(scope, activationEpoch)

  if (activated && entry.connection) {
    publishActiveConnection(entry.connection)
  }

  return activated
}

// Make `profile` the active gateway, lazily opening its socket if needed. The
// primary is a no-op fast path. Background sockets are never closed here.
// A profile that rides the shared primary socket is shown with its own
// descriptor; `show: false` keeps the window on the primary's profile instead
// (redialProfileGateway, for a profile the window does not show).
export async function ensureGatewayForProfile(profile: string, { registryOwner, show = true }: { registryOwner?: string; show?: boolean } = {}): Promise<void> {
  const key = normKey(profile)
  const activationEpoch = beginGatewayActivation()

  if (key === g.primaryProfile) {
    applyActive(key, activationEpoch, undefined, registryOwner)

    return
  }

  // Shared-primary route: a global remote (routing case 3) or, on a local
  // install, the one multiplexing host gateway (case 6) serves every profile
  // through the PRIMARY socket, scoped per request. Activate the primary
  // instead of dialing a duplicate socket at the same process —
  // $activeGatewayProfile still moves to `key`. A failed route lookup rejects
  // here and fails the switch; it is never retried as a secondary dial.
  const shared = await sharedPrimaryConnection(key)

  if (shared) {
    if (show) {
      activateSharedPrimary(activationEpoch, key, shared)
    } else {
      applyActive(g.primaryProfile, activationEpoch)
    }

    return
  }

  let entry = g.secondaries.get(key)

  if (!entry) {
    entry = createSecondary(key)
  }

  entry.retained = true
  rearmSecondary(entry)
  // Lease the entry against the live-work pruner for the whole dial — the
  // profile-door twin of the agent path's lease above (#89622).
  entry.activationLeaseUntil = Date.now() + ACTIVATION_LEASE_MS

  try {
    if (!isOpen(entry.gateway)) {
      clearTimer(entry)
      entry.reconnectAttempt = 0

      try {
        await openSecondary(entry)
      } catch (error) {
        // #81094: a failed secondary dial must NOT fall through to setActive()
        // with a closed socket — that silently routes the user's messages to the
        // primary backend (cross-profile session writes). Keep the reconnect
        // schedule (transient failures still self-heal via the backoff below)
        // but RE-THROW so the profile-door caller surfaces the failure and skips
        // the activation. The agent-door twin (ensureGatewayForAgent) keeps its
        // boolean contract and is guarded by the activeGateway() null invariant.
        scheduleReconnect(entry)
        throw error
      }
    }
  } finally {
    // The activation is settling either way — release the prune lease.
    entry.activationLeaseUntil = 0
  }

  // Only publish when the WebSocket actually reached open -- entry.connection
  // is set before the dial completes, so a transient first-dial failure must
  // not count as a successful activation (issue #92265).
  if (
    entry.wantOpen &&
    g.secondaries.get(key) === entry &&
    isOpen(entry.gateway) &&
    applyActive(key, activationEpoch) &&
    entry.connection
  ) {
    publishActiveConnection(entry.connection)
  }
}

// Reconnect the active gateway after a transient request failure. Primary
// reconnects are owned by use-gateway-boot, so we only drive secondaries here.
// A scope parked on a rejected session stays parked for automatic request
// retries; only a user gesture (`explicit`: the Reconnect action) may redial it.
export async function ensureActiveGatewayOpen({
  explicit = false
}: { explicit?: boolean } = {}): Promise<HermesGateway | null> {
  if (g.activeKey === g.primaryProfile) {
    return g.primaryGateway
  }

  const entry = g.secondaries.get(g.activeKey)

  if (!entry || (!explicit && g.reauthFailures.has(entry.scope))) {
    return null
  }

  if (!isOpen(entry.gateway)) {
    // The viewed scope is a recovery target: a stall-parked entry must dial
    // again here, not stay parked. A reauth-parked one only reaches this line
    // via `explicit`; the foreground rearm clears its rejection.
    rearmSecondary(entry)
    await reconnectSecondary(entry, explicit)
  }

  if (!isOpen(entry.gateway)) {
    // A remote/registry secondary can still be ACTIVATING (backend waking,
    // socket dialing). Failing instantly turned a routine cold start into
    // "Hermes gateway is not connected" on the Sessions `+` action (#88880).
    // Wait a bounded beat for the in-flight activation instead of erroring;
    // a genuinely dead gateway still returns null when the window closes.
    const deadline = Date.now() + ACTIVE_GATEWAY_OPEN_WAIT_MS

    while (Date.now() < deadline && entry.wantOpen && g.secondaries.get(g.activeKey) === entry) {
      if (isOpen(entry.gateway)) {
        break
      }

      await new Promise(resolve => setTimeout(resolve, 250))
    }
  }

  return isOpen(entry.gateway) ? entry.gateway : null
}

// Grace period before the live-work pruner may dispose a freshly opened
// secondary socket; see the min-lifetime guard in pruneSecondaryGateways
// (#94769 prune ↔ redial race). Exported for the tests that age a socket past it.
export const SECONDARY_MIN_LIFETIME_MS = 30_000

// Scope-local in-flight work for both the forced-wake and stall probes. prompt.submit returns before
// the turn ends (activeRequests 0 mid tool call), so the registry's live-scope hook supplies the turn.
function secondaryWorkCount(entry: Secondary): number {
  const live = g.config?.liveScopes?.()
  const turnInFlight = live && (live.has(entry.scope) || (!entry.connectionId && live.has(entry.profile))) ? 1 : 0

  return entry.activeRequests + turnInFlight
}

// Probe a live-in-use secondary instead of blind-closing it on a forced wake,
// and close it only when the probe proves it not alive. A half-open TCP
// connection (sleep/wake, silent network drop) reports connectionState
// 'open' forever and fires no close event, so without this close an in-flight
// request rides a dead transport until its per-call timeout — prompt.submit's
// is 30 minutes. Closing arms the entry's ordinary reconnect backoff via its
// onState('closed') handler; a healthy-but-busy backend answers the ping and
// keeps its socket (#94769 review).
function probeSecondaryLiveness(entry: Secondary): void {
  void probeGatewayLiveness(entry.gateway).then(
    () => {
      entry.livenessProbeFailures = 0
      clearSecondaryLivenessReprobe(entry)
    },
    (error: unknown) => {
      // -32601 (method not found) = a version-skewed but HEALTHY backend that
      // predates the ping method — the same compatibility carve-out the
      // primary's probe makes in use-gateway-boot.
      if (isMissingRpcMethod(error)) {
        entry.livenessProbeFailures = 0
        clearSecondaryLivenessReprobe(entry)

        return
      }

      // The entry may have been pruned or redialed while the probe was
      // pending; only the very same socket may be torn down.
      if (g.secondaries.get(entry.scope) !== entry || !isOpen(entry.gateway)) {
        return
      }

      // ONE missed ping is not proof of death: a live backend mid tool call
      // can starve its event loop past the probe budget, and force-closing it
      // feeds the backend's ws_orphan_reap, interrupting the valid turn
      // (#94769 review). Apply the SAME streak policy as the primary's probe
      // (decideLivenessForceClose): defer the first failure while work is
      // in flight behind a bounded re-probe, close only when the streak is
      // exhausted — or immediately when nothing is in flight to protect.
      entry.livenessProbeFailures += 1

      const decision = decideLivenessForceClose({
        workingSessionCount: secondaryWorkCount(entry),
        consecutiveFailures: entry.livenessProbeFailures
      })

      if (!decision.close) {
        if (entry.livenessReprobeTimer === null) {
          entry.livenessReprobeTimer = setTimeout(() => {
            entry.livenessReprobeTimer = null

            // The entry may have been pruned or redialed while the re-probe
            // waited; only the same open socket may be probed again.
            if (g.secondaries.get(entry.scope) !== entry || !isOpen(entry.gateway)) {
              return
            }

            probeSecondaryLiveness(entry)
          }, LIVENESS_REPROBE_DELAY_MS)
        }

        return
      }

      entry.livenessProbeFailures = 0
      clearSecondaryLivenessReprobe(entry)
      entry.gateway.close(`liveness probe failed: ${errorKind(error)}`)
    }
  )
}

// Recovery signal: nudge every live secondary back open. Power-resume/network
// signals can force sockets that still report open to retire before redialing.
export function reconnectSecondaryGateways({
  explicit = false,
  forceOpenSockets = false
}: { explicit?: boolean; forceOpenSockets?: boolean } = {}): void {
  // `explicit` is the person's own Retry. Focus, visibility, online and power-resume nudges are
  // automatic: they never refill the fast-failure budget or redial a scope it has parked.
  for (const entry of g.secondaries.values()) {
    // A backend main retired for a foreground open stays parked: redialing it from a focus/wake
    // nudge would queue a background spawn for the slot the retirement just freed; so does a Cloud
    // machine whose dial met a real failure (stopped). The next click re-arms either.
    if (g.reauthFailures.has(entry.scope) || cloudDialFailure(entry.connectionId)) {
      continue
    }

    if (!explicit && entry.fastParked) {
      continue
    }

    // A parked entry (stall budget spent) is still pinned by its surface, or the pruner would have
    // removed it. This nudge is a recovery signal (online / focus / wake): a fresh stall budget.
    const fastDials = entry.fastDials
    const revivedFromPark = entry.revivedFromPark

    rearmSecondary(entry)

    if (!explicit) {
      entry.fastDials = fastDials
      entry.revivedFromPark = revivedFromPark
    }

    if (isOpen(entry.gateway)) {
      if (!forceOpenSockets) {
        continue
      }

      // A forced wake (power resume / network online) used to close EVERY open
      // secondary socket before redialing. Closing one that is mid-use detaches
      // its runtime → the backend orphan-reaps it → `session.reclaimed` → the
      // surface re-resumes on a fresh socket the same signal may close again:
      // the #94769 flicker loop. But a live socket also cannot simply be
      // SKIPPED: a half-open socket never fires a close event, so an in-flight
      // request would hang until its per-call timeout. Probe liveness instead —
      // a healthy-but-busy backend answers and keeps its socket; a dead
      // transport is closed and healed by the ordinary reconnect backoff.
      if (entry.activeRequests > 0 || pinnedOpen(entry) || foregroundPinned(entry)) {
        probeSecondaryLiveness(entry)

        continue
      }

      entry.gateway.close('forced wake: idle socket redialed')
    }

    entry.reconnectAttempt = 0
    clearTimer(entry)
    void reconnectSecondary(entry)
  }
}

// Tear a secondary down: stop its reconnect loop, detach listeners, close the
// socket. Caller handles removal from the map.
/** *routine*: a one-off request socket closing after its request was answered; its close line is skipped unless
 *  it served a session (Bot Mode's relay ticks would otherwise write one per isolated profile every minute).
 *  A request that threw (timeout, abort, drop, error reply) is never routine. */
function disposeSecondary(entry: Secondary, reason: string, routine = false): void {
  retireConnectionSocket(entry.gateway) // even a parked entry leaves the map after this call
  clearStallReviveTimer(entry)

  if (!entry.wantOpen) {
    return
  }

  entry.wantOpen = false
  entry.pendingConnectionRedial = false
  clearTimer(entry)
  clearSecondaryLivenessReprobe(entry)
  entry.offEvent()
  entry.offRequest()
  entry.offState()
  entry.gateway.close(`disposeSecondary: ${reason}`, { routine })
  // Its listener is detached above, so report the close here for route-state readers.
  noteGatewaySocketState()
  // Release can re-enter disposal at refcount zero. wantOpen is already false,
  // and listeners are detached, so explicit teardown never rearms reconnect.
  releaseTurnLeasesForScope(entry.scope)
}

// Invariant restore for every eviction path: if the active key names a
// secondary that no longer exists, fall back to the primary EXPLICITLY (atoms
// and composer state follow) instead of leaving a dangling key that
// activeGateway() can no longer resolve. Without this, a soft gateway switch
// (closeSecondaryGateways in use-gateway-boot) left activeKey pointing at an
// evicted registry scope and every call silently hit the primary backend.
function restoreActiveToPrimaryIfEvicted(): void {
  if (
    g.activeKey !== g.primaryProfile &&
    !g.secondaries.has(g.activeKey) &&
    // A redial evicts the entry and re-activates the same scope moments later; taking the
    // activation in between cancels it through the epoch. The redial's own finally always clears
    // this, so a failed redial still falls back to the primary.
    !reactivatingScopes().has(g.activeKey)
  ) {
    setActive(g.primaryProfile)
  }
}

// Close + evict secondaries whose scope is neither active nor in `keep`
// (scopes with a running / needs-input session). Bounds cost to live work.
// `keep` carries PROFILE names for local/legacy entries and composite
// registryBackendScopeKey(connectionId, profile) scopes for registry-sourced live
// work. A registry-scoped entry matches ONLY on its composite key: every
// source exposes a 'default' profile, so matching a non-local entry on the
// bare profile name kept gateway B's 'default' socket alive off gateway A's
// 'default' activity (and vice versa) — cross-connection attribution.
//
// Live work is not the only thing worth a socket: an idle tile still holds a
// resumed runtime on its owner's socket, and closing that socket makes the
// backend detach and orphan-reap the runtime, whose `session.reclaimed`
// unbinds the tile and re-resumes it on a fresh socket that the next
// recompute closes again — a spinner loop with no terminal state (#93892).
// Foreground-bound scopes come from the registry's `foregroundScopes` hook
// (foregroundPinned), not from `keep`, so every dispose path sees the same
// pin. `entry.retained` is deliberately NOT consulted here (see the field's
// doc).
export function pruneSecondaryGateways(keep: Set<string>): void {
  const now = Date.now()

  for (const [key, entry] of [...g.secondaries]) {
    if (drainPendingConnectionRedial(entry)) {
      continue
    }

    if (
      key === g.activeKey ||
      keep.has(key) ||
      (!entry.connectionId && keep.has(entry.profile)) ||
      // pinnedOpen: the bot relay pins its remote routes for its active lifetime (#93594) and a
      // kept route stays connected for the window's lifetime (gateway-kept-routes); the pruner
      // must undo neither.
      pinnedOpen(entry) ||
      // A mounted tile / the primary thread is bound to a runtime on this
      // socket (#93892) — pinned for as long as that surface is mounted.
      foregroundPinned(entry) ||
      // Mid-dial activation target: the profile being switched TO is not yet
      // active and has no live work, so without this lease any recompute
      // during its cold spawn disposed the entry and the click died silently
      // (#89622). Number guard: dev-HMR entries predate the field. Bounded:
      // an orphaned lease expires on its own.
      (Number.isFinite(entry.activationLeaseUntil) && entry.activationLeaseUntil > now)
    ) {
      continue
    }

    // Min-lifetime grace: an idle prune can race an on-demand dial (prune →
    // redial → prune) and dispose a socket that opened moments ago, before
    // its consumer registered in the keep-set — closing it detaches the
    // runtime, the backend orphan-reaps it, and the reclaimed surface
    // re-resumes on a fresh socket the next recompute closes again: the
    // #94769 flicker loop. A young socket rides one prune tick; the keepalive
    // tick recomputes the keep-set so an idle one is still reaped within a minute.
    if (now - entry.lastOpenedAt < SECONDARY_MIN_LIFETIME_MS) {
      continue
    }

    // The route is no longer live work. Release turn leases first so their
    // counted request holds cannot outlive a disposed route or leave a stale
    // release closure attached to a later same-key socket.
    releaseTurnLeasesForScope(key)

    if (g.secondaries.get(key) !== entry) {
      continue
    }

    if (entry.activeRequests > 0) {
      continue
    }

    disposeSecondary(entry, 'pruned idle route')
    g.secondaries.delete(key)
  }

  restoreActiveToPrimaryIfEvicted()
}

function closeSecondariesWhere(shouldClose: (entry: Secondary) => boolean, reason: string): void {
  for (const [scope, entry] of [...g.secondaries]) {
    if (!shouldClose(entry)) {
      continue
    }

    disposeSecondary(entry, reason)
    g.secondaries.delete(scope)
  }

  restoreActiveToPrimaryIfEvicted()
}

/**
 * Close only profile sockets that follow the legacy v1 connection config.
 *
 * A global mode apply re-homes the primary backend, but registered connection
 * sockets are independent sources in the v2 registry. Closing every secondary
 * here would detach their sessions and arm `ws_orphan_reap` even though those
 * sources remain valid and reusable. Legacy profile sockets still need to be
 * retired because their endpoint is derived from the v1 config being changed.
 */
export function closeLegacySecondaryGateways(): void {
  for (const [scope, failure] of g.reauthFailures) {
    if (failure.connectionId === null) {
      g.reauthFailures.delete(scope)
    }
  }

  for (const [scope, failure] of g.dialFailures) {
    if (failure.connectionId === null) {
      g.dialFailures.delete(scope)
    }
  }

  closeSecondariesWhere(isLegacySecondary, 'legacy connection config changed')
}

/**
 * A plugin moved one profile's backend (host.setProfileBackend /
 * clearProfileBackend): retire that profile's own sockets and, when one was
 * the active route, dial the new one at once. The window stays on the profile
 * (no hop to the primary, no session-list wipe), unlike a connection apply.
 * The profile is this computer's and has two scopes in a window: the legacy
 * one and that of the explicit `local` connection. A same-named profile of a
 * gateway on another computer has a scope of its own and did not move.
 *
 * `shown`: the window shows this profile. It may ride the shared primary
 * socket: moved to a plugin's backend it must leave that socket now, or the
 * host backend gets its requests; moved back, it rides it again and stays shown.
 */
export async function redialProfileGateway(profile: string, { shown = false } = {}): Promise<void> {
  const key = normKey(profile)
  // Whether the window shows the profile without a socket of its own.
  let rides = shown
  const scopes = [registryBackendScopeKey('local', key), key]
  forgetPrimaryRiders(scopes)
  for (const scope of scopes) {
    const entry = g.secondaries.get(scope)

    // What failed on the route the profile left says nothing about its new one.
    g.reauthFailures.delete(scope)
    g.dialFailures.delete(scope)

    if (!entry || (scope === key && !isLegacySecondary(entry))) {
      continue
    }

    const wasActive = scope === g.activeKey
    reactivatingScopes().add(scope)
    disposeSecondary(entry, 'profile backend moved')
    g.secondaries.delete(scope)

    try {
      if (wasActive && scope === key) {
        rides = false
        await ensureGatewayForProfile(key, { show: shown })
      } else if (wasActive) {
        // Through its own door. A route that rides the window's primary
        // socket lands on it, and the profile stays shown (below).
        rides = true
        await ensureGatewayForAgent('local', key, { wake: false })
      }
    } finally {
      reactivatingScopes().delete(scope)
      restoreActiveToPrimaryIfEvicted()
    }
  }

  // Not on a socket of its own: its next dial reads the new route.
  if (rides && key !== g.primaryProfile && g.activeKey === g.primaryProfile) {
    await ensureGatewayForProfile(key)
  }
}

export function closeSecondaryGateways(reason = 'all profile sockets closed'): void {
  // Full teardown releases every routed-turn lease (class-2 #94284) and the
  // renderer-generation ledger; the predicate close leaves live sources'
  // leases alone (their sockets stay open).
  for (const timer of g.turnLeaseReleaseTimers.values()) {
    clearTimeout(timer)
  }

  g.turnLeaseReleaseTimers.clear()

  for (const release of [...g.turnLeases.values()]) {
    release()
  }

  g.turnLeases.clear()
  g.dialFailures.clear()

  closeSecondariesWhere(() => true, reason)
  openedSecondaryScopes().clear()
  g.reauthFailures.clear()
}

// A local profile can have two renderer-owned sockets: the legacy bare
// profile scope and the explicit `local` registry scope. Profile deletion
// stops their Electron backend processes, but a retained Secondary otherwise
// sees that shutdown as a transient disconnect and starts its reconnect loop,
// resurrecting the backend that was just deleted. Retire both local scopes
// before the DELETE request while preserving same-named agents on remote,
// cloud, or SSH connections.
export function retireLocalProfileGateways(profile: string): void {
  const name = String(profile || '').trim()

  if (!name) {
    return
  }

  const key = normKey(name)
  const scopes = new Set([key, registryBackendScopeKey('local', key)])
  let activeInvalidated = false

  // A profile-only owner is a claim about the legacy local pool, not durable
  // session identity. Clear it with that pool before a delayed session action
  // can recreate the deleted/old-name backend. Exact remote owners are
  // descriptors and remain routable even when they share this profile name.
  g.config?.onLocalProfileRetired?.(key)

  for (const scope of scopes) {
    const entry = g.secondaries.get(scope)

    if (!entry) {
      continue
    }

    activeInvalidated ||= scope === g.activeKey
    disposeSecondary(entry, 'local profile retired')
    g.secondaries.delete(scope)
  }

  restoreActiveToPrimaryIfEvicted()

  if (activeInvalidated) {
    g.config?.onActiveConnectionInvalidated?.(g.primaryProfile, gatewayActivationEpoch())
  }
}

// Registry lifecycle: a connection was removed or materially edited. Removal disposes every scoped
// secondary immediately (a removed remote/cloud source has no local process to die, so otherwise its
// WebSocket streams ghost events). A material edit redials each profile through the normal open path so
// fresh sockets target the NEW endpoint, but request/relay leases and mounted foreground runtimes keep
// their old socket until they drain (a keep pin does not: relayLeased, not pinnedOpen); the active
// scope re-activates when its replacement is safe to publish.
export function disposeSecondariesForConnection(connectionId: string, opts: { redial?: boolean } = {}): void {
  const id = String(connectionId || '').trim()
  let activeInvalidated = false

  if (!id) {
    return
  }

  for (const [scope, failure] of g.reauthFailures) {
    if (failure.connectionId === id) {
      g.reauthFailures.delete(scope)
    }
  }

  // Replacing a connection is a fresh start: its old failures must not hold back the new dial.
  for (const [scope, failure] of g.dialFailures) {
    if (failure.connectionId === id) {
      g.dialFailures.delete(scope)
    }
  }

  for (const [key, entry] of [...g.secondaries]) {
    if (entry.connectionId !== id) {
      continue
    }

    const wasActive = key === g.activeKey
    activeInvalidated ||= wasActive

    if (opts.redial && (entry.activeRequests > 0 || relayLeased(entry) || foregroundPinned(entry))) {
      entry.pendingConnectionRedial = true

      continue
    }

    disposeSecondary(entry, opts.redial ? 'connection edited: redial' : 'connection removed')
    g.secondaries.delete(key)

    if (opts.redial) {
      reopenAfterRedial(entry, wasActive)
    }
  }

  if (activeInvalidated && !opts.redial) {
    setActive(g.primaryProfile)
    g.config?.onActiveConnectionInvalidated?.(g.primaryProfile, gatewayActivationEpoch())
  }
}

// Self-accept so editing this module (or a fan-out that lands here) is an
// in-place hot update instead of a full page reload — the live sockets in `g`
// survive the swap. Dev-only: production strips import.meta.hot.
if (import.meta.hot) {
  import.meta.hot.accept()
}
