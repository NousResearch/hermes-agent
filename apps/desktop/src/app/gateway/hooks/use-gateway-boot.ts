import {
  type GatewayEvent,
  isGatewayReauthRequired,
  isGatewayWebSocketUrl,
  isStableOpen,
  JSON_RPC_METHOD_NOT_FOUND,
  LOCAL_CONNECTION_ID,
  probeGatewayLiveness,
  reconnectBackoffDelayMs
} from '@hermes/shared'
import { batch } from 'nanostores'
import { useEffect, useRef, useState } from 'react'

import { canonicalOwnerProfile } from '@/api/canonical-protocol'
import { createGatewayEventDedupe } from '@/app/gateway/gateway-event-dedupe'
import { reportStartupLatency } from '@/app/gateway/report-startup-latency'
import { routeSessionId } from '@/app/routes'
import { shouldApplyPostBootProgressError } from '@/components/boot-failure-reauth'
import type { DesktopBootProgress, HermesConnection, HermesWindowState } from '@/global'
import { HermesGateway } from '@/hermes'
import { translateNow } from '@/i18n'
import { bootStepCopy } from '@/lib/boot-copy'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { desktopDefaultCwd } from '@/lib/desktop-fs'
import { resolveDesktopGatewayWsUrl } from '@/lib/gateway-ws-url'
import { hostHas } from '@/lib/host-capabilities'
import { browserLaunchProfile } from '@/lib/platform'
import {
  BACKEND_BOOT_WAIT_TIMEOUT_MS,
  RECONNECT_ATTEMPT_TIMEOUT_MS,
  withPausableTimeout,
  withTimeout
} from '@/lib/with-timeout'
import {
  $desktopBoot,
  applyDesktopBootProgress,
  applyDesktopUpdateHold,
  completeDesktopBoot,
  failDesktopBoot,
  markDesktopBootSessionsLoaded,
  registerBootRetry,
  resumeDesktopBootForRetry,
  setDesktopBootStep
} from '@/store/boot'
import { resetBackgroundPollingGuard } from '@/store/composer-status'
import { warnIfBackendNeedsAttention } from '@/store/config-issues-warning'
import { primaryWireSource, recordConnectionWire } from '@/store/connection-wire'
import { noteBackendDrop, noteBackendExited } from '@/store/desktop-metrics'
import {
  $gateway,
  activeGateway,
  activeGatewayConnectionId,
  closeLegacySecondaryGateways,
  closeSecondaryGateways,
  configureGatewayRegistry,
  dispatchPrimaryServerRequest,
  disposeSecondariesForConnection,
  ensureActiveGatewayOpen,
  ensureGatewayForProfile,
  gatewayActivationEpoch,
  isActivePrimary,
  primaryGatewayProfile,
  pruneSecondaryGateways,
  reconnectSecondaryGateways,
  reportPrimaryGatewayState,
  type ScopedServerRequest,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import { liveSecondaryConnectionIds, liveSecondaryGatewayScopes } from '@/store/gateway-live-secondaries'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import {
  type GatewayReconnectOptions,
  reconnectGateway,
  registerGatewayReconnect,
  registerPrimaryGatewayRecovery
} from '@/store/gateway-reconnect'
import { primaryDialTarget } from '@/store/gateway-registry-state'
import {
  $gatewaySwitching,
  beginGatewaySwitch,
  endGatewaySwitch,
  isCurrentGatewaySwitch,
  registerGatewaySwitchLifecycle
} from '@/store/gateway-switch'
import { forgetItemIndexOwner } from '@/store/item-index'
import { watchLocalRuntimeJobs } from '@/store/local-runtime-jobs'
import { notify, notifyError, RECOVERY_ACTIONS } from '@/store/notifications'
import { startPresenceReporter } from '@/store/presence'
import {
  $activeGatewayProfile,
  currentProfileSelectionRevision,
  ensureGatewayProfile,
  foregroundShows,
  normalizeProfileKey,
  refreshActiveProfile
} from '@/store/profile'
import { requestBackendRestart } from '@/store/recovery-requests'
import {
  $activeSessionId,
  $connection,
  $currentCwd,
  $gatewayState,
  $selectedStoredSessionId,
  $sessions,
  ensureDefaultWorkspaceCwd,
  forgetSessionOwnerHintsForConnection,
  setConnection,
  setCurrentBranch,
  setCurrentCwd,
  setSessionsLoading
} from '@/store/session'
import { stampSecondaryProfileOwner } from '@/store/session-event-provenance'
import {
  $attentionSessionIds,
  $sessionOwnerHoldRevision,
  $sessionTiles,
  $workingSessionIds,
  foregroundSessionScopes,
  forgetProfileOnlyRuntimeOwners,
  liveSessionScopes,
  openTileGatewayScopes,
  reconcileBusyStatesOnReconnect,
  recordSessionEventScope,
  resetTileRuntimeBindings
} from '@/store/session-states'
import { isPeerInstanceWindow, relayedWindowOwnerRoute, windowProfileOverride } from '@/store/windows'

import { sshGatewayAttachErrorKind } from '../../../../../shared/src/ssh-gateway-attach-errors'

import * as cloudPrimary from './cloud-primary'
import { stashGatewaySurvivor, survivorIsStale, takeGatewaySurvivor } from './gateway-hmr-survivor'
import { createPrimaryReauthState } from './primary-reauth-notice'
import { fetchPrimaryRouteConnection, syncMovedPrimaryConnection } from './primary-reconnect-route'
import { createReconnectGate } from './reconnect-gate'
import { redialMovedProfile } from './redial-moved-profile'
import { restoreSameBackendTranscript, snapshotOpenChat } from './same-backend-transcript'
import { useConnectionsRegistry } from './use-connections-registry'
import { useDefaultProfilePreference } from './use-default-profile-preference'
import { useLauncherTransitions } from './use-launcher-transitions'
import {
  createPrimaryRecoveryHandler,
  createWakeRecovery,
  joinInFlightPrimaryReconnect,
  type LivenessProbeOutcome,
  type ReconnectAttemptSource,
  revalidateGatewayDescriptor,
  userWakeOpts,
  type WakeSignalSource
} from './wake-recovery'
import { type BootStage, decideBootRetry, mintBootGatewayWsUrl } from './webapp-boot-mint-retry'

// After the reconnect loop has been failing for this long, raise a NON-blocking
// warning toast. Full-screen BootFailureOverlay used to lock the user out of
// reading/drafting for the whole blip even though the transcript is still on
// screen underneath. Confirmed reauth still escalates to the overlay (Sign in
// is required). Time-based (not attempt-count) because full-jitter backoff
// makes attempt counts a meaningless clock.
//
// 5 minutes (not the historical ~45s) so brief transport weather — ticket mint
// flaps, sleep/wake, Wi‑Fi blips that self-heal in 1–3 minutes — never even
// toast. Chat stays readable/draftable the whole time either way.
const RECONNECT_ESCALATE_AFTER_MS = 300_000

// Bound for the sleep/wake liveness probe (see reconnectNow): long enough to
// ride out a busy-but-healthy backend's scheduling jitter, short enough that a
// half-open socket fails fast instead of hanging the wake path. Independent of
// PROMPT_SUBMIT_REQUEST_TIMEOUT_MS (30 min) — that long timeout is correct for
// an in-flight turn, but must never be what a dead connection burns. A probe
// TIMEOUT alone no longer tears the socket down mid-turn (#95327): while a
// turn is in flight the first timeout defers behind one bounded re-probe, so
// only a STREAK of unanswered pings rebuilds the transport.

// Renderer twin of the main process's POWER_RESUME_REVALIDATION_HOLDOFF_MS:
// forced wake reconnects (online / power resume) are coalesced into one per
// window instead of tearing down every secondary socket on each signal (#94769).
const WAKE_RECONNECT_HOLDOFF_MS = 15_000

// Bounded self-heal for a failed REMOTE boot (#82679): main classifies every
// fault it can see (via getBootProgress().retryable); the renderer adds the one
// it cannot — a valid remote WebSocket dial that fails before becoming usable.
// The renderer re-attempts the whole boot with the same full-jitter backoff the
// post-boot reconnect loop uses, up to this many attempts. Retries are bounded
// and end in the real recovery affordance (the boot-failure overlay with
// Retry / Settings), never an infinite spinner. Local failures and confirmed
// reauth rejections never enter this loop.
const BOOT_RETRY_MAX_ATTEMPTS = 5
// Base delay for boot retries. Deliberately slower than the socket reconnect
// loop's 300ms: each attempt may rebuild an SSH master + remote dashboard.
const BOOT_RETRY_BASE_DELAY_MS = 2_000

/** Registry identity whose runtimes died with the primary connection. */
export function primaryRuntimeConnectionId(connection: Pick<HermesConnection, 'connectionId' | 'mode'>): null | string {
  const connectionId = connection.connectionId?.trim()

  if (connectionId) {
    return connectionId
  }

  return connection.mode === 'local' ? 'local' : null
}

/**
 * Open a Webapp tab on the profile it was loaded for, the way a live switch reaches it. The tab's one
 * socket answers for the profile its gateway runs as (`primary`) when a request names none, as its REST
 * does; any other profile rides that socket with `profile` on every request. So the tab's `?profile=`
 * (which a live switch keeps current, so a reload lands where the user was), else on a cold boot the
 * origin's saved default, is selected on top of the primary instead of becoming it.
 */
async function openWebappTabProfile(desktop: Window['hermesDesktop'], primary: string, startup: boolean) {
  const profile = browserDraftOwnerFromHash()
    ? null
    : (windowProfileOverride() ??
      (startup && !isPeerInstanceWindow() && !routeSessionId(window.location.hash.replace(/^#/, ''))
        ? (await desktop.profile?.getDefault?.())?.profile?.trim()
        : null))

  if (!profile || normalizeProfileKey(profile) === primary) {
    return
  }

  // A stale link or bookmark can name a profile this gateway no longer has or does not serve: stay on its own.
  const routes = await desktop.getProfileRoutes?.([profile]).catch(() => null)

  if (routes && !routes.some(route => normalizeProfileKey(route.profile) === normalizeProfileKey(profile))) {
    console.warn(
      `[gateway] this gateway has no profile "${profile}" or does not serve it; this tab stays on "${primary}"`
    )
    await desktop.profile?.remember?.(primary)

    return
  }

  try {
    await ensureGatewayProfile(profile)
    // As a live switch does: the address names the profile the tab is on, so a reload lands here and
    // files and the terminal, which fall back to the address's profile, follow it.
    await desktop.profile?.remember?.(normalizeProfileKey(profile))
  } catch (error) {
    console.warn('[gateway] could not open this tab on profile "%s"; it stays on "%s"', profile, primary, error)
  }
}

// A freshly spawned backend can block its event loop for 15-30s while it
// connects MCP servers and discovers plugins, so a single initial connect
// attempt races backend cold-start and loses intermittently — the renderer
// surfaced "Could not connect to Hermes gateway" even though the backend
// became healthy moments later (#49645). Retry the initial dial, re-minting
// the WS URL on every attempt (OAuth tickets are single-use), instead of
// failing the whole boot on the first transport error. Reauth failures
// propagate immediately: more attempts with a dead ticket can never
// succeed. Exported for tests.
export async function connectInitialGateway({
  attempts = 8,
  connect,
  delayMs = 3_000,
  initialUrl,
  isCancelled
}: {
  attempts?: number
  connect: (wsUrl?: string) => Promise<void>
  delayMs?: number
  /** URL already minted at the boot boundary; used for the first attempt so the mint count stays observable. */
  initialUrl?: string
  isCancelled: () => boolean
}): Promise<void> {
  let lastConnectError: unknown = null

  for (let attempt = 0; attempt < attempts && !isCancelled(); attempt += 1) {
    try {
      await connect(attempt === 0 ? initialUrl : undefined)
      lastConnectError = null

      break
    } catch (err) {
      if (isGatewayReauthRequired(err)) {
        throw err
      }

      lastConnectError = err

      if (attempt < attempts - 1) {
        await new Promise(resolve => setTimeout(resolve, delayMs))
      }
    }
  }

  if (lastConnectError) {
    throw lastConnectError
  }
}

interface GatewayBootOptions {
  beforeConnectionSwitch: () => void
  handleGatewayEvent: (event: GatewayEvent) => void
  /** Server→client request from any registry socket; false = no handler (the channel answers -32601). */
  handleServerRequest: (request: ScopedServerRequest) => boolean
  onConnectionReady: (
    connection: Awaited<ReturnType<NonNullable<typeof window.hermesDesktop>['getConnection']>> | null
  ) => void
  onGatewayReady: (gateway: HermesGateway | null) => void
  refreshHermesConfig: (force?: boolean, shouldPublish?: () => boolean) => Promise<void>
  refreshSessions: (shouldPublish?: () => boolean) => Promise<void>
}

/** A registered gateway on another machine, not this computer's own backend ("This device"). */
function isOtherGateway(connection: HermesConnection | null): boolean {
  return Boolean(
    connection?.registryScoped && connection.connectionId && connection.connectionId !== LOCAL_CONNECTION_ID
  )
}

export function useGatewayBoot({
  beforeConnectionSwitch,
  handleGatewayEvent,
  handleServerRequest,
  onConnectionReady,
  onGatewayReady,
  refreshHermesConfig,
  refreshSessions
}: GatewayBootOptions) {
  useDefaultProfilePreference()
  useConnectionsRegistry()

  const callbacksRef = useRef({
    beforeConnectionSwitch,
    handleGatewayEvent,
    handleServerRequest,
    onConnectionReady,
    onGatewayReady,
    refreshHermesConfig,
    refreshSessions
  })

  callbacksRef.current = {
    beforeConnectionSwitch,
    handleGatewayEvent,
    handleServerRequest,
    onConnectionReady,
    onGatewayReady,
    refreshHermesConfig,
    refreshSessions
  }

  useLauncherTransitions()

  // One presence reporter per window, beside the connection it reports on; it never renders.
  useEffect(() => startPresenceReporter(), [])

  const [bootNonce, setBootNonce] = useState(0)

  useEffect(() => registerBootRetry(() => setBootNonce(n => n + 1)), [])

  useEffect(() => {
    let cancelled = false
    const bootAbort = new AbortController()
    const desktop = window.hermesDesktop

    // The newest window-state IPC (fullscreen / traffic-light position). Main
    // snapshots the chrome state into each descriptor at mint time, so a
    // toggle after the mint — one that landed while no connection was
    // published (#108641), or before an older descriptor is re-published (the
    // primary's, on returning to it) — is newer than the snapshot. Every
    // publish overlays it; a descriptor minted later already carries it.
    let latestWindowState: HermesWindowState | null = null

    const publish = (next: HermesConnection | null) => {
      if (next && latestWindowState) {
        next = { ...next, ...latestWindowState }
      }

      callbacksRef.current.onConnectionReady(next)
      setConnection(next)
      desktop?.setActiveConnectionRoute?.(
        next
          ? {
              connectionId: next.connectionId ?? null,
              profile: next.profile,
              registryScoped: next.registryScoped === true
            }
          : null
      )
    }

    if (!desktop) {
      failDesktopBoot('Desktop IPC bridge is unavailable.')
      setSessionsLoading(false)

      return () => void (cancelled = true)
    }

    // A Settings apply (softSwitch below) commits through beginGatewaySwitch(),
    // which runs this window's machine-context reset (#93937).
    const offSwitchLifecycle = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: () => callbacksRef.current.beforeConnectionSwitch(),
      refreshSessions: shouldPublish => callbacksRef.current.refreshSessions(shouldPublish)
    })

    // --- Reconnect-after-sleep machinery -------------------------------------
    // macOS sleep silently drops the renderer's WebSocket. The backend Python
    // process keeps running, but nothing re-opened the socket on wake, so the
    // composer stayed disabled forever on "Starting Hermes...". Once the
    // initial boot succeeds we treat any non-open state as recoverable and
    // reconnect with backoff, and we nudge a reconnect on the OS/browser
    // signals that fire around wake (power resume, network online, the window
    // becoming visible).
    let primaryConnection: HermesConnection | null = null
    // Bumped whenever the primary route is recorded, so a reconnect whose
    // lookup started before a boot/connection apply cannot re-own the primary.
    let primaryRouteRevision = 0

    // `profile`: the profile the primary serves on `connection` when the record
    // may re-home it, so the request scope moves to that pair in one frame.
    const recordPrimaryConnection = (connection: HermesConnection, profile?: string) => {
      primaryConnection = connection
      primaryRouteRevision += 1
      setPrimaryGatewayConnection(connection, profile)
    }

    let bootCompleted = false
    let initialDialCompleted = false
    // The other way a cold boot concludes. Main keeps startHermes() available
    // after the renderer gave up, and every later getConnection() caller
    // re-enters it, replaying `backend.resolve` (running:true) then
    // `backend.remote` (error:null) onto a renderer whose boot is over. Without
    // this latch each replay hid BootFailureOverlay for the whole readiness
    // wait (#112899). Cleared wherever a FRESH boot lifecycle starts: a soft
    // switch and the renderer's own bounded retry (#82679).
    let bootFailed = false
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null
    let reconnectAttempt = 0
    // Wall-clock of the current socket's 'open'; null while not open.
    // reconnectAttempt, reconnectFailingSince and escalated reset only once an
    // open proves stable (isStableOpen), judged when the socket closes.
    let openedAt: number | null = null
    // Why the next post-open close happens, when this hook closes the socket itself
    // (friction telemetry): a liveness timeout is a real drop, a manual reconnect is not.
    let ownCloseReason: 'manual' | 'timeout' | null = null
    // Wall-clock start of the current disconnect episode (first failed
    // reconnect attempt); null while healthy. Drives the time-based
    // escalation below. Reset on a stable open or a manual/wake reconnect.
    let reconnectFailingSince: number | null = null
    const reconnectGate = createReconnectGate()
    // After boot, a primary auth failure must not cover a healthy secondary.
    const primaryReauth = createPrimaryReauthState({
      isBootCompleted: () => bootCompleted,
      isCancelled: () => cancelled,
      markBootCompleted: () => {
        bootCompleted = true
      }
    })

    // Raised once the reconnect loop has been failing for
    // RECONNECT_ESCALATE_AFTER_MS so we fire a single non-blocking toast.
    // Reset together with the backoff counters: on a STABLE open (isStableOpen)
    // or a manual/wake-driven reconnect — never on a bare 'open' that dies.
    let escalated = false

    const resetReconnectBackoff = () => {
      reconnectAttempt = 0
      reconnectFailingSince = null
      escalated = false
    }

    // Bounded automatic boot retry for transient REMOTE failures (#82679).
    let bootRetryAttempt = 0
    let bootAttemptSeq = 0 // bumped per boot attempt, its failure, a soft switch: stale reads stop publishing
    let bootAttemptStartedAt: number | null = null
    let bootRetryTimer: ReturnType<typeof setTimeout> | null = null

    const clearBootRetryTimer = () => {
      if (bootRetryTimer !== null) {
        clearTimeout(bootRetryTimer)
        bootRetryTimer = null
      }
    }

    // Whether the failed boot is a TRANSIENT remote fault main marked as
    // retryable (dropped SSH/HTTP registered connection, mint timeout).
    // Local failures and confirmed reauth rejections come back false and go
    // straight to the recovery overlay.
    const bootFailureIsRetryable = async (): Promise<boolean> => {
      try {
        const snapshot = await desktop.getBootProgress()

        return snapshot?.retryable === true
      } catch {
        return false
      }
    }

    // Wrap the live getter in a call so TS control-flow analysis doesn't narrow
    // `connectionState` to a constant across the early-return guards (the state
    // genuinely changes between reads).
    const gatewayOpen = () => gateway.connectionState === 'open'

    const clearReconnectTimer = () => {
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer)
        reconnectTimer = null
      }
    }

    const wakeRecovery = createWakeRecovery({
      canProbe: () => !cancelled && bootCompleted && gatewayOpen() && !$gatewaySwitching.get(),
      canReconnect: source => !cancelled && (source === 'manual' || !gateway.signedOut) && !primaryReauth.getError() && !gatewayOpen() && !$gatewaySwitching.get(),
      getWorkingSessionCount: () => $workingSessionIds.get().length,
      onReprobeForceClose: () => {
        ownCloseReason = 'timeout'
        gateway.close('wake re-probe: liveness force-close')
      },
      probe: () => probeGatewayLiveness(gateway)
    })

    const attemptReconnect = async (
      manual?: { profile: string; activationEpoch: number },
      source: ReconnectAttemptSource = 'backoff',
      opts?: { forceRevalidate?: boolean }
    ) => {
      const attempt = wakeRecovery.beginReconnectAttempt(source)

      if (!attempt) {
        return
      }

      // The Cloud row THIS attempt dials (the socket's own route), fixed now: a foreground secondary
      // or a later route must never receive its answer.
      const dialedRow = cloudPrimary.cloudPrimaryRowId()
      const answeredRow = () => (wakeRecovery.isRouteCurrent(attempt) ? dialedRow : null)
      let refreshRevision: number | null = null
      const refreshConfigIfStale = reconnectGate.beginDial()

      try {
        // Drop a stale REMOTE backend cache before re-dialing. After sleep/wake a
        // remote backend can become unreachable, but it has no child process
        // whose 'exit' would clear the main process's cached descriptor — without
        // this the renderer re-dials the same dead endpoint forever and stays on
        // "Starting Hermes…". The probe is a no-op for a healthy or local backend.
        // Bounded like the two awaits below: a wedged revalidation (#93454) is
        // the specific hang this loop must survive, not just a rejection.
        await reconnectGate.reprobe(opts?.forceRevalidate, () =>
          withTimeout(
            revalidateGatewayDescriptor(desktop.revalidateConnection, {
              connectionId: primaryConnection?.connectionId ?? activeGatewayConnectionId(),
              force: opts?.forceRevalidate,
              primary: true
            }),
            RECONNECT_ATTEMPT_TIMEOUT_MS,
            'Timed out revalidating the gateway connection'
          ).catch(() => undefined)
        )

        // Reconnect the socket's own route, not main's mutable foreground route.
        // Profile-less resolution remains intentional for boot/connection apply.
        // A registry primary needs both identity fields; a legacy primary uses
        // its explicit profile so a foreground secondary cannot retarget it.
        const lookupRevision = primaryRouteRevision

        const budget = cloudPrimary.primaryAttemptClock(source)

        const fetchPrimaryConnection = () =>
          fetchPrimaryRouteConnection(desktop, primaryConnection, userWakeOpts(source))

        let conn = await withTimeout(fetchPrimaryConnection(), budget(), 'Timed out reconnecting to Hermes backend')

        // A boot/connection apply that recorded a newer primary route during
        // the lookup owns the socket; recording, publishing or dialing the old
        // route would undo it and pin later reconnects to the old gateway.
        if (cancelled || lookupRevision !== primaryRouteRevision) {
          return
        }

        recordPrimaryConnection(conn)
        let dialRevision = primaryRouteRevision

        // Only publish the primary descriptor when the primary is active.
        // Otherwise a background-profile view would inherit the primary's
        // mode/baseUrl and break image.attach / fs / media routing (#46651).
        if (isActivePrimary()) {
          publish(conn)
        }

        // Re-mint the WS URL before reconnecting. OAuth tickets are single-use
        // with a short TTL, so the ticket baked into the cached conn.wsUrl is
        // dead on every reconnect after the initial boot — reusing it surfaces
        // as an opaque "Could not connect to Hermes gateway". resolveGatewayWsUrl
        // mints a fresh ticket rather than connecting with a stale one. An
        // explicit auth rejection asks for sign-in; transport failures stay in
        // this reconnect loop. For local/token gateways the URL carries a
        // long-lived token and the re-mint is a cheap no-op.
        const wsUrl = await withTimeout(
          cloudPrimary.wakingPrimary(source, resolveDesktopGatewayWsUrl(desktop, conn, userWakeOpts(source))),
          budget(),
          'Timed out re-minting the gateway WebSocket URL'
        )

        // Same fence after the mint: an apply that landed while the ticket was
        // in flight owns the socket, and its socket may already have dropped.
        if (cancelled || dialRevision !== primaryRouteRevision) {
          return
        }

        // A restarted local canonical gateway listens on a new loopback port:
        // minting above re-ensured main's descriptor, so re-read and publish it
        // when the minted origin moved (#162473).
        conn = await syncMovedPrimaryConnection({
          budget,
          conn,
          fetchPrimaryConnection,
          isCurrent: () => !cancelled && dialRevision === primaryRouteRevision,
          onRefreshed: refreshed => {
            recordPrimaryConnection(refreshed)
            dialRevision = primaryRouteRevision
            if (isActivePrimary()) {
              publish(refreshed)
            }
          },
          wsUrl
        })

        if (cancelled || dialRevision !== primaryRouteRevision) {
          return
        }

        await gateway.connect(wsUrl)

        if (cancelled) {
          return
        }

        // A respawned backend re-mints (recycles) runtime ids, so any tile's
        // bound runtime id is now stale — drop them so each tile re-resumes.
        // A legacy remote primary has no registry identity to scope by; fall
        // back to preserving only Bot runtimes owned by provably-live
        // secondaries so the restarted backend's own tiles still rebind.
        const primaryConnectionId = primaryRuntimeConnectionId(conn)
        resetTileRuntimeBindings(
          manual && primaryConnectionId
            ? { connectionId: primaryConnectionId, profile: manual.profile }
            : (primaryConnectionId ?? { liveConnectionIds: liveSecondaryConnectionIds() })
        )
        // The status-stack poll guard latches session ids the OLD runtime
        // reported gone (4001). A respawned backend re-mints runtimes, so
        // those ids may be live again after re-resume — clear the latch with
        // the same lifetime as the runtime bindings it shadows.
        resetBackgroundPollingGuard()

        // Same staleness, other half: pre-reconnect busy flags are keyed by
        // those dead runtime ids and would never receive their terminal
        // busy:false — clear them or the sidebar running arc lies forever
        // (#53902/#73082). A genuinely live turn re-asserts busy on its next
        // post-reconnect event.
        // A manual retry may finish after the user has moved to another route.
        if (!manual || (isActivePrimary() && gatewayActivationEpoch() === manual.activationEpoch)) {
          reconcileBusyStatesOnReconnect(
            primaryConnectionId
              ? { connectionId: primaryConnectionId, liveSecondaryScopes: liveSecondaryGatewayScopes(), primary: true }
              : undefined
          )
          refreshRevision = dialRevision
        }

        cloudPrimary.notePrimaryDialOutcome(null, answeredRow())
        wakeRecovery.settleReconnectDial(attempt, { connected: true, reauthError: null })
      } catch (err) {
        const reauthError = wakeRecovery.isRouteCurrent(attempt) ? primaryReauth.recordFailure(err) : null
        cloudPrimary.notePrimaryDialOutcome(err, answeredRow())
        wakeRecovery.settleReconnectDial(attempt, { connected: false, reauthError })
      } finally {
        // A Cloud primary's real failure waits on the user (its reason shown); no background redial.
        const retryAction = cloudPrimary.retryUnlessWaitingOnUser(
          wakeRecovery.finishReconnectAttempt(attempt),
          dialedRow
        )

        if (retryAction !== 'none') {
          if (reconnectFailingSince === null) {
            reconnectFailingSince = Date.now()
          }

          if (Date.now() - reconnectFailingSince >= RECONNECT_ESCALATE_AFTER_MS && !escalated) {
            escalated = true
            // Non-blocking: chat stays readable/draftable while we keep retrying.
            // Settings / Gateway menu remain reachable without a modal lockout.
            notify({
              kind: 'warning',
              title: translateNow('boot.errors.gatewayConnectionLost'),
              message: translateNow('boot.errors.gatewayConnectionLostDetail'),
              durationMs: 0,
              action: {
                label: translateNow('boot.errors.reconnectNow'),
                onClick: () => void reconnectGateway().catch(() => undefined)
              },
              secondaryAction: RECOVERY_ACTIONS.openGateways()
            })
          }

          if (retryAction === 'prompt') {
            clearReconnectTimer()
            void attemptReconnect(manual, 'wake')
          } else {
            scheduleReconnect(manual)
          }
        }
      }

      if (refreshRevision !== null) {
        const shouldPublish = () => !cancelled && primaryRouteRevision === refreshRevision

        await Promise.all([
          refreshConfigIfStale(RECONNECT_ATTEMPT_TIMEOUT_MS, () =>
            callbacksRef.current.refreshHermesConfig(false, shouldPublish)
          ).catch(() => undefined),
          callbacksRef.current.refreshSessions().catch(() => undefined)
        ])
      }
    }

    function scheduleReconnect(manual?: { profile: string; activationEpoch: number }) {
      if (
        cancelled ||
        gateway.signedOut || primaryReauth.getError() ||
        wakeRecovery.isReconnecting() ||
        reconnectTimer !== null ||
        gatewayOpen() ||
        $gatewaySwitching.get()
      ) {
        return
      }

      // Full-jitter exponential backoff (300ms base, 15s cap) so a gateway
      // restart doesn't get redialed by every desktop client in lockstep —
      // an immediate-retry reconnect storm can exhaust the gateway's file
      // descriptors while it's still coming back up.
      const delay = reconnectBackoffDelayMs(reconnectAttempt)
      reconnectAttempt += 1
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null
        void attemptReconnect(manual, 'backoff')
      }, delay)
    }

    const reconnectNow = async ({
      forceOpenSocket = false,
      source = 'focus'
    }: { forceOpenSocket?: boolean; source?: WakeSignalSource } = {}) => {
      if (cancelled || !bootCompleted || $gatewaySwitching.get()) {
        return
      }

      clearReconnectTimer()
      resetReconnectBackoff()
      reconnectSecondaryGateways({ forceOpenSockets: forceOpenSocket })

      if (!gatewayOpen()) {
        if (wakeRecovery.isReconnecting()) {
          wakeRecovery.noteWakeWhileReconnecting(source)

          return
        }

        await attemptReconnect(undefined, 'wake')

        return
      }

      const outcome = await wakeRecovery.probeLiveness()

      if (outcome.status === 'dead' && wakeRecovery.consumeForceClose(outcome.token)) {
        ownCloseReason = 'timeout'
        gateway.close('wake probe: liveness force-close')
      }
    }

    // Adopt the profile the primary (window) backend booted as, so same-profile
    // resumes are no-op swaps and reconnects target the right backend.
    // Best-effort: a missing preference means "default". Shared by boot + soft
    // switch.
    //
    // Helper windows (the HUD) can carry an explicit profile override in their
    // URL: the HUD is opened ON a conversation, and when that conversation
    // belongs to a non-primary profile, adopting the primary here resolves the
    // session id against the wrong backend — the HUD then falls back to the
    // default profile's last session (#82285). The override wins over the
    // stored preference; absent, behavior is unchanged.
    async function getWindowBackend(startup = false): Promise<HermesConnection> {
      // Webapp: a secondary session pop-out or relayed agent peer window targets
      // a relayed saved gateway; every other tab uses the serving gateway's socket.
      if (hostHas('servingOriginConnection')) {
        const relayed = relayedWindowOwnerRoute()

        if (relayed && relayed.connectionId !== LOCAL_CONNECTION_ID) {
          if (!desktop.getConnectionFor) {
            throw new Error(`No connection with id "${relayed.connectionId}"`)
          }

          // The window the user opened onto it (`startup`) is their open: it may wake the machine.
          return desktop.getConnectionFor({ ...relayed, ...(startup && { wake: true }) })
        }

        return desktop.getConnection()
      }

      const profile = windowProfileOverride()
      const peer = isPeerInstanceWindow()

      const route = profile
        ? { profile, connectionId: new URLSearchParams(window.location.search).get('connectionId') }
        : startup && !peer
          ? await desktop.profile?.getDefault?.()
          : null

      // Initial registry publication can precede boot. Resolve captured launch
      // intent explicitly rather than through that still-initializing mirror.
      if (route?.connectionId && desktop.getConnectionFor) {
        return desktop.getConnectionFor(cloudPrimary.startupRoute(route, startup))
      }

      return desktop.getConnection(route?.profile ?? undefined)
    }

    // The resolved descriptor reflects the explicit startup default. The
    // legacy profile.get preference only remembers the last workspace used.
    // A Webapp tab's primary is the profile its gateway runs as, except when a
    // secondary pop-out boots directly onto a relayed saved gateway.
    function primaryProfileOverride(connection: HermesConnection): null | string | undefined {
      return hostHas('servingOriginConnection') && !isOtherGateway(connection)
        ? browserLaunchProfile()
        : (windowProfileOverride() ?? connection.profile)
    }

    // The bare profile `connection`'s primary serves. Looked up BEFORE the
    // connection is recorded, so the request scope never pairs the new machine
    // with the previous primary's profile across the ticket/connect awaits.
    async function lookupPrimaryProfile(connection: HermesConnection): Promise<string> {
      const override = primaryProfileOverride(connection)

      return normalizeProfileKey(override ?? (await desktop.profile?.get?.())?.profile ?? '')
    }

    async function adoptPrimaryProfile(
      connection: HermesConnection,
      profileLookup: Promise<string>,
      selectionRevision: number,
      shouldPublish: () => boolean = () => true,
      startup = false
    ): Promise<boolean> {
      const webapp = hostHas('servingOriginConnection') && !isOtherGateway(connection)

      try {
        const key = await profileLookup

        if (!shouldPublish()) {
          return false
        }

        // A profile the user picked after this boot/apply started is newer
        // intent than the primary adoption (T19, #134889): record the primary
        // socket, but leave the active route and the profile atom — which
        // scopes the session list refreshed next — on the user's pick.
        const userPicked = currentProfileSelectionRevision() !== selectionRevision

        if (!userPicked) {
          $activeGatewayProfile.set(key)
        }

        setPrimaryGateway(gateway, key)

        if (!userPicked) {
          void ensureGatewayForProfile(key)
        }

        if (webapp && !userPicked) {
          await openWebappTabProfile(desktop, key, startup)
        }
      } catch {
        if (!shouldPublish()) {
          return false
        }

        if (currentProfileSelectionRevision() === selectionRevision) {
          $activeGatewayProfile.set(normalizeProfileKey(primaryProfileOverride(connection)))
        }
      }

      return true
    }

    // Seed the working dir from the backend default on a fresh view (nothing
    // open yet). Shared by boot + soft switch.
    async function seedDefaultCwd(shouldPublish: () => boolean = () => true) {
      await ensureDefaultWorkspaceCwd(shouldPublish)

      if (!shouldPublish()) {
        return
      }

      const remoteDefault = await desktopDefaultCwd().catch(() => null)

      if (shouldPublish() && remoteDefault?.cwd && !$activeSessionId.get() && !$currentCwd.get()) {
        setCurrentCwd(remoteDefault.cwd)
        setCurrentBranch(remoteDefault.branch || '')
      }
    }

    const redialPrimaryInPlace = async (profile: string): Promise<boolean> => {
      // The window's primary profile moved; main already retired its backend.
      // Redial the primary socket the way a manual reconnect does: the session
      // lists, the open chat and the shown profile stay. False while booting,
      // during a switch, or for a registry-scoped primary.
      if (!bootCompleted || $gatewaySwitching.get() || primaryConnection?.registryScoped) {
        return false
      }

      // A reconnect still looking up the OLD route drops it and looks again.
      primaryRouteRevision += 1
      primaryReauth.clear()
      wakeRecovery.noteRouteChange()
      ownCloseReason = 'manual'
      gateway.close('route change: primary profile moved')
      clearReconnectTimer()
      resetReconnectBackoff()

      if (wakeRecovery.isReconnecting()) {
        return true
      }

      const shown = normalizeProfileKey($activeGatewayProfile.get())

      await attemptReconnect({ profile: shown, activationEpoch: gatewayActivationEpoch() }, 'manual')

      // A profile still shown THROUGH the primary socket (the shared host
      // backend) resolves its own route again now that the primary moved.
      if (!cancelled && shown !== profile && (await foregroundShows(shown)) && isActivePrimary()) {
        await ensureGatewayProfile(shown).catch(error => {
          console.warn(`[gateway] redial of "${shown}" after "${profile}" moved failed`, error)
        })
      }

      return true
    }

    // Soft gateway-mode apply: main tore down the primary without reloading.
    // Wipe session lists so skeletons retrigger, then re-dial in place.
    const softSwitch = async (detail?: { profile?: string }) => {
      if (cancelled) {
        return
      }

      // Only one profile's backend moved. Any other apply raises its switch
      // barrier in this same tick.
      if (
        detail?.profile &&
        (await redialMovedProfile(
          normalizeProfileKey(detail.profile),
          redialPrimaryInPlace,
          isOtherGateway(primaryConnection),
          () => cancelled
        ))
      ) {
        return
      }

      let switchToken: null | ReturnType<typeof beginGatewaySwitch> = null
      const previousProfile = normalizeProfileKey($activeGatewayProfile.get())
      const openChat = snapshotOpenChat()
      try {
        // Barrier up + machine-context reset + session wipe, in one synchronous
        // step — the shared commit point of every connection switch. Keep this
        // inside the error boundary: lifecycle/wipe setup can throw before a
        // token is returned and must follow the normal boot-failure path.
        switchToken = beginGatewaySwitch()
        const ownsSwitch = () => !cancelled && switchToken !== null && isCurrentGatewaySwitch(switchToken)
        clearReconnectTimer()
        clearBootRetryTimer()
        wakeRecovery.noteRouteChange()
        bootRetryAttempt = 0
        bootAttemptSeq += 1
        bootAttemptStartedAt = null
        resetReconnectBackoff()
        primaryReauth.clear()
        bootFailed = false

        gateway.close('route change: gateway switch')
        // The primary mode is changing, but registered v2 sources remain
        // independent gateways. Retire only legacy profile sockets whose
        // routing follows connection.json; closing every secondary here
        // detached valid registered sessions and armed ws_orphan_reap.
        closeLegacySecondaryGateways()

        // Same override rule as boot(): a profile-pinned helper window stays
        // on its pinned profile's backend across a soft switch.
        // Bounded for the same reason as attemptReconnect() (#93454): a wedged
        // main-process round-trip must not latch $gatewaySwitching stuck —
        // the `finally` below only runs once this promise settles. Uses the
        // shared backend-boot budget rather than the reconnect budget because
        // ensureBackend may cold-spawn a pooled helper backend here.
        const conn = await withTimeout(
          getWindowBackend(),
          BACKEND_BOOT_WAIT_TIMEOUT_MS,
          'Timed out reconnecting to Hermes backend'
        )

        if (!ownsSwitch()) {
          return
        }

        // A connection apply re-homes the primary: resolve the profile it
        // serves there first so connection and profile publish as one pair.
        const profileLookup = lookupPrimaryProfile(conn)
        const resolvedProfile = await profileLookup.catch(() => null)
        const primaryProfile = resolvedProfile ?? normalizeProfileKey(primaryProfileOverride(conn))

        if (!ownsSwitch()) {
          return
        }

        restoreSameBackendTranscript(primaryConnection, conn, resolvedProfile === previousProfile, openChat)
        publish(conn)
        recordPrimaryConnection(conn, primaryProfile)

        // Bounded for the same reason as attemptReconnect() (#93454): a wedged
        // ticket mint would otherwise hang the gateway switch forever.
        const wsUrl = await withTimeout(
          resolveDesktopGatewayWsUrl(desktop, conn),
          RECONNECT_ATTEMPT_TIMEOUT_MS,
          'Timed out re-minting the gateway WebSocket URL'
        )

        if (!ownsSwitch()) {
          return
        }

        await gateway.connect(wsUrl)

        if (!ownsSwitch()) {
          return
        }

        initialDialCompleted = true

        // Same shape as boot(): profile first (session scope depends on it),
        // then the independent fetches concurrently. refreshActiveProfile is
        // explicit here: the rail's $profiles still shows the PREVIOUS
        // backend's list after a connection/mode apply, and nothing else
        // re-pulls /api/profiles deterministically post-switch — leaving the
        // rail stale or (if a stale in-flight response landed) collapsed
        // (#85731). Best-effort like the rest: a failure keeps the cached
        // list rather than blanking the rail. NOT awaited: refreshProfiles
        // now carries a bounded retry chain (#70679), and switch completion
        // must not wait out backoff timers against an unhealthy backend.
        if (
          !(await adoptPrimaryProfile(
            conn,
            profileLookup,
            // A connection apply replaces the machine context wholesale, so it
            // always adopts the new primary; only cold boot defers to a pick.
            currentProfileSelectionRevision(),
            ownsSwitch
          )) ||
          !ownsSwitch()
        ) {
          return
        }

        void refreshActiveProfile().catch(() => undefined)

        await Promise.all([
          seedDefaultCwd(ownsSwitch),
          callbacksRef.current.refreshHermesConfig(false, ownsSwitch).catch(() => undefined),
          callbacksRef.current.refreshSessions(ownsSwitch).catch(() => undefined)
        ])

        if (!ownsSwitch()) {
          return
        }

        primaryReauth.finishBootOverlay()
        // Rediscover local-runtime jobs (model downloads, runtime installs)
        // that were running before a reload — the backend registry is the
        // authority; this just resumes following it.
        watchLocalRuntimeJobs()
        // A Docker/SSH terminal backend that fails its probe means shell
        // commands silently cannot run — say so once, with a way out.
        warnIfBackendNeedsAttention()
      } catch (err) {
        const mayPublishFailure =
          !cancelled && (switchToken === null ? !$gatewaySwitching.get() : isCurrentGatewaySwitch(switchToken))

        if (mayPublishFailure) {
          const message = err instanceof Error ? err.message : String(err)
          bootFailed = true
          failDesktopBoot(message, sshGatewayAttachErrorKind(err))

          // Only the current owner may lower loading. A failed begin returns no
          // token and cleans its own barrier internally; lower loading only when
          // that cleanup did not preserve a recursively-started newer switch.
          setSessionsLoading(false)

          notifyError(err, translateNow('boot.errors.desktopBootFailed'))
        }
      } finally {
        // beginGatewaySwitch cleans up internally when setup throws before
        // returning. Never use token-less teardown here: it would force down a
        // newer switch started synchronously by error recovery/notification UI.
        if (switchToken !== null) {
          endGatewaySwitch(switchToken)
        }
      }
    }

    const onBootProgress = (payload: DesktopBootProgress) => {
      if (cancelled) {
        return
      }

      // Soft switch / post-boot startHermes re-emits progress — ignore so the
      // cold-boot CONNECTING overlay stays down. A boot that ended in failure
      // is concluded too: replaying its steps would take the recovery overlay
      // back down. Post-boot errors are gated:
      // only confirmed reauth takes the full-screen recovery surface. Transient
      // ticket-mint / host-unreachable failures must stay in the reconnect loop
      // (otherwise a 1–3 min blip bricks reading/drafting behind "couldn't start").
      if ($gatewaySwitching.get() || bootCompleted || bootFailed) {
        // The blocked-update screen is not a boot step: a pool/profile backend
        // can meet a hold after the primary booted (R8 M6).
        if (payload.updateHold !== undefined) {
          applyDesktopUpdateHold(payload.updateHold)
        }

        if (payload.error && shouldApplyPostBootProgressError(payload.error)) {
          primaryReauth.setProgressError(payload.error)

          if (bootCompleted) {
            primaryReauth.sync()
          } else {
            applyDesktopBootProgress(payload)
          }
        }

        return
      }

      applyDesktopBootProgress(payload)
    }

    let bootSnapshotSuperseded = false

    const offBootProgress = desktop.onBootProgress(payload => {
      bootSnapshotSuperseded = true
      onBootProgress(payload)
    })

    void desktop
      .getBootProgress()
      .then(snapshot => {
        if (!bootSnapshotSuperseded && !gatewayOpen()) {
          onBootProgress(snapshot)
        }
      })
      .catch(() => undefined)

    if (bootNonce > 0) {
      resumeDesktopBootForRetry(translateNow('boot.steps.retryingRemoteBackend'))
    }

    setDesktopBootStep({
      phase: 'renderer.boot',
      message: bootStepCopy('startingDesktopConnection'),
      progress: 6
    })

    // HMR adoption: in a dev hot update, the previous effect instance parked its
    // still-open socket instead of closing it (see the cleanup below). Re-adopt
    // it so an edit doesn't drop the live agent session. A stale (closed) parked
    // socket is discarded and we boot fresh. No-op in production: import.meta.hot
    // is undefined there, so this folds to `null` and the whole survivor module
    // dead-code-eliminates out of the bundle.
    const survivor = import.meta.hot ? takeGatewaySurvivor() : null
    const adoptedFromHmr = Boolean(survivor && !survivorIsStale(survivor))

    if (survivor && !adoptedFromHmr) {
      // Parked socket died between edits (e.g. backend restart) — release it.
      try {
        survivor.gateway.close('dev reload: stale parked socket')
      } catch {
        // ignore
      }
    }

    // The stall probe's in-flight-work signal is the same one the primary's
    // window-lifecycle probe reads, so a busy turn keeps #95327's deferral.
    const gateway = adoptedFromHmr
      ? survivor!.gateway
      : new HermesGateway({ dialTarget: primaryDialTarget, workingSessionCount: () => $workingSessionIds.get().length })

    // Every socket this window owns (the primary below, every registry
    // secondary via onEvent) funnels through this one gate before any store
    // sees the event: two sockets to ONE backend both receive each frame of a
    // chat they joined, and handled twice a delta doubles the streaming text
    // (#120005). Keyed by the backend's own (epoch, session, seq) stamp.
    const eventDedupe = createGatewayEventDedupe()

    const deliverGatewayEvent = (event: GatewayEvent) => {
      if (!eventDedupe.admit(event)) {
        return
      }

      recordSessionEventScope(event)
      callbacksRef.current.handleGatewayEvent(event)
    }

    callbacksRef.current.onGatewayReady(gateway)
    setPrimaryGateway(gateway, survivor?.profile ?? normalizeProfileKey($activeGatewayProfile.get()))
    // Secondary (background-profile) sockets funnel into the same handler.
    // Record each event's source scope first: registry-tagged events feed the
    // (connectionId, profile) keep-set so two sources exposing the same
    // profile name (every source has a 'default') can't collide.
    configureGatewayRegistry({
      onServerRequest: request => {
        if (!callbacksRef.current.handleServerRequest(request)) {
          request.fail(JSON_RPC_METHOD_NOT_FOUND, `Hermes Desktop cannot answer ${request.method}`)
        }
      },
      // The primary socket has no secondary entry to carry registry identity.
      // Electron's published active descriptor is authoritative after boot;
      // a true legacy primary has no connectionId and remains unqualified.
      activeConnectionId: () => $connection.get()?.connectionId ?? null,
      // Every dispose path in the registry (live-work pruner AND the
      // refcount-0 request leases) spares a socket a mounted tile, the
      // primary thread or a just-created session's owner hold is bound to
      // (#93892).
      foregroundScopes: foregroundSessionScopes,
      // Defined further down the effect body; read at call time, never during boot.
      liveScopes: () => liveWorkScopes(),
      onLocalProfileRetired: forgetProfileOnlyRuntimeOwners,
      onActiveConnectionChanged: publish,
      primaryConnection: () => primaryConnection,
      // Keep $activeGatewayProfile in lockstep with the registry's OWN record
      // of which profile the active socket serves. The registry is the only
      // party that sees eviction fallbacks (connection removal,
      // profile delete → primary); before this mirror those fallbacks moved
      // the SOCKET back to the primary while the profile atom kept naming the
      // evicted bot. ensureGatewayProfile's "already active" fast path then
      // trusted the stale atom and skipped the re-swap, so every
      // session-scoped RPC for that bot went out on the primary socket — the
      // #89206 "Waking up… → retries gave up" wake failure, while the bot's
      // own backend sat healthy and idle.
      onActiveRouteChanged: profile => {
        const key = normalizeProfileKey(profile)

        if (normalizeProfileKey($activeGatewayProfile.get()) !== key) {
          $activeGatewayProfile.set(key)
        }
      },
      onEvent: deliverGatewayEvent,
      onActiveConnectionInvalidated: (fallbackProfile, invalidationEpoch) => {
        $activeGatewayProfile.set(fallbackProfile)
        // Bounded like every other getConnection() call in this file (#93454):
        // an eviction fallback (connection removal, profile delete)
        // must not latch the profile atom to a connection that never resolves
        // if the main-process IPC round-trip wedges.
        void withTimeout(
          desktop.getConnection(fallbackProfile),
          RECONNECT_ATTEMPT_TIMEOUT_MS,
          'Timed out resolving the fallback gateway connection'
        )
          .then(connection => {
            if (!cancelled && gatewayActivationEpoch() === invalidationEpoch) {
              publish(connection)
            }
          })
          .catch(() => {
            if (!cancelled && gatewayActivationEpoch() === invalidationEpoch) {
              publish(null)
            }
          })
      }
    })

    const offActiveGatewayReauth = $gateway.listen(primaryReauth.sync)
    const offActiveStateReauth = $gatewayState.listen(primaryReauth.sync)

    const offState = gateway.onState(st => {
      // Mirror to the composer only while the primary is the active profile —
      // a background secondary reconnect mustn't flip the foreground state.
      reportPrimaryGatewayState(st)

      if (st === 'open') {
        bootSnapshotSuperseded = true
        openedAt = Date.now()
        primaryReauth.clear()
        clearReconnectTimer()
        wakeRecovery.noteSocketOpen()

        // A revalidate-driven reconnect can rebuild the backend in place when the
        // cached remote was found dead, which re-drives the boot-progress overlay.
        // Unlike the initial boot, nothing calls completeDesktopBoot() afterwards,
        // so dismiss it here once we're open again — otherwise the overlay sticks
        // at ~94%. A no-op on a normal (non-rebuild) reconnect.
        if (bootCompleted) {
          completeDesktopBoot()
        }
      } else if (st === 'closed' || st === 'error') {
        wakeRecovery.noteSocketClosed()

        if (isStableOpen(openedAt)) {
          resetReconnectBackoff()
        }

        // The connected→disconnected edge after a healthy boot, not a switch or our own manual close.
        if (openedAt !== null && bootCompleted && !$gatewaySwitching.get() && ownCloseReason !== 'manual') {
          noteBackendDrop(ownCloseReason === 'timeout' ? 'timeout' : null)
        }

        reconnectGate.noteLost(openedAt !== null && ownCloseReason === null ? gateway.lastSocketClose?.code : undefined)
        ownCloseReason = null
        openedAt = null

        if (bootCompleted && !$gatewaySwitching.get()) {
          // The socket dropped after a healthy boot (typically sleep/wake). Try
          // to bring it back instead of leaving the composer stuck disabled.
          scheduleReconnect()
        }
      }
    })

    // Only a profile riding this socket can override its home profile. A
    // foreground secondary owns neither the primary's events nor its requests.
    const sourceProfileNow = () =>
      isActivePrimary() ? normalizeProfileKey($activeGatewayProfile.get()) : primaryGatewayProfile()

    const offEvent = gateway.onEvent(event => {
      const route = $primaryGatewayRoute.get()
      const descriptor = isActivePrimary() ? $connection.get() : null

      if (event.type === 'gateway.ready') {
        reconnectGate.noteReady((event.payload as { replay_epoch?: unknown } | undefined)?.replay_epoch)
        recordConnectionWire(primaryWireSource(route, descriptor), gateway.sessionWire)
      }

      const connectionId = route.connectionId ?? descriptor?.connectionId?.trim()
      const sourceProfile = canonicalOwnerProfile(event) ?? sourceProfileNow()

      const scopedEvent = {
        ...event,
        profile: sourceProfile,
        ...(connectionId ? { connectionId } : {})
      }

      // A shared host without a registry id needs the shown profile's provenance
      // for live session sync. Durable stored identity still outranks this marker.
      deliverGatewayEvent(
        descriptor?.sharedPrimary === true ? stampSecondaryProfileOwner(scopedEvent, sourceProfile) : scopedEvent
      )
    })

    // Secondary sockets reach the same handler through the registry's onServerRequest.
    const offRequest = gateway.onRequest(request => dispatchPrimaryServerRequest(request, sourceProfileNow()))

    // Wake signals: power resume (macOS/Windows), network coming back, and the
    // window regaining focus/visibility. Each nudges an immediate reconnect.
    //
    // Forced reconnects (power resume / 'online') close and redial every open
    // secondary socket. Windows fires 'online' on any interface change — VPN
    // connects, Wi-Fi blips, virtual adapter enumeration — so an unthrottled
    // handler reaped healthy sockets in bursts and the UI remounted on every
    // redial: the #94769 flicker loop. Coalesce forced wakes like the main
    // process already does for power-resume revalidation
    // (POWER_RESUME_REVALIDATION_HOLDOFF_MS): one forced reconnect per
    // holdoff window; a socket dropped in between is still picked up by the
    // ordinary close/reconnect backoff and by the non-forced focus/visibility
    // nudges below.
    let lastForcedWakeReconnectAt = 0

    const forceReconnectNow = (source: WakeSignalSource) => {
      // reconnectNow no-ops while boot is incomplete or a gateway switch is in
      // flight; stamping the holdoff then would burn the window and drop the
      // next 'online' (often the one with the network actually back), leaving
      // recovery to the backoff loops. Stamp only when it will proceed.
      if (cancelled || !bootCompleted || $gatewaySwitching.get()) {
        return
      }

      // Only the destructive half is coalesced: a second wake inside the
      // holdoff (macOS fires resume then 'online' seconds apart) still runs
      // the cheap, idempotent nudge — primary ping probe, redial of already
      // closed secondaries — without touching open sockets.
      const now = Date.now()
      const forced = now - lastForcedWakeReconnectAt >= WAKE_RECONNECT_HOLDOFF_MS

      if (forced) {
        lastForcedWakeReconnectAt = now
      }

      void reconnectNow({ forceOpenSocket: forced, source })
    }

    const offPowerResume = desktop.onPowerResume?.(() => void forceReconnectNow('power-resume'))
    const offConnectionApplied = desktop.onConnectionApplied?.(detail => void softSwitch(detail))

    const startRequestReconnect = () => {
      clearReconnectTimer()
      void attemptReconnect(undefined, 'request')
    }

    const primaryRecovery = createPrimaryRecoveryHandler({
      gateway,
      getReauthError: primaryReauth.getCauseError,
      isOpen: gatewayOpen,
      isUnavailable: () => cancelled || !initialDialCompleted || bootFailed || $gatewaySwitching.get(),
      startRequestReconnect,
      wakeRecovery
    })
    const offPrimaryRecovery = registerPrimaryGatewayRecovery(gateway, primaryRecovery)

    // Whether a restart follow-through still owes the re-dial after its probe of an open socket.
    const followThroughOwesRedial = (
      outcome: LivenessProbeOutcome,
      probed: { activationEpoch: number; profile: string }
    ): boolean => {
      if (outcome.status === 'alive' || outcome.status === 'deferred') {
        return false
      }

      if (outcome.status === 'dead' && wakeRecovery.consumeForceClose(outcome.token)) {
        ownCloseReason = 'manual'
        gateway.close('manual reconnect: liveness force-close')

        return true
      }

      if (!wakeRecovery.isRouteCurrent(outcome.token) || gatewayOpen()) {
        return false
      }

      // A stale verdict whose route moved, or with a socket open again, returned above. One
      // whose window now shows another profile, or selected this one again meanwhile, is left to
      // the close handler's backoff. One whose socket went down under the probe while this route
      // is still shown needs the connection back whatever closed it: re-dial, as for a dead
      // socket a wake already closed.
      return (
        outcome.status === 'dead' ||
        (isActivePrimary() &&
          gatewayActivationEpoch() === probed.activationEpoch &&
          normalizeProfileKey($activeGatewayProfile.get()) === probed.profile)
      )
    }

    const offGatewayReconnect = registerGatewayReconnect(async (options?: GatewayReconnectOptions) => {
      if (cancelled || !bootCompleted || $gatewaySwitching.get()) {
        return
      }

      // Explicit recovery targets the route the user is viewing, not every
      // warm profile. A responsive ping does not prove delivery is unstuck.
      if (!isActivePrimary()) {
        if (options?.forceRevalidate) {
          const epoch = gatewayActivationEpoch()
          await withTimeout(
            revalidateGatewayDescriptor(desktop.revalidateConnection, {
              connectionId: activeGatewayConnectionId(),
              force: true,
              primary: false
            }),
            RECONNECT_ATTEMPT_TIMEOUT_MS,
            'Timed out revalidating the gateway connection'
          ).catch(() => undefined)

          // The user switched machines while we waited: never close the newly selected socket.
          if (cancelled || $gatewaySwitching.get() || gatewayActivationEpoch() !== epoch) {
            return
          }
        }

        activeGateway()?.close('manual reconnect: active route revalidated')

        if (!(await ensureActiveGatewayOpen({ explicit: true }))) {
          throw new Error('Hermes gateway is not connected')
        }

        return
      }

      if (options?.source !== 'restart-followthrough') {
        const manualTarget = {
          profile: normalizeProfileKey($activeGatewayProfile.get()),
          activationEpoch: gatewayActivationEpoch()
        }
        primaryReauth.clear()
        clearReconnectTimer()
        resetReconnectBackoff()

        const next = await joinInFlightPrimaryReconnect(wakeRecovery, {
          forceRevalidate: options?.forceRevalidate,
          isCurrent: () =>
            !cancelled &&
            !$gatewaySwitching.get() &&
            isActivePrimary() &&
            gatewayActivationEpoch() === manualTarget.activationEpoch
        })

        if (next === 'done') {
          return
        }

        ownCloseReason = 'manual'
        gateway.close('manual reconnect')
        clearReconnectTimer()
        resetReconnectBackoff()
        await attemptReconnect(manualTarget, 'manual', { forceRevalidate: options?.forceRevalidate })

        return
      }

      if (gatewayOpen()) {
        const probed = {
          activationEpoch: gatewayActivationEpoch(),
          profile: normalizeProfileKey($activeGatewayProfile.get())
        }

        if (!followThroughOwesRedial(await wakeRecovery.probeLiveness(), probed)) {
          return
        }
      }

      if (cancelled || $gatewaySwitching.get()) {
        return
      }

      clearReconnectTimer()
      resetReconnectBackoff()

      if (wakeRecovery.isReconnecting()) {
        const activeDial = wakeRecovery.awaitActiveDial()
        wakeRecovery.noteWakeWhileReconnecting('manual')
        await activeDial

        return
      }

      await attemptReconnect(
        {
          profile: normalizeProfileKey($activeGatewayProfile.get()),
          activationEpoch: gatewayActivationEpoch()
        },
        'manual'
      )
    })

    // Registry lifecycle: a removed connection's secondaries must close NOW
    // (remote/cloud have no local process whose death would drop the socket —
    // they'd keep streaming ghost events); a materially edited one is
    // disposed AND re-dialed so its sockets target the new endpoint.
    const offConnectionsChanged = desktop.connections?.onChanged?.(payload => {
      if (!payload || typeof payload.connectionId !== 'string') {
        return
      }

      // 'saved' is a pure registry-refresh push (new connection or label
      // rename — #95393): no endpoint moved, so there is nothing to dispose,
      // redial, or forget. useConnectionsRegistry re-pulls the snapshot.
      if (payload.reason === 'saved') {
        return
      }

      disposeSecondariesForConnection(payload.connectionId, { redial: payload.reason === 'updated' })

      if (payload.reason !== 'updated') {
        // Nothing can dial the removed source again: drop the persisted exact
        // owner hints naming it so its sessions are not pinned (fail-closed)
        // to a route that no longer exists.
        forgetSessionOwnerHintsForConnection(payload.connectionId)
        forgetItemIndexOwner(payload.connectionId)
      }
    })

    const onOnline = () => void forceReconnectNow('online')

    const onVisible = () => {
      if (document.visibilityState === 'visible') {
        void reconnectNow({ source: 'visibility' })
      }
    }

    const onFocus = () => void reconnectNow({ source: 'focus' })

    window.addEventListener('online', onOnline)
    document.addEventListener('visibilitychange', onVisible)
    // Focus nudge: Electron keeps document 'visible' while unfocused, and a
    // macOS wake often restores focus without a visibilitychange — without
    // this a socket dropped during sleep sits closed until the user clicks.
    window.addEventListener('focus', onFocus)

    // Bound concurrency cost to consumers: keep a background socket while its
    // profile has a running (working) or blocked (needs-input) session, OR an
    // open owner-routed tile (Bot chats stay on a secondary while chrome stays
    // on the launch profile). Once the last consumer leaves, the socket drops
    // (the gateway behind it keeps running). The active profile is always spared.
    // Do not key this off `entry.retained` — that flag only skips dispose-after-
    // RPC; idle prune is what reclaims hover-warmed sockets after you leave.
    // Scopes with a running or needs-input session: registry-scoped
    // (connectionId, profile) keys plus the bare profile of every live local
    // session. Two sources can expose the same profile name (every source has
    // a 'default'), so bare profile names can't represent a non-local
    // source's liveness without keeping the wrong gateway alive. Feeds the
    // pruner's keep-set and the wake probe's in-flight-work signal.
    const liveWorkScopes = (): Set<string> => {
      const live = new Set([...$workingSessionIds.get(), ...$attentionSessionIds.get()])
      const scopes = liveSessionScopes()

      for (const session of $sessions.get()) {
        if (live.has(session.id)) {
          scopes.add(normalizeProfileKey(session.profile))
        }
      }

      return scopes
    }

    const recomputeKeptGateways = () => {
      const keep = new Set([...liveWorkScopes(), ...foregroundSessionScopes()])

      for (const scope of openTileGatewayScopes()) {
        keep.add(scope)
      }

      // A just-created session's owner hold and every open pane's owner ride
      // in through foregroundSessionScopes above; the registry ALSO reads that
      // set itself (its `foregroundScopes` hook) so the refcount-0 lease
      // releases agree with this pruner. This recompute only has to RUN when
      // they change — see the tile / selected session / hold subscriptions.
      pruneSecondaryGateways(keep)
    }

    // The pruner is otherwise event-driven: a socket spared by the
    // min-lifetime grace with no store change afterwards would stay open
    // forever. Pool keepalive touches are gone (the canonical gateway outlives
    // its viewers); only this recompute tick remains.
    const pruneTimer = setInterval(() => recomputeKeptGateways(), 60_000)

    const offWorking = $workingSessionIds.subscribe(() => recomputeKeptGateways())
    const offAttention = $attentionSessionIds.subscribe(() => recomputeKeptGateways())
    const offActiveSession = $activeSessionId.subscribe(() => recomputeKeptGateways())
    const offSessionTiles = $sessionTiles.subscribe(() => recomputeKeptGateways())
    const offActiveProfile = $activeGatewayProfile.subscribe(() => recomputeKeptGateways())
    const offSelectedSession = $selectedStoredSessionId.subscribe(() => recomputeKeptGateways())
    const offSessionOwnerHolds = $sessionOwnerHoldRevision.subscribe(() => recomputeKeptGateways())

    const offWindowState = desktop.onWindowStateChanged?.(payload => {
      latestWindowState = payload
      const current = $connection.get()

      if (current) {
        publish(current)
      }
    })

    const offExit = desktop.onBackendExit(() => {
      if ($gatewaySwitching.get()) {
        return
      }

      noteBackendExited()

      // While the boot overlay is up it already shows the failure with its own
      // Retry, and the reconnect handler below is a no-op before boot completes
      // — a toast whose button does nothing would only mislead. Fail the
      // overlay and stop there.
      if ($desktopBoot.get().running || $desktopBoot.get().visible) {
        // Concludes the in-flight boot on its behalf, so it latches like the
        // catch blocks that conclude one.
        bootFailed = true
        failDesktopBoot(translateNow('boot.errors.backgroundExitedDuringStartup'))

        return
      }

      // Post-boot: the shell's restart intent recycles a local service via main
      // (or re-dials a remote one) and does not depend on this hook's
      // reconnect gate, unlike reconnectGateway().
      notify({
        kind: 'error',
        title: translateNow('boot.errors.backendStopped'),
        message: translateNow('boot.errors.backgroundExited'),
        durationMs: 0,
        action: {
          label: translateNow('boot.errors.restartHermes'),
          onClick: requestBackendRestart
        },
        secondaryAction: {
          label: translateNow('boot.errors.openLogs'),
          onClick: () => void desktop.revealLogs?.().catch(() => undefined)
        }
      })
    })

    async function boot() {
      const selectionRevision = currentProfileSelectionRevision()
      const attemptId = ++bootAttemptSeq
      const attemptLive = () => !cancelled && attemptId === bootAttemptSeq
      bootAttemptStartedAt ??= Date.now()
      let bootConnection: HermesConnection | null = null
      // Where this boot attempt got to — a historical fact, not a late read of
      // gateway.connectionState. A socket can close after a successful dial;
      // later initialization errors must not be reclassified as boot dials.
      let stage: BootStage = 'resolving'

      try {
        // A profile-pinned helper window (the HUD) dials its target profile's backend directly —
        // ensureBackend spawns/reuses it from the pool. Full peers use the source/profile Electron
        // pinned before loading. Bounded like the reconnect path (#93454): a wedged main-process
        // round-trip must not hang "Starting Hermes…" forever. Initial boot rides out a full backend
        // cold spawn, so it gets the shared 45s backend-boot budget, not the 20s reconnect budget.
        const first = await cloudPrimary.startupDial(() => getWindowBackend(true), BACKEND_BOOT_WAIT_TIMEOUT_MS)

        const conn = await withPausableTimeout(
          first.dial,
          first.budgetMs,
          'Timed out connecting to Hermes backend',
          onChange => $desktopBoot.subscribe(onChange),
          () => $desktopBoot.get().phase === 'backend.default-plugins',
          undefined,
          bootAbort.signal
        )

        if (cancelled) {
          return
        }

        bootConnection = conn
        stage = 'minting'

        setDesktopBootStep({
          phase: 'renderer.gateway.connect',
          message: translateNow('boot.steps.connectingGateway'),
          progress: 95
        })

        // A profile picked while the primary lookup was in flight already
        // published its own descriptor with its socket (T19, #134889). Record
        // the primary, but keep $connection on the pick so socket, profile and
        // connection agree.
        // Resolved before the record so the request scope moves to the
        // primary's (connection, profile) pair in one frame.
        const profileLookup = lookupPrimaryProfile(conn)
        const primaryProfile = await profileLookup.catch(() => normalizeProfileKey(primaryProfileOverride(conn)))

        if (cancelled) {
          return
        }

        if (currentProfileSelectionRevision() === selectionRevision) {
          batch(() => { $activeGatewayProfile.set(primaryProfile); publish(conn) })
        }

        recordPrimaryConnection(conn, primaryProfile)

        // Config + session list are REST reads scoped by the profile, not the socket: overlap them
        // with the mint + handshake. Sessions are never boot-fatal; a failed dial drops both.
        const adopted = adoptPrimaryProfile(conn, profileLookup, selectionRevision, undefined, true)

        const restReads = adopted.then(() =>
          Promise.all([
            callbacksRef.current.refreshHermesConfig(false, attemptLive),
            callbacksRef.current
              .refreshSessions(attemptLive)
              .catch(() => setSessionsLoading(false))
              .finally(() => attemptLive() && markDesktopBootSessionsLoaded())
          ])
        )

        restReads.catch(() => undefined)

        // Seed the workspace BEFORE the gateway opens: every session-restore
        // path is gated on gatewayState === 'open', so nothing can be active yet
        // and ensureDefaultWorkspaceCwd's live-session guard passes. The
        // post-connect seed could lose that race on a slow start (#71873). A
        // resumed session's own cwd still supersedes this once its runtime
        // arrives. Non-fatal: the remembered cwd is a fine fallback and the
        // post-connect pass retries the sync.
        try {
          await ensureDefaultWorkspaceCwd()
        } catch (err) {
          console.warn('Failed to seed default workspace cwd pre-connect', err)
        }

        // Mint a fresh WS URL right before connecting. For OAuth gateways the
        // ticket is single-use with a short TTL, so the ticket baked into
        // conn.wsUrl is stale; resolveGatewayWsUrl() re-mints it rather than
        // connecting with a dead ticket. Auth rejection asks for sign-in. This
        // await is bounded like the reconnect path (#93454) so a wedged mint
        // reaches the recovery affordance instead of hanging "Starting Hermes…".
        const wsUrl = await mintBootGatewayWsUrl(desktop, conn, bootAbort.signal)

        // Only a valid WebSocket dial against a remote descriptor counts as a
        // transient renderer-side failure; URL and capability failures stay
        // terminal at their own boundaries.
        if (conn.mode === 'remote' && isGatewayWebSocketUrl(wsUrl)) {
          stage = 'dialing'
        }

        if (conn.mode === 'remote') {
          // REMOTE keeps the single dial: a remote dial failure must stay a
          // retryable boot failure (stage 'dialing') so the bounded boot-retry
          // loop below re-runs the whole handshake — including a fresh
          // getConnection() against a possibly-rebuilt tunnel.
          await gateway.connect(wsUrl)
        } else {
          // LOCAL retries the dial across backend cold-start (#49645): main's
          // readiness probe already passed, but a freshly spawned backend can
          // still stall its event loop for seconds on the first WS handshake —
          // a local boot failure is latched non-retryable, so without this
          // retry the one lost race ended the boot in "Could not connect to
          // Hermes gateway". The first attempt reuses the URL minted at the
          // boot boundary above — the mint count stays observable (#93454) —
          // while later attempts re-mint; local token URLs are long-lived, so
          // the re-mint is a cheap no-op.
          await connectInitialGateway({
            connect: async (attemptWsUrl?: string) => {
              const url =
                attemptWsUrl ??
                (await withTimeout(
                  resolveDesktopGatewayWsUrl(desktop, conn),
                  RECONNECT_ATTEMPT_TIMEOUT_MS,
                  'Timed out minting the gateway WebSocket URL'
                ))

              await gateway.connect(url)
            },
            isCancelled: () => cancelled,
            initialUrl: wsUrl
          })
        }

        stage = 'connected'
        initialDialCompleted = true

        if (cancelled) {
          return
        }

        void reportStartupLatency(desktop, (method, params) => gateway.request(method, params))

        await adopted // before the cwd seed

        setDesktopBootStep({
          phase: 'renderer.config',
          message: translateNow('boot.steps.loadingSettings'),
          progress: 97
        })

        await Promise.all([
          // The pre-connect seed already applied the configured default; this
          // post-connect pass covers the remote backend default. Non-fatal: a
          // failed sync must not abort boot (the remembered cwd remains).
          seedDefaultCwd().catch(err => console.warn('Failed to sync default workspace cwd post-connect', err)),
          restReads
        ])

        if (cancelled) {
          return
        }

        primaryReauth.finishBootOverlay()
        bootRetryAttempt = 0
        bootAttemptStartedAt = null
        // A Docker/SSH terminal backend that fails its probe means shell
        // commands silently cannot run — say so once, with a way out. Cold
        // launch is the common path, so it must warn too, not only softSwitch.
        warnIfBackendNeedsAttention()
      } catch (err) {
        bootAttemptSeq += 1 // this attempt's in-flight reads no longer publish
        // A Cloud primary (refused login, asleep, waking) parks: the normal shell, no boot retry or
        // recovery overlay, no automatic redial; the user's own open is the wake (./cloud-primary).
        if (!cancelled && cloudPrimary.parkCloudPrimaryBoot(err, error => primaryReauth.recordFailure(error))) {
          primaryReauth.finishBootOverlay()
          setSessionsLoading(false)

          return
        }

        if (!cancelled) {
          const message = err instanceof Error ? err.message : String(err)

          // Main's classification (#82679) still decides every failure it can
          // see. The one it cannot see is the renderer-owned WebSocket dial:
          // after a renderer reload main serves its cached descriptor with a
          // stale `backend.ready / retryable:false` snapshot, so a remote dial
          // that never became usable is retryable on its own. Anything after a
          // successful dial keeps the terminal recovery surface.
          const decision = await decideBootRetry({
            attempt: bootRetryAttempt,
            bootFailureIsRetryable,
            connection: bootConnection,
            defaultBaseDelayMs: BOOT_RETRY_BASE_DELAY_MS,
            error: err,
            maxAttempts: BOOT_RETRY_MAX_ATTEMPTS,
            signal: bootAbort.signal,
            stage,
            startedAt: bootAttemptStartedAt
          })

          if (decision.retry && !cancelled) {
            bootRetryAttempt += 1
            bootFailed = false
            resumeDesktopBootForRetry(translateNow('boot.steps.retryingRemoteBackend'))
            clearBootRetryTimer()
            bootRetryTimer = setTimeout(() => {
              bootRetryTimer = null
              void boot()
            }, decision.delayMs)

            return
          }

          bootFailed = true
          failDesktopBoot(message, sshGatewayAttachErrorKind(err))
          notifyError(err, translateNow('boot.errors.desktopBootFailed'))
          setSessionsLoading(false)
        }
      }
    }

    // Adopt the parked socket without re-running the full boot handshake: the
    // socket is already open, the backend session is untouched, and we already
    // know the profile. We only re-publish the connection, re-sync config +
    // sessions (cheap, and the backend may have moved on between edits), and
    // dismiss any boot overlay. This is what keeps a live, mid-stream session
    // intact across an HMR update.
    async function adoptBoot() {
      initialDialCompleted = true
      bootCompleted = true
      completeDesktopBoot()

      if (survivor?.connection) {
        publish(survivor.connection)
        recordPrimaryConnection(survivor.connection)
      }

      const profile = survivor?.profile ?? $activeGatewayProfile.get()
      $activeGatewayProfile.set(profile)
      void ensureGatewayForProfile(profile)

      // Mirror the current (already-open) socket state into the composer so the
      // input doesn't sit disabled after the swap.
      reportPrimaryGatewayState(gateway.connectionState)

      await callbacksRef.current.refreshHermesConfig().catch(() => undefined)

      if (cancelled) {
        return
      }

      await callbacksRef.current.refreshSessions().catch(() => undefined)

      if (cancelled) {
        return
      }

      warnIfBackendNeedsAttention()
    }

    if (adoptedFromHmr) {
      void adoptBoot()
    } else {
      void boot()
    }

    return () => {
      cancelled = true
      bootAbort.abort()
      offSwitchLifecycle()
      endGatewaySwitch()
      clearReconnectTimer()
      clearBootRetryTimer()
      wakeRecovery.dispose()
      reconnectGate.dispose()
      clearInterval(pruneTimer)
      offWorking()
      offAttention()
      offActiveSession()
      offSessionTiles()
      offActiveProfile()
      offSelectedSession()
      offSessionOwnerHolds()
      window.removeEventListener('online', onOnline)
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('focus', onFocus)
      offPowerResume?.()
      offConnectionApplied?.()
      offConnectionsChanged?.()
      offPrimaryRecovery()
      offGatewayReconnect()
      offActiveGatewayReauth()
      offActiveStateReauth()
      offState()
      offEvent()
      offRequest()
      offExit()
      offWindowState?.()
      offBootProgress()

      // HMR teardown vs. real unmount. On a hot update we must NOT close the
      // socket — that's the whole bug. Detach this instance's listeners (their
      // closures capture the disposed module), park the still-open gateway, and
      // let the freshly loaded effect re-adopt it. Secondaries are owned by the
      // gateway store (HMR-stable module state), so they survive untouched.
      // Production: import.meta.hot is undefined, so this branch never runs and
      // the original destructive teardown below is byte-for-byte preserved.
      if (import.meta.hot && gateway.connectionState === 'open') {
        stashGatewaySurvivor({
          gateway,
          profile: survivor?.profile ?? $activeGatewayProfile.get(),
          connection: $connection.get()
        })

        return
      }

      closeSecondaryGateways('boot effect cleanup (retry or unmount)')
      gateway.close('boot effect cleanup (retry or unmount)')
      publish(null)
      callbacksRef.current.onGatewayReady(null)
      setPrimaryGateway(null)
      $gateway.set(null)
    }
  }, [bootNonce])
}
