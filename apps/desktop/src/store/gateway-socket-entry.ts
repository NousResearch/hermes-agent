import { isGatewayReauthRequired } from '@hermes/shared'

import type { HermesConnection } from '@/global'
import type { HermesGateway } from '@/hermes'
import { cloudSignInRefusalOf, offerCloudSignInRefusal } from '@/lib/browser-transport'
import { cloudSignInNoticeId } from '@/lib/cloud-signin-refusal'
import { wakingWhile } from '@/lib/cloud-waking'
import { SOURCE_SWITCH_DIAL_TIMEOUT_MS } from '@/lib/with-timeout'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { keptRouteOpened } from '@/store/gateway-kept-routes'
import { $notifications, dismissNotification } from '@/store/notifications'

// How long a mid-dial activation holds its prune lease: it must outlast every
// dial the renderer still treats as in flight, or the pruner reaps the switch
// target mid-dial and the click resolves on a socket that is already closed
// (#89622's mechanism, one budget change later). The activation dials now carry
// SOURCE_SWITCH_DIAL_TIMEOUT_MS — the whole remote bring-up chain (ssh connect,
// the platform/locate/version probes, the remote spawn's ready sentinel, the
// forward) — so this is DERIVED from it rather than picked independently: at
// the old 30 s literal, raising the dial budget to 135 s left the switch target
// prunable for the last ~105 s of a *healthy* dial. The margin covers the
// settle that releases the lease (the renderer's switch commit). Bounded on
// purpose: a leaked lease still expires on its own and the reaper reclaims the
// entry.
export const ACTIVATION_LEASE_MS = SOURCE_SWITCH_DIAL_TIMEOUT_MS + 15_000

// How long ensureActiveGatewayOpen waits out an in-flight secondary
// activation before reporting the gateway as unavailable.
export const ACTIVE_GATEWAY_OPEN_WAIT_MS = 8_000

/** A refusal only a sign-in answers (the gateway's own, or a Cloud machine's refused Nous login):
 *  it parks the scope until the user's next open, so focus, wake and backoff never redial it. */
export const parksUntilSignIn = (error: unknown): error is Error =>
  isGatewayReauthRequired(error) || cloudSignInRefusalOf(error) !== null

/** One secondary (pool) socket the gateway registry (store/gateway.ts) keeps. */
export interface Secondary {
  /** Scope key from registryBackendScopeKey(connectionId, profile). */
  scope: string
  profile: string
  /** Registry connection serving this socket; null = the local/legacy path. */
  connectionId: null | string
  connection: HermesConnection | null
  gateway: HermesGateway
  /**
   * Date.now() of the most recent socket 'open'. The live-work pruner's
   * min-lifetime grace reads this: an idle prune can race an on-demand dial
   * (prune → redial → prune) and close freshly opened sockets before their
   * consumer registers in the keep-set, re-triggering the orphan-reap /
   * remount loop (#94769). 0 = never opened.
   */
  lastOpenedAt: number
  /** Date.now() of the CURRENT socket's 'open'; null while not open. Stability
   *  clock for the backoff reset (#83134) — `lastOpenedAt` persists across
   *  closes and would make every failed redial look like a stable session. */
  openedAt: null | number
  activeRequests: number
  connectPromise: Promise<void> | null
  /** The in-flight `connectPromise` is the user's own open (`wake`): it may wake a Cloud machine. */
  connectWakes: boolean
  offEvent: () => void
  offRequest: () => void
  offState: () => void
  reconnectTimer: ReturnType<typeof setTimeout> | null
  reconnectAttempt: number
  /**
   * Consecutive unanswered wake-probe pings on this entry's current socket;
   * drives the same streak tolerance the primary's probe applies
   * (decideLivenessForceClose). Reset on every answered probe and on every
   * fresh socket open.
   */
  livenessProbeFailures: number
  /** Pending deferred liveness re-probe after an in-flight-work deferral. */
  livenessReprobeTimer: ReturnType<typeof setTimeout> | null
  /** Consecutive automatic dials that stalled (slot wait / dial timeout)
   *  rather than failing fast; see SECONDARY_STALLED_DIAL_BUDGET. */
  stalledDials: number
  reconnecting: boolean
  /** A material connection edit is waiting for live owners to drain. */
  pendingConnectionRedial: boolean
  /**
   * True when a foreground/prewarmed consumer owns this entry beyond one RPC.
   * Guards ONLY the dispose-at-refcount-0 paths (request/relay leases), never
   * the live-work pruner: it is a one-way latch that every hover pre-warm and
   * profile switch sets and nothing ever clears, so honoring it in
   * pruneSecondaryGateways would pin every socket ever warmed. A foreground
   * surface that must keep its owner socket (a mounted session tile, the
   * primary thread) is represented in the pruner's keep-set instead — see
   * foregroundSessionScopes in store/session-states (#93892).
   */
  retained: boolean
  /**
   * Bot-relay retainers pinning this socket open across drain ticks (#93594).
   * The relay's drain loop RPCs every registered connection on an interval;
   * without retention each tick dialed and tore down a fresh WebSocket per
   * connection (refcount hit 0 → dispose). Counted, not boolean, so relay
   * retention can never clobber (or be clobbered by) the foreground
   * `retained` flag. Only non-local registry routes are ever counted here —
   * see retainGatewayForRelay.
   */
  relayRetainCount: number
  // While true the entry auto-reconnects on drop; pruning flips it off so a
  // deliberate close doesn't trigger the backoff loop.
  wantOpen: boolean
  /**
   * Epoch-ms deadline while an activation (prepare/ensure) is mid-dial. The
   * live-work pruner must not dispose an entry the user is switching to: a
   * switch target is not yet the active key, has no live sessions and holds
   * no request lease, so during a cold pool spawn (~3s) every prune recompute
   * saw it as idle garbage and disposed it mid-dial — the root of the dead
   * profile clicks in #89622. Cleared when the activation settles; bounded so
   * an orphaned lease self-heals.
   */
  activationLeaseUntil: number
}

/** Await the dial already in flight for *entry*; true once it opened. A user's open (`wake`) that
 *  joined a dial which may not wake (a reconnect) gets false when that dial fails, so it redoes the
 *  dial as its own: a sleeping Cloud machine still wakes and a refused login says so. */
export async function joinedDialOpened(entry: Secondary, wake: boolean): Promise<boolean> {
  const joined = entry.connectPromise
  const redo = wake && !entry.connectWakes

  try {
    await joined

    return true
  } catch (error) {
    if (!redo) {
      throw error
    }

    if (entry.connectPromise === joined) {
      entry.connectPromise = null
    }

    return false
  }
}

export function clearTimer(entry: Secondary): void {
  if (entry.reconnectTimer !== null) {
    clearTimeout(entry.reconnectTimer)
    entry.reconnectTimer = null
  }
}

// A deferred liveness re-probe for one entry: cleared when the probe is
// answered, the socket is redialed (fresh streak), or the entry is disposed.
export function clearSecondaryLivenessReprobe(entry: Secondary): void {
  if (entry.livenessReprobeTimer !== null) {
    clearTimeout(entry.livenessReprobeTimer)
    entry.livenessReprobeTimer = null
  }
}

export function isLegacySecondary(entry: Secondary): boolean {
  // Every v2 registry route is created with an explicit connection id,
  // including the registry's `local` source. A missing id is reserved for the
  // old profile-only pool; the loose null check also retires HMR entries from
  // builds that predate the field instead of leaving an old legacy socket
  // behind during a mode apply.
  return entry.connectionId == null
}

/** A profile name as the registry keys it (blank → `default`). */
export const normKey = (profile: string | null | undefined): string => (profile ?? '').trim() || 'default'

// Read connection state through a call so TS control-flow analysis doesn't
// narrow the getter to a constant across guards (it genuinely changes).
export const isOpen = (gateway: HermesGateway | null): boolean => gateway?.connectionState === 'open'

/** The registry dial of *entry* (`wake`: the user's own open). A Cloud machine's refused Nous login
 *  comes back as the one typed refusal both shells share (Desktop's arrives as an IPC message), and
 *  the user's own open offers its prompt. */
export async function dialRoute(
  getConnectionFor: NonNullable<Window['hermesDesktop']['getConnectionFor']>,
  entry: Pick<Secondary, 'connectionId' | 'profile'>,
  wake: boolean
): Promise<HermesConnection> {
  const dial = getConnectionFor({ connectionId: entry.connectionId, profile: entry.profile, ...(wake && { wake }) })
  const cloudRow = wake ? $connectionsRegistry.get()?.connections.find(row => row.id === entry.connectionId) : undefined

  try {
    // The user's open of a Cloud machine waits out its cold start saying so, as the Webapp's does.
    return await (cloudRow?.cloudMachineId ? wakingWhile(cloudRow.id, cloudRow.label || cloudRow.id, dial) : dial)
  } catch (error) {
    throw (wake ? offerCloudSignInRefusal(error) : cloudSignInRefusalOf(error)) ?? error
  }
}

/** *entry*'s socket opened: the machine answered, so a sign-in prompt for it no longer applies (a
 *  descriptor alone proves nothing: the Webapp hands cached rows back without asking the machine). */
export function routeOpened(entry: Pick<Secondary, 'connectionId' | 'profile'>): void {
  keptRouteOpened(entry.connectionId, entry.profile)
  const prompt = cloudSignInNoticeId(entry.connectionId ?? '')

  if ($notifications.get().some(notice => notice.id === prompt)) {
    dismissNotification(prompt)
  }
}
