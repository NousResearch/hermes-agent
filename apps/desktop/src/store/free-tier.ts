import { atom, computed } from 'nanostores'

import { runFreeTierChallenge } from '@/store/free-tier-challenge'
import {
  $dismissedFreeTierNoticeIds,
  filterNoticesByExperiments,
  sanitizeFreeTierNotices,
  setFreeTierNotices
} from '@/store/free-tier-notices'
import { setModeContext } from '@/store/interface-mode'
import { $onboardingSurfaceClear, onboardingSurfaceActive } from '@/store/onboarding-presence'
import { $connection } from '@/store/session'
import type { FreeTierStatus } from '@/types/hermes'

/** The model the free-tier route runs on. Used to recognise a session that is
 *  still homed on the free tier after a sign-in. */
export const FREE_TIER_MODEL = 'nous/welcome'

/** The provider slug the free-tier route and a signed-in Nous account share. */
export const NOUS_PROVIDER_ID = 'nous'

export type FreeTierRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

/**
 * The backend's free-tier verdict, cached for the chrome that paints it (the
 * statusbar chip, the first-launch intro, the billing view). The backend is
 * authoritative — this atom is only a cache of `free_tier.status`, which is a
 * local, zero-network read — so nothing here ever decides on its own that the
 * free tier is on or off. `null` means "not asked yet"; every consumer must
 * render as if there were no free tier until an answer lands.
 */
export const $freeTierStatus = atom<FreeTierStatus | null>(null)

/**
 * A signed-out user who should see the standing Sign in: the free tier is on
 * with an identity (`available`), or a guest identity holds connected apps
 * without the trial (`has_guest`). A sign-in replaces the identity, so both read
 * false afterwards. First-run onboarding must not own the moment. The statusbar
 * chip shows on it, and Simple mode keeps the statusbar up on it.
 */
export const $freeTierSignInOpen = computed(
  [$freeTierStatus, $onboardingSurfaceClear],
  (status, clear) => Boolean(status?.available || status?.has_guest) && clear
)

// Fed here, beside the atom, so every importer of this store gets the same link.
$freeTierSignInOpen.subscribe(open => setModeContext({ freeTierSignInOpen: open }))
/** Only the newest `refreshFreeTierStatus` may publish notices; older awaits or post-reset finishes are stale. */
let freeTierRefreshSequence = 0

$freeTierStatus.listen(status => {
  if (status === null) {
    freeTierRefreshSequence += 1
    setFreeTierNotices([])
  }
})
function isFreeTierStatus(value: unknown): value is FreeTierStatus {
  return typeof value === 'object' && value !== null && typeof (value as FreeTierStatus).has_guest === 'boolean'
}

/** The connection this read answers for: the published descriptor's registry id, with a local
 *  gateway normalized to the stable `local` id its sessions carry. Absent a descriptor the read
 *  belongs to the active/default connection, which is also how a chat with no owner is matched. */
function activeFreeTierConnectionId(): null | string {
  const connection = $connection.get()

  return connection?.connectionId?.trim() || (connection?.mode === 'local' ? 'local' : null)
}

/**
 * Pull the current status. No polling loop of its own: callers ride an existing
 * cadence (the ambient status snapshot) or a seam that just changed the answer
 * (boot, a completed sign-in, an acknowledged notice).
 *
 * `isCurrent` lets a caller whose read belongs to one backend/profile drop a
 * reply that lands after that scope moved: the atom is single and shared, so an
 * in-flight read from the previous profile must not repaint the new one. Omit
 * it where the read cannot outlive its scope.
 *
 * `ownerConnectionId` records which backend supplied the verdict's optional
 * notices, so a paused Cloud trial never replaces the composer on a chat that
 * runs on another connection. It defaults to the connection in front NOW —
 * i.e. the one this read is addressed to.
 *
 * A failed read leaves the last known answer in place rather than blanking the
 * chrome — an older backend without the method, or a gateway flap, is not
 * evidence that the free tier went away.
 */
export async function refreshFreeTierStatus(
  requestGateway: FreeTierRequester,
  isCurrent?: () => boolean,
  ownerConnectionId: null | string = activeFreeTierConnectionId()
): Promise<FreeTierStatus | null> {
  // Concurrent calls race: only the newest may write notices. A profile or
  // connection switch after an await is handled by the same latch.
  const sequence = ++freeTierRefreshSequence
  const stale = () => sequence !== freeTierRefreshSequence || Boolean(isCurrent && !isCurrent())

  try {
    const status = await requestGateway<FreeTierStatus>('free_tier.status')

    if (!isFreeTierStatus(status) || stale()) {
      return $freeTierStatus.get()
    }

    $freeTierStatus.set(status)
    // A newer backend may attach optional announcements to the same read. An
    // older one sends none, which clears the cache rather than leaving stale
    // copy behind. `setFreeTierNotices` validates every entry and every link.
    const statusWithNotices = status as FreeTierStatus & { notices?: unknown }
    const upcoming = Array.isArray(statusWithNotices.notices) ? statusWithNotices.notices : []

    if (!upcoming.length) {
      // Nothing to gate: publish synchronously and never evaluate experiments.
      setFreeTierNotices([], ownerConnectionId)
      void runFreeTierChallenge(status.challenge, requestGateway)

      return status
    }

    // Evaluation makes one batched call, only for notices that carry a cohort
    // key. A stale scope after it must not publish notices for the old owner.
    const notices = await filterNoticesByExperiments(
      sanitizeFreeTierNotices(upcoming),
      undefined,
      new Set($dismissedFreeTierNoticeIds.get())
    )

    if (stale()) {
      return $freeTierStatus.get()
    }

    setFreeTierNotices(notices, ownerConnectionId)
    // A client that connected after the `free_tier.challenge` event still has
    // a window to open; the run is de-duplicated per URL.
    void runFreeTierChallenge(status.challenge, requestGateway)

    return status
  } catch {
    return $freeTierStatus.get()
  }
}

/**
 * Why the free tier is not set up, when the backend says it tried and could
 * not. `null` when there is an identity, when the tier is off, or when the
 * backend never reported a failure (an older backend, or no boot yet).
 *
 * `door` is which way forward the copy may honestly offer. The account service
 * that refused is the same one a sign-in goes through: when it is unreachable
 * or erroring, offering sign-in walks the user into a second failure, so those
 * codes get "try again / another provider" only.
 */
export interface FreeTierSetupFailure {
  /** One of the backend's `anon_*` codes (`hermes_cli/anon_auth.py`), or a newer one this build does not know. */
  code: string
  door: 'retry' | 'sign_in'
  message: string
  retryAfter: number
  retryable: boolean
}

const UNREACHABLE_CODES = new Set<string>(['anon_server_error', 'anon_unreachable'])

export function freeTierSetupFailure(status: FreeTierStatus | null): FreeTierSetupFailure | null {
  if (!status || !status.enabled || status.has_guest) {
    return null
  }

  const code = typeof status.error_code === 'string' ? status.error_code.trim() : ''

  if (!code) {
    return null
  }

  return {
    code,
    door: UNREACHABLE_CODES.has(code) ? 'retry' : 'sign_in',
    message: typeof status.error === 'string' ? status.error : '',
    retryAfter: Math.max(0, Math.round(Number(status.retry_after) || 0)),
    retryable: status.retryable === true
  }
}

/**
 * A rounded, spoken duration for copy — "a few seconds", "about a minute",
 * "about 5 minutes", "about an hour" — mirroring the backend's `friendly_wait`
 * so a wait reads the same whichever side phrased it. Never a raw second count.
 */
export function friendlyWait(seconds: number): string {
  const s = Math.max(0, Number.isFinite(seconds) ? seconds : 0)

  if (s <= 15) {
    return 'a few seconds'
  }

  if (s < 90) {
    return 'about a minute'
  }

  if (s < 3600) {
    return `about ${Math.round(s / 60)} minutes`
  }

  const hours = Math.round(s / 3600)

  return hours <= 1 ? 'about an hour' : `about ${hours} hours`
}

/**
 * The user's own retry of the free-tier set-up (`free_tier.provision`): the one
 * attempt that may run inside the backend's cooldown. Re-reads the status
 * afterwards so every surface keyed on it moves together. Returns the fresh
 * status, or the last known one when the call itself failed.
 */
export async function provisionFreeTier(requestGateway: FreeTierRequester): Promise<FreeTierStatus | null> {
  try {
    await requestGateway('free_tier.provision')
  } catch {
    // The status read below still reports what the backend knows.
  }

  return refreshFreeTierStatus(requestGateway)
}

/** Persist the one-time notice acknowledgement, then re-read so every surface
 *  keyed on `notice_pending` drops away together. */
export async function ackFreeTierNotice(requestGateway: FreeTierRequester): Promise<boolean> {
  try {
    const result = await requestGateway<{ acked?: boolean }>('free_tier.ack_notice')

    if (result?.acked !== true) {
      return false
    }
  } catch {
    // A failed ack means the notice is still owed; the caller keeps its surface up.
    return false
  }

  await refreshFreeTierStatus(requestGateway)

  return true
}

/**
 * Whether the SELECTED route runs on the free tier: `setup.runtime_check.free_tier_route`, keyed on the
 * endpoint the backend resolved, not on profile state. `null` until a readiness round answers. A
 * free-tier identity beside the user's own key reads `false` here while `$freeTierStatus.available`
 * stays true — that split is what picks the intro's shape.
 */
export const $freeTierRoute = atom<boolean | null>(null)

export function setFreeTierRoute(route: boolean | null | undefined) {
  $freeTierRoute.set(typeof route === 'boolean' ? route : null)
}

/** True when the one-time introduction is still owed to this user. */
export function freeTierNoticePending(status: FreeTierStatus | null): boolean {
  return Boolean(status?.has_guest && status.notice_pending)
}

/** The introduction is owed AND the free tier is the route: the overlay's ready screen. */
export function freeTierReadyPending(status: FreeTierStatus | null, route: boolean | null): boolean {
  return freeTierNoticePending(status) && route === true
}

/**
 * True when the introduction is owed AND a provider of the user's own carries
 * inference — the case the composer strip covers. When the free tier itself
 * carries inference the onboarding overlay's ready screen owns the moment
 * instead, so the two can never both be on screen.
 */
export function freeTierStripPending(status: FreeTierStatus | null, route: boolean | null): boolean {
  return freeTierNoticePending(status) && route === false && !onboardingSurfaceActive()
}

// Several composers can be mounted at once (split zones, a popout mid-dock).
// The FIRST mounted strip claims the notice; the rest render nothing, so one
// pending notice never paints N times. Mirrors the real-profile-consent claim.
const $noticeClaim = atom<null | string>(null)

export function claimFreeTierNotice(id: string) {
  if ($noticeClaim.get() === null) {
    $noticeClaim.set(id)
  }
}

export function releaseFreeTierNotice(id: string) {
  if ($noticeClaim.get() === id) {
    $noticeClaim.set(null)
  }
}

export function freeTierNoticeClaim() {
  return $noticeClaim
}
