import { $sessionsChangeTick, sessionsChangeNoticeForTick, sessionsNoticeMatchesOwner } from '@/store/live-sync'
import { refreshProfiles } from '@/store/profile'

/** Maximum wait for a dropped `sessions.changed` to heal the sidebar chat list
 *  while the window is visible (focused or not). Unchanged responses hit the
 *  conditional ETag cache in `api-transport.ts` (`304 Not Modified`). Paused
 *  while the window is hidden; reset whenever a matching `sessions.changed`
 *  or return/wake refresh lands. */
export const SESSIONS_VISIBLE_BACKSTOP_MS = 30_000
/** Minimum gap between return-triggered (focus/visibility) profile + session refreshes. */
export const SESSIONS_RETURN_MIN_GAP_MS = 5_000

/** Keep profiles and the sidebar chat list fresh after focus/visibility return,
 *  power wake, or a dropped `sessions.changed` while visible (paused when hidden).
 *  `refreshSessions` sends a normal GET so unchanged lists resolve as HTTP 304
 *  via the ETag cache in `api-transport.ts` (and Chromium's HTTP cache in browsers). */
export function attachReturnAndSessionBackstop(params: {
  activeConnectionId: null | string
  activeGatewayProfile: string
  /** Warm-keyboard gate: hold the heavy list refresh while a typing burst is active. */
  isTypingBurstActive: (nowMs: number) => boolean
  onWake: () => void
  refreshSessions: () => Promise<unknown> | unknown
  /** How long a typing burst stays warm. */
  remainingTypingQuietMs: (nowMs: number) => number
}): () => void {
  const {
    activeConnectionId,
    activeGatewayProfile,
    isTypingBurstActive,
    onWake,
    refreshSessions,
    remainingTypingQuietMs
  } = params
  let lastReturnAt = Date.now()
  let backstopTimer: null | number = null

  const clearBackstop = () => {
    if (backstopTimer !== null) {
      window.clearTimeout(backstopTimer)
      backstopTimer = null
    }
  }

  const scheduleBackstop = (delayMs = SESSIONS_VISIBLE_BACKSTOP_MS) => {
    clearBackstop()

    if (document.visibilityState === 'hidden') {
      return
    }

    backstopTimer = window.setTimeout(() => {
      backstopTimer = null

      if (document.visibilityState === 'hidden') {
        return
      }

      const now = Date.now()

      if (isTypingBurstActive(now)) {
        scheduleBackstop(Math.max(1, remainingTypingQuietMs(now)))

        return
      }

      void refreshSessions()
      scheduleBackstop()
    }, delayMs)
  }

  const onReturn = () => {
    if (document.visibilityState === 'hidden') {
      clearBackstop()

      return
    }

    if (Date.now() - lastReturnAt >= SESSIONS_RETURN_MIN_GAP_MS) {
      lastReturnAt = Date.now()
      void refreshProfiles().catch(() => undefined)
      void refreshSessions()
    }

    scheduleBackstop()
  }

  const handleWake = () => {
    lastReturnAt = Date.now()
    onWake()
    scheduleBackstop()
  }

  const unsubscribeSessionsChange = $sessionsChangeTick.listen(tick => {
    if (sessionsNoticeMatchesOwner(sessionsChangeNoticeForTick(tick), activeConnectionId, activeGatewayProfile)) {
      scheduleBackstop()
    }
  })

  window.addEventListener('focus', onReturn)
  document.addEventListener('visibilitychange', onReturn)
  const unsubscribePower = window.hermesDesktop?.onPowerResume?.(handleWake)
  scheduleBackstop()

  return () => {
    clearBackstop()
    unsubscribeSessionsChange()
    window.removeEventListener('focus', onReturn)
    document.removeEventListener('visibilitychange', onReturn)
    unsubscribePower?.()
  }
}
