import { atom } from 'nanostores'

import { $sessionResumeRequest, $sessions, lineageAliases, type SessionResumeRequest } from '@/store/session'
import { sessionOwnerMatchesRoute, type SessionProfileRoute } from '@/store/session-request-router'
import { relayedWindowOwnerRoute, secondaryWindowOwnerRoute } from '@/store/windows'

// A pop-out's explicit profile choice lasts for one visit. Keep its runtime
// through compression, even before the sidebar knows the successor id.
interface ResumeVisit {
  expiredSequence: number
  request?: SessionResumeRequest
  runtimeId?: string
}
export const $resumeVisit = atom<ResumeVisit>({ expiredSequence: 0 })

/** Status can preview a pending selection. A retry can only use a visit the
 * main route actually consumed, never a request queued to focus another tile. */
export function activePopoutVisit(
  routedId: string,
  route: null | SessionProfileRoute,
  display?: { runtimeId: null | string }
) {
  const pin = secondaryWindowOwnerRoute()
  if (!pin || !route || route.connectionId !== pin.connectionId) {
    return null
  }

  const pending = display && $sessionResumeRequest.get()
  const visit = $resumeVisit.get()
  const aliases = lineageAliases(routedId, $sessions.get())
  const request = pending && aliases.includes(pending.sessionId) ? pending : visit.request
  const sameRuntime = Boolean(
    request && request === visit.request && display && visit.runtimeId === display.runtimeId
  )
  const inLineage = Boolean(request && aliases.includes(request.sessionId))

  if (
    request &&
    request.sequence > visit.expiredSequence &&
    (sameRuntime || inLineage) &&
    sessionOwnerMatchesRoute(request.ownerRoute, route)
  ) {
    return { inLineage, owner: request.ownerRoute, sameRuntime }
  }

  return null
}

export function resumeRetryOwner(routedId: string, route: null | SessionProfileRoute) {
  return (
    activePopoutVisit(routedId, route)?.owner ??
    secondaryWindowOwnerRoute() ??
    route ??
    relayedWindowOwnerRoute() ??
    undefined
  )
}

// The picker also queues requests that only focus another tile. Only the
// request consumed by the main route can replace its current visit.
export function beginResumeVisit(request: SessionResumeRequest) {
  $resumeVisit.set({ expiredSequence: $resumeVisit.get().expiredSequence, request })
}

export function rememberResumeRuntime(storedId: string, runtimeId: string | undefined, alreadyActive: boolean) {
  const visit = $resumeVisit.get()
  if (
    alreadyActive &&
    runtimeId &&
    visit.request?.ownerRoute &&
    visit.request.sessionId === storedId &&
    visit.runtimeId !== runtimeId
  ) {
    $resumeVisit.set({ ...visit, runtimeId })
  }
}

export function expireResumeVisit(handledSequence: number) {
  if (handledSequence > $resumeVisit.get().expiredSequence) {
    $resumeVisit.set({ expiredSequence: handledSequence })
  }
}
