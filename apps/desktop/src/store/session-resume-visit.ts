import { atom } from 'nanostores'

import { $sessionResumeRequest, $sessions, lineageAliases, type SessionResumeRequest } from '@/store/session'
import { sessionOwnerMatchesRoute, type SessionProfileRoute } from '@/store/session-request-router'
import { runtimeSessionOwner } from '@/store/session-runtime-owners'
import { $sessionStates } from '@/store/session-states'
import { relayedWindowOwnerRoute, secondaryWindowOwnerRoute } from '@/store/windows'

// A pop-out's explicit profile choice lasts for one visit. Keep its runtime
// through compression, even before the sidebar knows the successor id.
interface ResumeVisit {
  expiredSequence: number
  request?: SessionResumeRequest
  runtimeId?: string
  successorId?: string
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
  const inLineage = Boolean(
    request && (aliases.includes(request.sessionId) || (request === visit.request && visit.successorId === routedId))
  )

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
export function beginResumeVisit(request: SessionResumeRequest, runtimeId?: string) {
  $resumeVisit.set({ expiredSequence: $resumeVisit.get().expiredSequence, request, runtimeId })
}

/** After a reload, Back or Forward no request names the agent, only the pop-out's own URL. A pop-out opens
 * with no owner in its hash, so one naming another profile on the same machine is a chat the user had moved
 * to: resuming it on the window's own profile answers not_found until the retries give up (#168649). */
export function restoreResumeVisit(storedId: string, route: null | SessionProfileRoute) {
  if (route && route.connectionId === secondaryWindowOwnerRoute()?.connectionId) {
    // Below every real sequence, so leaving the chat still retires it.
    $resumeVisit.set({ expiredSequence: -1, request: { ownerRoute: route, sequence: 0, sessionId: storedId } })
  }
}

/** The visit's original chat id for a verified compression tip. Selection can
 * advance a render before the route effect records the successor; use the
 * same live proof then, and only the recorded tip once the runtime drops. */
export function popoutSuccessorAnchor(storedId: string, runtimeId: null | string, route: null | SessionProfileRoute) {
  const visit = $resumeVisit.get()
  const request = visit.request
  if (!request?.ownerRoute || !activePopoutVisit(request.sessionId, route)) {
    return null
  }

  if (visit.successorId === storedId) {
    return request.sessionId
  }

  const state = runtimeId && visit.runtimeId === runtimeId ? $sessionStates.get()[runtimeId] : null
  return runtimeId &&
    state?.storedSessionId === storedId &&
    sessionOwnerMatchesRoute(state.owner ?? runtimeSessionOwner(runtimeId), request.ownerRoute)
    ? request.sessionId
    : null
}

export function rememberResumeRuntime(
  storedId: string,
  runtimeId: string | undefined,
  route: null | SessionProfileRoute
) {
  const visit = $resumeVisit.get()
  if (!runtimeId || !visit.request?.ownerRoute) {
    return
  }

  if (activePopoutVisit(storedId, route)) {
    if (visit.runtimeId !== runtimeId) {
      $resumeVisit.set({ ...visit, runtimeId })
    }
    return
  }

  // Compression advances the route before the sidebar knows the lineage.
  // Remember only the exact tip proved by this visit's still-bound runtime;
  // the next reconnect can arrive after the runtime has disappeared.
  if (popoutSuccessorAnchor(storedId, runtimeId, route)) {
    $resumeVisit.set({ ...visit, successorId: storedId })
  } else if (storedId !== visit.request.sessionId && storedId !== visit.successorId) {
    // A warm navigation skips resume dispatch, but still ends this visit.
    expireResumeVisit(visit.request.sequence)
  }
}

export function expireResumeVisit(handledSequence: number) {
  if (handledSequence > $resumeVisit.get().expiredSequence) {
    $resumeVisit.set({ expiredSequence: handledSequence })
  }
}
