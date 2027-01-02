import { useStore } from '@nanostores/react'
import { type MutableRefObject, useEffect, useRef, useState } from 'react'

import {
  isNewChatRoute,
  NEW_CHAT_ROUTE,
  routePathname,
  routeSessionId,
  routeSessionOwnerFromHash,
  sessionRouteOwner
} from '@/app/routes'
import {
  adoptRoutedNewChatOwner,
  isRoutedDraftOwnerActive,
  isRoutedDraftSupersededByPick
} from '@/app/session/routed-draft-owner'
import {
  browserDraftOwnerFromHash,
  browserOuterLocalDraftOwner,
  clearStaleBrowserProfileSearch,
  routeNewChatOwnerFromHash,
  supportsBrowserDraftUrl
} from '@/lib/browser-session-url'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $preservedDraftReconcile, clearPendingDraftPick } from '@/store/draft-url-sync'
import { currentNewChatIntent, invalidateNewChatIntent, pinNewChatRoute } from '@/store/profile'
import { type SessionResumeRequest, setResumeExhaustedSessionId } from '@/store/session'
import type { SessionProfileRoute } from '@/store/session-request-router'
import {
  beginResumeVisit,
  expireResumeVisit,
  rememberResumeRuntime,
  restoreResumeVisit,
  resumeRetryOwner
} from '@/store/session-resume-visit'
import { markSelectionRestore } from '@/store/session-states'

import { useResumeReattach, useResumeStallReattach } from './use-resume-reattach'
import {
  MAX_RESUME_RETRIES,
  noteManualResumeRetry,
  type ResumeAttemptOptions,
  resumeRetryDelayMs
} from './use-session-actions/resume-latches'
import { $historySignIn } from './use-session-actions/transcript-reauth'

function shouldDispatchRouteResume(params: {
  alreadyActive: boolean
  creatingSession: boolean
  explicitlyRequested: boolean
  freshDraftReady: boolean
  gatewayBecameOpen: boolean
  pathnameChanged: boolean
  routedSessionId: string
  stuckOnRoutedSession: boolean
}): boolean {
  if (params.creatingSession) {
    return false
  }

  const pendingSignIn = $historySignIn.get()
  // The prompt itself ends the automatic retries. A legacy remote has no id to clear it by, so it still retries.
  const signInLatched =
    !params.pathnameChanged &&
    !params.explicitlyRequested &&
    pendingSignIn?.storedSessionId === params.routedSessionId &&
    Boolean(pendingSignIn.connectionId)

  if (signInLatched) {
    return false
  }

  const shouldResume =
    params.pathnameChanged ||
    (params.gatewayBecameOpen && !params.freshDraftReady) ||
    params.stuckOnRoutedSession ||
    params.explicitlyRequested

  return (params.gatewayBecameOpen || params.explicitlyRequested || !params.alreadyActive) && shouldResume
}

interface RouteResumeOptions {
  activeSessionId: string | null
  activeSessionIdRef: MutableRefObject<string | null>
  creatingSessionRef: MutableRefObject<boolean>
  currentView: string
  freshDraftReady: boolean
  gatewayState: string | undefined
  // The location came from Back, Forward or an address, not from an in-app navigation.
  historyTraversal?: boolean
  locationPathname: string
  locationSearch?: string
  resumeSession: (
    sessionId: string,
    focus: boolean,
    ownerRoute?: SessionProfileRoute,
    options?: ResumeAttemptOptions
  ) => Promise<unknown>
  // Stored-session id whose most recent resume failed terminally (set by
  // useSessionActions, mirrored from $resumeFailedSessionId). While this equals
  // routedSessionId the window would otherwise latch on the loader forever, so
  // the bounded-retry effect below re-attempts the resume.
  resumeFailedSessionId: string | null
  // Stored-session id whose bounded auto-retry has EXHAUSTED (mirrored from
  // $resumeExhaustedSessionId). Only resumeSession clears this latch (manual
  // Retry / reconnect / reselect) — the auto-retry loop never does — so its
  // armed->cleared edge is an unambiguous "give me a fresh backoff cycle"
  // signal the effect below uses to reset the attempt counter.
  resumeExhaustedSessionId: string | null
  sessionResumeRequest: SessionResumeRequest | null
  routedSessionId: string | null
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>
  selectedStoredSessionId: string | null
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  startFreshSessionDraft: (
    options:
      | boolean
      | {
          preserveProfileSwitch?: boolean
          preserveRoute?: boolean
          replaceRoute?: boolean
          revealWorkspace?: boolean
          rotateFreshDraftKey?: boolean
        }
  ) => unknown
}

// Bounded auto-retry for a stranded session window. A resume can fail terminally
// (gateway RPC reject + REST fallback failure) on a transiently wedged backend —
// dead provider key, a runaway turn hogging the dispatcher, flaky DNS. Without a
// retry the loader latches forever. We retry with backoff, capped, so a
// genuinely dead backend doesn't hot-loop the resume (MAX_RESUME_RETRIES /
// resumeRetryDelayMs, shared with useResumeReattach).

function routeOwnerForSession(
  routedSessionId: string | null,
  locationSearch: string | undefined
): SessionProfileRoute | null {
  if (!routedSessionId) {
    return null
  }

  if (locationSearch !== undefined) {
    return sessionRouteOwner(locationSearch)
  }

  if (typeof window === 'undefined') {
    return null
  }

  const raw = window.location.hash.replace(/^#/, '')

  return routeSessionId(raw) === routedSessionId ? routeSessionOwnerFromHash() : null
}

function routeOwnerForNewChat(
  locationSearch: string | undefined,
  allowOuterLocalFallback = false
): SessionProfileRoute | null {
  if (!supportsBrowserDraftUrl()) {
    return null
  }

  const hashOwner = locationSearch !== undefined ? sessionRouteOwner(locationSearch) : browserDraftOwnerFromHash()

  if (hashOwner) {
    return hashOwner
  }

  return allowOuterLocalFallback ? browserOuterLocalDraftOwner() : null
}

function routeOwnerKeyFor(owner: SessionProfileRoute | null): string {
  return owner ? `${owner.connectionId}\0${owner.profile}` : ''
}

function routeTransition(
  lastPathname: string | null,
  lastOwnerKey: string,
  nextPathname: string,
  nextOwnerKey: string
): { ownerChangedOnSamePath: boolean; pathnameChanged: boolean } {
  const ownerChangedOnSamePath = lastPathname === nextPathname && lastOwnerKey !== nextOwnerKey

  return {
    ownerChangedOnSamePath,
    pathnameChanged: lastPathname !== nextPathname || ownerChangedOnSamePath
  }
}

/** Closing Settings over a chat queues no request, so it re-enters that chat the way Back does. */
function returnsToChat(lastChatRef: MutableRefObject<string>, chat: string, historyTraversal: boolean): boolean {
  const sameChat = chat === lastChatRef.current
  lastChatRef.current = chat

  return historyTraversal || sameChat
}

function reconcileResumeVisit(
  pathnameChanged: boolean,
  locationPathname: string,
  handledSequence: number,
  ownerChangedOnSamePath: boolean,
  routeOwner: SessionProfileRoute | null,
  routedSessionId: string | null,
  selectedStoredSessionId: string | null,
  runtimes: Map<string, string>,
  activeSessionId: string | null,
  returning: boolean
) {
  const cachedRuntime = routedSessionId ? runtimes.get(routedSessionId) : undefined
  const alreadyActive =
    !ownerChangedOnSamePath &&
    routedSessionId === selectedStoredSessionId &&
    Boolean(cachedRuntime) &&
    cachedRuntime === activeSessionId

  // Retire the previous visit on navigation even offline, not on a retry
  // or a same-runtime compression that advances the URL.
  if (pathnameChanged && !alreadyActive && (routedSessionId || isNewChatRoute(locationPathname))) {
    expireResumeVisit(handledSequence)

    // Back, Forward or closing Settings over a chat queues no request, so the agent
    // named in its history entry starts the new visit, offline or not.
    if (returning && routedSessionId) {
      restoreResumeVisit(routedSessionId, routeOwner)
    }
  } else if (alreadyActive && routedSessionId) {
    rememberResumeRuntime(routedSessionId, cachedRuntime, routeOwner)
  }

  return { alreadyActive, activeRuntime: alreadyActive ? cachedRuntime : undefined }
}

function isPendingResumeRequest(
  sessionResumeRequest: SessionResumeRequest | null,
  routedSessionId: string | null,
  handledSequence: number
): boolean {
  return Boolean(
    routedSessionId &&
    sessionResumeRequest?.sessionId === routedSessionId &&
    sessionResumeRequest.sequence > handledSequence
  )
}

function syncRoutedBrowserUrl(
  currentView: string,
  routedSessionId: string | null,
  sessionResumeRequest: SessionResumeRequest | null,
  routeOwner: SessionProfileRoute | null,
  draftOwner: SessionProfileRoute | null,
  explicitlyRequested: boolean
): void {
  if (currentView !== 'chat') {
    return
  }

  const liveDraftOwner = !routedSessionId && draftOwner ? browserDraftOwnerFromHash() : null
  const urlOwner = routedSessionId
    ? ((explicitlyRequested ? sessionResumeRequest?.ownerRoute : undefined) ?? routeOwner)
    : liveDraftOwner && routeOwnerKeyFor(liveDraftOwner) === routeOwnerKeyFor(draftOwner)
      ? draftOwner
      : null

  if (urlOwner) {
    clearStaleBrowserProfileSearch(urlOwner)
  }
}

// Record which agent this resume is for, before it and every retry read it.
function enterResumeVisit({
  boot,
  handledResumeRequestRef,
  request,
  routeOwner,
  routedSessionId,
  runtimeId
}: {
  boot: boolean
  handledResumeRequestRef: MutableRefObject<number>
  request: SessionResumeRequest | null
  routeOwner: SessionProfileRoute | null
  routedSessionId: string
  runtimeId: string | undefined
}): void {
  if (request) {
    handledResumeRequestRef.current = request.sequence
    beginResumeVisit(request, runtimeId)
  } else if (boot) {
    // A reload keeps only the address, so it says whose chat this is.
    restoreResumeVisit(routedSessionId, routeOwner)
  }

  // The window's FIRST resume re-attaches the pre-reload route rather than
  // navigating anywhere, so the selection listener must not home focus/tabs to
  // the workspace over the persisted layout (see markSelectionRestore).
  // One-shot: consumed by the selection change resumeSession makes
  // synchronously at entry.
  if (boot) {
    markSelectionRestore()
  }
}

// Resume the routed session with the owner route / snapshot mode carried by an
// explicit resume request for that same session.
function dispatchRouteResume(
  resumeSession: RouteResumeOptions['resumeSession'],
  routedSessionId: string,
  sessionResumeRequest: SessionResumeRequest | null,
  routeOwner: SessionProfileRoute | null,
  explicitlyRequested: boolean
): void {
  const ownerRoute =
    (explicitlyRequested ? sessionResumeRequest?.ownerRoute : undefined) ??
    resumeRetryOwner(routedSessionId, routeOwner)

  if (explicitlyRequested && sessionResumeRequest?.authoritativeSnapshot) {
    void resumeSession(routedSessionId, true, ownerRoute, { authoritativeSnapshot: true })
  } else if (ownerRoute) {
    void resumeSession(routedSessionId, true, ownerRoute)
  } else {
    void resumeSession(routedSessionId, true)
  }
}

/** Manual Retry on the exhausted-resume overlay: keep a secondary pop-out,
 *  explicit hash route owner, or relayed peer window pinned to its URL owner so
 *  a conflicting remembered hint for the same stored id on another gateway
 *  cannot hijack the retry. */
export function retryManualRouteResume(resumeSession: RouteResumeOptions['resumeSession'], sessionId: string): void {
  const hashOwner =
    typeof window !== 'undefined' && routeSessionId(window.location.hash.replace(/^#/, '')) === sessionId
      ? routeSessionOwnerFromHash()
      : null
  const browserWindowOwner = isBrowserHostedDesktop()
    ? resumeRetryOwner(sessionId, hashOwner)
    : (hashOwner ?? undefined)

  // A manual Retry never waits behind the request it is retrying, and restarts
  // the automatic stall schedule from this click.
  noteManualResumeRetry(sessionId)

  if (browserWindowOwner) {
    void resumeSession(sessionId, true, browserWindowOwner, { fresh: true })
  } else {
    void resumeSession(sessionId, true, undefined, { fresh: true })
  }
}

// HashRouter boot edge case: pathname briefly reads `/` before the hash is
// parsed. If the hash references a real session, defer; resume picks it up
// next tick. Without this, ctrl+R on `#/:sessionId` flashes 5 loading states.
function rawHashLooksLikeSession(): boolean {
  if (typeof window === 'undefined') {
    return false
  }

  const path = routePathname(window.location.hash.replace(/^#/, ''))

  if (!path || path === '/') {
    return false
  }

  return (
    !path.startsWith('/settings') &&
    !path.startsWith('/capabilities') &&
    !path.startsWith('/messaging') &&
    !path.startsWith('/artifacts')
  )
}

function adoptDraftOwnerIfNeeded(
  draftOwner: SessionProfileRoute,
  pathnameChanged: boolean,
  traversedHistory: boolean,
  reconcilePreservedDraft: boolean
): void {
  if (isRoutedDraftOwnerActive(draftOwner)) {
    return
  }

  const explicitNavigation = pathnameChanged || traversedHistory

  if (!explicitNavigation && isRoutedDraftSupersededByPick(draftOwner)) {
    return
  }

  if (reconcilePreservedDraft && !explicitNavigation) {
    adoptRoutedNewChatOwner(draftOwner, { preserveFailureRetry: true })
  } else {
    adoptRoutedNewChatOwner(draftOwner)
  }
}

function syncNewChatDraftRoute({
  activeSessionId,
  bootResumeRef,
  draftOwner,
  freshDraftReady,
  gatewayBecameOpen,
  preserveUnhandledHash,
  pathnameChanged,
  reconcilePreservedDraft,
  selectedStoredSessionId,
  startFreshSessionDraft,
  traversedHistory
}: {
  activeSessionId: string | null
  bootResumeRef: MutableRefObject<boolean>
  draftOwner: SessionProfileRoute | null
  freshDraftReady: boolean
  gatewayBecameOpen: boolean
  preserveUnhandledHash: boolean
  pathnameChanged: boolean
  reconcilePreservedDraft: boolean
  selectedStoredSessionId: string | null
  startFreshSessionDraft: RouteResumeOptions['startFreshSessionDraft']
  traversedHistory: boolean
}): void {
  const needsDraftReset = Boolean(selectedStoredSessionId || activeSessionId || !freshDraftReady)
  const isColdRestore = bootResumeRef.current && !selectedStoredSessionId && !activeSessionId

  if (!draftOwner) {
    if (needsDraftReset) {
      bootResumeRef.current = false
      startFreshSessionDraft({
        ...(preserveUnhandledHash ? { preserveRoute: true } : {}),
        replaceRoute: true,
        ...(isColdRestore ? { revealWorkspace: false } : {}),
        rotateFreshDraftKey: false
      })
    }

    return
  }

  if (!needsDraftReset && !pathnameChanged && !gatewayBecameOpen && !traversedHistory && !reconcilePreservedDraft) {
    return
  }

  if (needsDraftReset) {
    bootResumeRef.current = false
    startFreshSessionDraft({
      preserveProfileSwitch: true,
      preserveRoute: true,
      replaceRoute: true,
      ...(isColdRestore ? { revealWorkspace: false } : {}),
      rotateFreshDraftKey: false
    })
  }

  adoptDraftOwnerIfNeeded(draftOwner, pathnameChanged, traversedHistory, reconcilePreservedDraft)
}

interface PendingPopstate {
  intent: number
  locationKey: string
}

function browserLocationKey(): string {
  return typeof window === 'undefined' || !window.location ? '' : `${window.location.search}|${window.location.hash}`
}

function explicitPopstateDraftOwner(): SessionProfileRoute | null {
  const hashOwner = browserDraftOwnerFromHash()

  if (hashOwner) {
    return hashOwner
  }

  const rawHash =
    typeof window === 'undefined' || !window.location ? '' : window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE

  return isNewChatRoute(rawHash) ? browserOuterLocalDraftOwner() : null
}

function readMatchingPopstateTraversal(popstateTargetRef: MutableRefObject<null | PendingPopstate>): boolean {
  const pending = popstateTargetRef.current

  if (!pending) {
    return false
  }

  if (pending.locationKey === browserLocationKey() && pending.intent === currentNewChatIntent()) {
    return true
  }

  popstateTargetRef.current = null

  return false
}

function shouldPreserveUnhandledDraftHash(locationSearch: string | undefined): boolean {
  return !supportsBrowserDraftUrl() && Boolean(locationSearch || routeNewChatOwnerFromHash())
}

export function useRouteResume({
  activeSessionId,
  activeSessionIdRef,
  creatingSessionRef,
  currentView,
  freshDraftReady,
  gatewayState,
  historyTraversal = false,
  locationPathname,
  locationSearch,
  resumeSession,
  resumeFailedSessionId,
  resumeExhaustedSessionId,
  sessionResumeRequest,
  routedSessionId,
  runtimeIdByStoredSessionIdRef,
  selectedStoredSessionId,
  selectedStoredSessionIdRef,
  startFreshSessionDraft
}: RouteResumeOptions) {
  const lastPathnameRef = useRef<string | null>(null)
  const lastRouteOwnerKeyRef = useRef<string>('')
  // The chat last on screen. It outlives a detour through Settings or another page.
  const lastChatRef = useRef('')
  const seenGatewayStateRef = useRef(false)
  const wasGatewayOpenRef = useRef(false)
  // True until the FIRST resume this window dispatches. That resume is the
  // cold-start restore of a route that was already loaded before the reload —
  // a re-attachment, not a navigation — so it must not home focus/tabs to the
  // workspace (which would clobber the persisted active tab; ⌘R always landed
  // on main). Every later resume is a real navigation and homes as usual.
  const bootResumeRef = useRef(true)
  // Per-session retry bookkeeping for the bounded auto-retry effect below. Keyed
  // by the session id we're retrying so switching chats resets the counter.
  const retrySessionIdRef = useRef<string | null>(null)
  const retryAttemptRef = useRef(0)
  // Tracks the previous exhausted-latch value so we can detect its armed->cleared
  // edge. resumeSession clears $resumeExhaustedSessionId on a manual Retry /
  // reconnect / reselect; that transition is our cue to reset the attempt counter
  // for a fresh backoff cycle on the SAME session (the auto-retry loop itself
  // never touches this latch, so it can't spuriously trigger the reset).
  const prevResumeExhaustedRef = useRef<string | null>(null)
  const handledResumeRequestRef = useRef(0)
  const popstateTargetRef = useRef<null | PendingPopstate>(null)
  const [popstateTick, setPopstateTick] = useState(0)
  const preservedDraftReconcile = useStore($preservedDraftReconcile)
  const lastReconcileRef = useRef(preservedDraftReconcile)
  const routeOwner = routeOwnerForSession(routedSessionId, locationSearch)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- one-shot browser history traversal target, not an atom mirror
  useEffect(() => {
    if (typeof window === 'undefined') {
      return
    }

    const onPopstate = () => {
      const explicitOwner = explicitPopstateDraftOwner()

      if (explicitOwner) {
        clearPendingDraftPick()
        pinNewChatRoute(explicitOwner)
      } else if (supportsBrowserDraftUrl()) {
        clearPendingDraftPick()
        invalidateNewChatIntent()
      }

      popstateTargetRef.current = { intent: currentNewChatIntent(), locationKey: browserLocationKey() }
      setPopstateTick(tick => tick + 1)
    }

    window.addEventListener('popstate', onPopstate)

    return () => window.removeEventListener('popstate', onPopstate)
  }, [])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const traversedHistory = readMatchingPopstateTraversal(popstateTargetRef)
    const currentRouteOwner = routeOwnerForSession(routedSessionId, locationSearch)
    const currentDraftOwner = isNewChatRoute(locationPathname)
      ? routeOwnerForNewChat(locationSearch, traversedHistory && lastPathnameRef.current !== null)
      : null
    const currentRouteOwnerKey = routeOwnerKeyFor(currentRouteOwner ?? currentDraftOwner)
    const gatewayOpen = gatewayState === 'open'
    const { ownerChangedOnSamePath, pathnameChanged } = routeTransition(
      lastPathnameRef.current,
      lastRouteOwnerKeyRef.current,
      locationPathname,
      currentRouteOwnerKey
    )
    // Fire only on a genuine closed->open transition (a reconnect). seenGatewayStateRef
    // stays false until the first effect run, so a session that mounts with the gateway
    // already open is not mistaken for "became open" and does not double-resume with the
    // pathname-driven initial resume below.
    const gatewayBecameOpen = seenGatewayStateRef.current && !wasGatewayOpenRef.current && gatewayOpen
    const explicitlyRequested = isPendingResumeRequest(
      sessionResumeRequest,
      routedSessionId,
      handledResumeRequestRef.current
    )
    lastPathnameRef.current = locationPathname
    lastRouteOwnerKeyRef.current = currentRouteOwnerKey
    seenGatewayStateRef.current = true
    wasGatewayOpenRef.current = gatewayOpen
    syncRoutedBrowserUrl(
      currentView,
      routedSessionId,
      sessionResumeRequest,
      currentRouteOwner,
      currentDraftOwner,
      explicitlyRequested
    )

    if (currentView !== 'chat') {
      popstateTargetRef.current = null
      lastReconcileRef.current = preservedDraftReconcile

      return
    }

    const { alreadyActive, activeRuntime } = reconcileResumeVisit(
      pathnameChanged,
      locationPathname,
      handledResumeRequestRef.current,
      ownerChangedOnSamePath,
      currentRouteOwner,
      routedSessionId,
      selectedStoredSessionIdRef.current,
      runtimeIdByStoredSessionIdRef.current,
      activeSessionIdRef.current,
      returnsToChat(lastChatRef, `${locationPathname}\0${currentRouteOwnerKey}`, historyTraversal)
    )

    if (!gatewayOpen) {
      return
    }

    const reconcilePreservedDraft = preservedDraftReconcile !== lastReconcileRef.current
    lastReconcileRef.current = preservedDraftReconcile
    popstateTargetRef.current = null

    if (routedSessionId) {
      // Self-heal a desynced view: the route points at a session that isn't the
      // loaded one. A create/stream race can leave selected/active null while
      // the route stays on /:sid (symptom: brand-new chat shows "Thinking" then
      // an empty transcript even though the turn completed and persisted). The
      // pathname didn't change, so the normal gate would skip and the view stays
      // stuck empty forever. selectedStoredSessionIdRef is set synchronously at
      // resume entry, so this can't loop; the resume's cached fast-path restores
      // the already-streamed messages without a refetch.
      //
      // Crucially this must NOT fire during a /:sid -> /new transition, where
      // startFreshSessionDraft nulls selected/active one render before the
      // pathname flips to / (same null+/:sid signature). freshDraftReady is the
      // discriminator: it's true while heading into a blank new chat, false when
      // genuinely stranded on a routed session.
      //
      // Also must NOT fire when create/fork already moved selection + runtime to
      // a new session B while the router still shows stale A (#66057). That looks
      // "stuck on A" but resuming A yanks the UI back off the new chat.
      //
      // Scope this suppression to an active pending-create hold only. Once
      // creatingSessionRef drops (route caught up, user left, or the safety
      // timeout), a lingering A-route / B-selection mismatch must be able to
      // self-heal via stuckOnRoutedSession — otherwise ChatView stays in its
      // route/selection loading state forever after a stuck navigate.
      const selectionMovedAheadOfRoute =
        creatingSessionRef.current &&
        Boolean(selectedStoredSessionIdRef.current) &&
        selectedStoredSessionIdRef.current !== routedSessionId &&
        Boolean(activeSessionIdRef.current)

      const stuckOnRoutedSession =
        routedSessionId !== selectedStoredSessionIdRef.current && !freshDraftReady && !selectionMovedAheadOfRoute

      if (
        shouldDispatchRouteResume({
          alreadyActive,
          creatingSession: creatingSessionRef.current,
          explicitlyRequested,
          freshDraftReady,
          gatewayBecameOpen,
          pathnameChanged,
          routedSessionId,
          stuckOnRoutedSession
        })
      ) {
        enterResumeVisit({
          boot: bootResumeRef.current,
          handledResumeRequestRef,
          request: explicitlyRequested ? sessionResumeRequest : null,
          routeOwner: currentRouteOwner,
          routedSessionId,
          runtimeId: activeRuntime
        })
        bootResumeRef.current = false

        dispatchRouteResume(
          resumeSession,
          routedSessionId,
          sessionResumeRequest,
          currentRouteOwner,
          explicitlyRequested
        )
      }

      return
    }

    // A sleep/wake WS reconnect can reopen on a new-chat route while the active
    // runtime session is still the user's current chat. The gateway re-opened;
    // nothing navigated. Forcing a fresh draft here is what turned every
    // Windows/macOS sleep/wake cycle into a brand-new session and parked the
    // previous chat in the sidebar (#53374). Preserve the active chat instead.
    if (isNewChatRoute(locationPathname) && gatewayBecameOpen && activeSessionId && !freshDraftReady) {
      return
    }

    if (isNewChatRoute(locationPathname) && !creatingSessionRef.current && !rawHashLooksLikeSession()) {
      expireResumeVisit(handledResumeRequestRef.current)
      syncNewChatDraftRoute({
        activeSessionId,
        bootResumeRef,
        draftOwner: currentDraftOwner,
        freshDraftReady,
        gatewayBecameOpen,
        pathnameChanged,
        preserveUnhandledHash: shouldPreserveUnhandledDraftHash(locationSearch),
        reconcilePreservedDraft,
        selectedStoredSessionId,
        startFreshSessionDraft,
        traversedHistory
      })
    }
  }, [
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    freshDraftReady,
    gatewayState,
    historyTraversal,
    locationPathname,
    locationSearch,
    popstateTick,
    preservedDraftReconcile,
    resumeSession,
    sessionResumeRequest,
    routedSessionId,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId,
    selectedStoredSessionIdRef,
    startFreshSessionDraft
  ])

  // Bounded auto-retry: when the routed session's resume failed terminally
  // (resumeFailedSessionId matches the route), schedule a backoff retry so the
  // window recovers on its own instead of latching the loader forever. This is
  // the safety net the main effect above can't provide: after a failed resume,
  // selectedStoredSessionIdRef.current already equals the route (resumeSession
  // sets it synchronously at entry) and the pathname/gateway are unchanged, so
  // none of stuckOnRoutedSession / pathnameChanged / gatewayBecameOpen fire
  // again. resumeSession clears resumeFailedSessionId on its next attempt; a
  // success keeps it clear (the effect's guard then no-ops), a repeat failure
  // re-arms it and we back off further, capped at MAX_RESUME_RETRIES.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    // Detect the exhausted-latch armed->cleared edge for the current route. Only
    // resumeSession clears $resumeExhaustedSessionId (manual Retry / reconnect /
    // reselect) — the auto-retry loop never touches it — so this transition
    // uniquely means "the user asked for another go." Reset the attempt counter
    // for a fresh bounded backoff cycle on the SAME session. Without this,
    // retryAttemptRef stays pinned at MAX after exhaustion (the !stranded reset
    // below only fires on a route CHANGE to a different session), so a manual
    // retry on the same stranded session would get exactly ONE attempt and then
    // immediately re-arm the exhausted error — never the renewed backoff cycle
    // the store/session.ts + use-session-actions.ts comments promise. (Point 2)
    const wasExhausted = prevResumeExhaustedRef.current
    prevResumeExhaustedRef.current = resumeExhaustedSessionId

    if (wasExhausted && wasExhausted === routedSessionId && resumeExhaustedSessionId !== wasExhausted) {
      retrySessionIdRef.current = routedSessionId
      retryAttemptRef.current = 0
    }

    if (currentView !== 'chat' || gatewayState !== 'open') {
      return
    }

    const stranded =
      Boolean(routedSessionId) && resumeFailedSessionId === routedSessionId && !creatingSessionRef.current

    if (!stranded) {
      // Route moved off the stranded session (or it recovered) — reset the
      // counter so a future failure on another session starts fresh, and clear
      // any exhausted-latch armed for a session we're no longer viewing (never
      // the current route: that's the error state we want to keep showing).
      // resumeSession also clears it on a fresh attempt; this covers a plain
      // route-change away from the stranded window.
      if (retrySessionIdRef.current !== routedSessionId) {
        retrySessionIdRef.current = null
        retryAttemptRef.current = 0
        setResumeExhaustedSessionId(current => (current && current !== routedSessionId ? null : current))
      }

      return
    }

    // New stranded session id → reset the attempt counter.
    if (retrySessionIdRef.current !== routedSessionId) {
      retrySessionIdRef.current = routedSessionId
      retryAttemptRef.current = 0
    }

    if (retryAttemptRef.current >= MAX_RESUME_RETRIES) {
      // Give up auto-retrying a persistently dead backend; the user can still
      // reconnect / reselect (which resets the counter via the branch above).
      // Surface an explicit error + manual Retry in the chat view instead of
      // spinning the loader forever — resumeSession (manual Retry / reconnect /
      // reselect) clears this latch and resets the counter for a fresh cycle.
      setResumeExhaustedSessionId(routedSessionId)

      return
    }

    const attempt = retryAttemptRef.current
    const sessionId = routedSessionId as string

    const timer = setTimeout(() => {
      // Re-check liveness at fire time: a resume may have landed while we waited.
      if (
        creatingSessionRef.current ||
        selectedStoredSessionIdRef.current !== sessionId ||
        activeSessionIdRef.current !== null
      ) {
        return
      }

      // Consume an attempt ONLY now that a resume is actually dispatching.
      // Incrementing at schedule time (the old behavior) let unrelated dep
      // changes during the 1s–8s backoff window — a transient gatewayState
      // flip, a non-referentially-stable resumeSession — clear the pending
      // timer and re-run the effect, burning an attempt without any resume
      // having fired. A flapping backend could then hit MAX in a couple of
      // re-renders with far fewer than MAX real attempts. (Point 3)
      retryAttemptRef.current += 1
      const windowOwner = resumeRetryOwner(sessionId, routeOwnerForSession(sessionId, locationSearch))

      if (windowOwner) {
        void resumeSession(sessionId, true, windowOwner)
      } else {
        void resumeSession(sessionId, true)
      }
    }, resumeRetryDelayMs(attempt))

    return () => clearTimeout(timer)
  }, [
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    gatewayState,
    locationSearch,
    resumeSession,
    resumeFailedSessionId,
    resumeExhaustedSessionId,
    routedSessionId,
    selectedStoredSessionIdRef
  ])

  useResumeReattach({
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    resumeSession,
    routeOwner,
    routedSessionId,
    selectedStoredSessionIdRef
  })

  useResumeStallReattach({
    activeSessionId,
    activeSessionIdRef,
    creatingSessionRef,
    currentView,
    resumeExhaustedSessionId,
    resumeFailedSessionId,
    resumeSession,
    routeOwner,
    routedSessionId,
    selectedStoredSessionIdRef
  })
}
