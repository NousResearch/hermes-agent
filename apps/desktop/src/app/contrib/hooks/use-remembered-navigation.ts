import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { $diskPluginsScanPending } from '@/contrib/runtime-loader'
import { getSession } from '@/hermes'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { announceNewSessionDraftKey } from '@/store/composer'
import {
  type FocusedChat,
  focusedChatRow,
  getLastFocusedChat,
  ownerHasListed,
  setLastFocusedChat
} from '@/store/last-focused-chat'
import {
  $sessionResumeRequest,
  forgetSessionOwnerHintsForSession,
  getRememberedRoute,
  getRememberedSessionId,
  getSessionOwnerHint,
  ownedSessionRowById,
  requestSessionResume,
  resolveComposerSessionKey,
  sessionBelongsToProfile,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow,
  setRememberedRoute,
  setRememberedSessionId,
  setSessionOwnerHint
} from '@/store/session'
import {
  isBrowserWindow,
  isHudWindow,
  isPeerInstanceWindow,
  windowConnectionOverride,
  windowProfileOverride
} from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { appViewForPath, isOverlayView, NEW_CHAT_ROUTE, routeSessionId, sessionRoute } from '../../routes'

import { resolveRememberedSessionId } from './remembered-session'

/**
 * Cold-start restore and persistence of where the window was: the startup agent's
 * remembered route / chat (per profile, #67709) and the one last chat on screen
 * across every agent with its owner (#167578). One effect owns both so the
 * initial `/` cannot overwrite remembered history before it is read.
 */

export type RememberedSession = Pick<
  SessionInfo,
  '_lineage_root_id' | 'connection_id' | 'id' | 'parent_session_id' | 'profile' | 'source'
>

// How long a cold start holds out for the remembered chat's owner to list its
// chats. Another connection (an SSH or remote gateway) can answer well after the
// startup agent does; past this, the owner is treated as gone.
const FOCUSED_OWNER_WAIT_MS = 10_000

interface ColdStartRestoreContext {
  activeProfile: string
  /** True once the remembered chat's owner has had FOCUSED_OWNER_WAIT_MS to list its chats. */
  focusedOwnerWaitOver: boolean
  /** Flips on the first key or pointer press since the window was shown: it ends every pending restore. */
  userInput: UserInputLatch
  creatingSessionRef?: { readonly current: boolean }
  diskPluginsScanPending: boolean
  leftNewChatRef: { current: boolean }
  locationPathname: string
  navigate: (to: string, options?: { replace?: boolean }) => void
  resumeLastSession: boolean | undefined
  sessions: readonly RememberedSession[]
}

function findStoredSessionRow(sessions: readonly RememberedSession[], id: string): RememberedSession | undefined {
  return sessions.find(session => sessionMatchesStoredId(session, id))
}

/**
 * The same owner hygiene the click path (`openStoredSession`) applies to a list
 * row: an untagged row is owned by the ambient backend, so a stale explicit hint
 * must not survive into pathname-driven resume (#97809).
 */
function repairOwnerHintsForRestore(sessions: readonly RememberedSession[], id: string): void {
  const row = findStoredSessionRow(sessions, id)

  if (!row) {
    return
  }

  const ownerRoute = sessionOwnerRouteFromRow(row)

  if (ownerRoute) {
    setSessionOwnerHint(id, ownerRoute)
  } else {
    forgetSessionOwnerHintsForSession(id)
  }
}

/**
 * Reopen the chat on screen at quit through the owner it was remembered with,
 * whichever agent that is. Only a listed row that still names that exact owner
 * qualifies; a deleted chat, or one whose agent is gone, drops the entry so the
 * startup agent's own remembered chat restores instead.
 */
function tryRestoreFocusedChat({ navigate, sessions }: ColdStartRestoreContext, chat: FocusedChat | null): boolean {
  if (!chat) {
    return false
  }

  const row = focusedChatRow(sessions, chat)
  const ownerRoute = row?.source === 'subagent' ? undefined : sessionOwnerRouteFromRow(row)

  if (!ownerRoute) {
    setLastFocusedChat(null, undefined)

    return false
  }

  // The click path's owner pinning (openStoredSessionFromWiring): the resume
  // dials this row's backend, never the active profile's.
  setSessionOwnerHint(chat.id, ownerRoute)
  requestSessionResume(chat.id, ownerRoute)
  announceNewSessionDraftKey(resolveComposerSessionKey(chat.id, sessions))
  navigate(sessionRoute(chat.id), { replace: true })

  return true
}

function tryRestoreRememberedRoute(
  { activeProfile, navigate, sessions }: ColdStartRestoreContext,
  route: null | string,
  routeSession: null | string
): boolean {
  const restorableRouteSession =
    routeSession && findStoredSessionRow(sessions, routeSession)?.source !== 'subagent' ? routeSession : null

  if (
    route &&
    route !== NEW_CHAT_ROUTE &&
    !isOverlayView(appViewForPath(route)) &&
    (!routeSession || (restorableRouteSession && sessionBelongsToProfile(sessions, routeSession, activeProfile)))
  ) {
    // The user may have started typing on the fresh chat while the backend was
    // still coming up; the composer moves that draft onto the restored session (#114122).
    if (routeSession) {
      repairOwnerHintsForRestore(sessions, routeSession)
    }

    announceNewSessionDraftKey(routeSession && resolveComposerSessionKey(routeSession, sessions))
    navigate(route, { replace: true })

    return true
  }

  // A remembered route carried a session id we can no longer validate —
  // clear the stale entry so the next cold start won't re-try it.
  if (routeSession) {
    setRememberedRoute(null, activeProfile)
  }

  return false
}

/**
 * The route on screen now, query included. HashRouter keeps it in `location.hash`, and a direct
 * hash write (tour steps, settings deep links) moves it before the router
 * re-renders this hook with the new pathname.
 */
function liveRoutePath(): string {
  return window.location.hash.replace(/^#/, '') || NEW_CHAT_ROUTE
}

function restoreRememberedSession(
  { activeProfile, creatingSessionRef, leftNewChatRef, navigate, sessions, userInput }: ColdStartRestoreContext,
  last: string
): void {
  // Fast path: a listed, non-delegate row restores directly without a by-id fetch.
  if (
    findStoredSessionRow(sessions, last)?.source !== 'subagent' &&
    sessionBelongsToProfile(sessions, last, activeProfile)
  ) {
    repairOwnerHintsForRestore(sessions, last)
    announceNewSessionDraftKey(resolveComposerSessionKey(last, sessions))
    navigate(sessionRoute(last), { replace: true })

    return
  }

  // Unlisted (or delegate row in a list slice): resolve by id. A delegate child
  // repairs to its parent (#56983), an orphan or foreign-profile id clears, and
  // a fetch failure keeps the remembered value for the next launch.
  // The route is `/` here, so only a departure from now on may cancel this restore.
  leftNewChatRef.current = false
  void resolveRememberedSessionId(last, getSession)
    .then(async remembered => {
      if (!remembered) {
        setRememberedSessionId(null, activeProfile)

        return
      }

      // A row the list slice omits is not proof the id is stale: listed rows
      // keep the synchronous list+profile gate, unlisted ones settle ownership
      // against the fetched row (authoritative by id).
      const listed = sessions.some(row => sessionMatchesStoredId(row, remembered))

      if (listed && !sessionBelongsToProfile(sessions, remembered, activeProfile)) {
        setRememberedSessionId(null, activeProfile)

        return
      }

      const ownedRow = listed ? undefined : await ownedSessionRowById(remembered, activeProfile, getSession)

      if (!listed && !ownedRow) {
        setRememberedSessionId(null, activeProfile)

        return
      }

      // Do not hijack if the user started creating a session or navigated
      // away from `/` while the remembered-session lookup was in flight. The
      // live hash also catches a route change this hook has not rendered yet.
      if (
        userInput.acted ||
        creatingSessionRef?.current ||
        leftNewChatRef.current ||
        liveRoutePath() !== NEW_CHAT_ROUTE
      ) {
        return
      }

      if (ownedRow) {
        // Same owner hygiene as the listed path, sourced from the fetched
        // row: a connection-tagged row pins its exact route, an untagged one
        // drops a stale hint (#97809).
        const ownerRoute = sessionOwnerRouteFromRow(ownedRow)

        if (ownerRoute) {
          setSessionOwnerHint(remembered, ownerRoute)
        } else {
          forgetSessionOwnerHintsForSession(remembered)
        }
      } else {
        repairOwnerHintsForRestore(sessions, remembered)
      }

      announceNewSessionDraftKey(resolveComposerSessionKey(remembered, sessions))
      setRememberedSessionId(remembered, activeProfile)
      navigate(sessionRoute(remembered), { replace: true })
    })
    .catch(() => undefined)
}

/**
 * The listed row on screen for a routed id. Same-id twins (#92454) are told apart by the
 * owner the chat was last opened through: the explicit resume request, else its only hint.
 */
function routedOwnerRow(sessions: readonly RememberedSession[], id: string): RememberedSession | undefined {
  const rows = sessions.filter(row => sessionMatchesStoredId(row, id))
  const request = $sessionResumeRequest.get()
  const owner = (request?.sessionId === id ? request.ownerRoute : undefined) ?? getSessionOwnerHint(id)

  if (!owner) {
    return rows.length === 1 ? rows[0] : undefined
  }

  return rows.find(row => {
    const route = sessionOwnerRouteFromRow(row)

    return route?.connectionId === owner.connectionId && route.profile === (owner.targetProfile ?? owner.profile)
  })
}

/** Remember the routed chat for the next launch whatever agent owns it; a delegate child stands in for its parent. */
function rememberFocusedChat(sessions: readonly RememberedSession[], routedSessionId: string): void {
  const routed = routedOwnerRow(sessions, routedSessionId)
  const id = routed?.source === 'subagent' ? routed.parent_session_id || null : routedSessionId
  const row = id === routedSessionId ? routed : id ? routedOwnerRow(sessions, id) : undefined

  // An owner this refresh cannot pin (a row not listed yet, twins with no open request)
  // keeps what was remembered for the same chat rather than forgetting it.
  if (!row && id && getLastFocusedChat()?.id === id) {
    return
  }

  setLastFocusedChat(id, row)
}

interface RememberNavigationInput {
  activeProfile: string
  locationPathname: string
  resumeExhaustedSessionId: null | string | undefined
  routedSessionId: null | string
  // Monotonic token for the async by-id persistence below: a slow resolve for
  // an earlier open session must never clobber the route remembered for a
  // session routed while it was in flight.
  sessionPersistTokenRef: { current: number }
  sessions: readonly RememberedSession[]
}

function rememberNavigation({
  activeProfile,
  locationPathname,
  resumeExhaustedSessionId,
  routedSessionId,
  sessionPersistTokenRef,
  sessions
}: RememberNavigationInput): void {
  // Remember the open chat (session id for notifications/resume) AND the last
  // non-overlay route (a page like /skills, or a session route) per profile.
  // Session-shaped routes require an explicit matching owner; unresolved and
  // wrong-profile rows must not replace known-safe navigation.
  // The resume-exhausted session must not be written back into remembered
  // navigation: the cleanup effect above drops it once, but this
  // persistence effect re-runs on every session-list refresh while its
  // deps are unchanged — without the barrier the dead id outlives every
  // restart and the window boots into the resume-error screen each time.
  const exhausted = routedSessionId !== null && routedSessionId === resumeExhaustedSessionId

  if (routedSessionId && !exhausted) {
    rememberFocusedChat(sessions, routedSessionId)
  }

  if (routedSessionId && !exhausted && sessionBelongsToProfile(sessions, routedSessionId, activeProfile)) {
    // A delegate child (source='subagent') is never itself a rememberable
    // destination: it is invisible in the sidebar, so a restart would resume
    // an orphan chat while the sidebar highlights its parent (#56983).
    // `/branch` children also carry parent_session_id but ARE user-facing —
    // source, not parenthood, is the discriminator.
    sessionPersistTokenRef.current += 1

    const routedRow = sessions.find(session => sessionMatchesStoredId(session, routedSessionId))

    const rememberedSessionId = routedRow?.source === 'subagent' ? routedRow.parent_session_id || null : routedSessionId

    if (rememberedSessionId) {
      setRememberedSessionId(rememberedSessionId, activeProfile)
      setRememberedRoute(
        rememberedSessionId === routedSessionId ? locationPathname : sessionRoute(rememberedSessionId),
        activeProfile
      )
    }
  } else if (
    routedSessionId &&
    !exhausted &&
    !sessions.some(row => sessionMatchesStoredId(row, routedSessionId))
  ) {
    // The open session's row is missing from the current list slice, so the
    // synchronous profile gate above cannot see it — settle ownership by id.
    // A foreign-profile row, an orphaned delegate child, or a failed fetch
    // writes nothing, so known-safe navigation survives; the token drops this
    // in-flight write when another session is routed while it resolves.
    const token = ++sessionPersistTokenRef.current

    void resolveRememberedSessionId(routedSessionId, getSession)
      .then(async remembered => {
        if (!remembered || !(await ownedSessionRowById(remembered, activeProfile, getSession))) {
          return null
        }

        return remembered
      })
      .then(rememberedSessionId => {
        if (!rememberedSessionId || token !== sessionPersistTokenRef.current) {
          return
        }

        setRememberedSessionId(rememberedSessionId, activeProfile)
        setRememberedRoute(
          rememberedSessionId === routedSessionId ? locationPathname : sessionRoute(rememberedSessionId),
          activeProfile
        )
      })
      .catch(() => undefined)
  } else if (!routedSessionId && !isOverlayView(appViewForPath(locationPathname))) {
    // A workspace page may only take over remembered navigation when no
    // remembered session would still win the next cold start: the restore
    // ladder prefers the remembered route, so writing `/capabilities` over
    // the route of a session this profile owns made the app boot into the
    // workspace page instead of the last session. An unlisted remembered id
    // counts as valid (the by-id restore resolves it); only a listed row
    // that proves foreign yields, so stale memory cannot pin forever.
    const remembered = getRememberedSessionId(activeProfile)

    const rememberedOwnsNavigation =
      remembered !== null &&
      (!sessions.some(row => sessionMatchesStoredId(row, remembered)) ||
        sessionBelongsToProfile(sessions, remembered, activeProfile))

    if (!rememberedOwnsNavigation) {
      setRememberedRoute(locationPathname, activeProfile)
    }

    setLastFocusedChat(null, undefined)
  }
}

/**
 * Whether the remembered chat's owner may still list it. The startup agent's chats
 * can list before the owner's do (a slower remote gateway), so an unlisted row only
 * reads as gone once that owner has listed something or the bounded wait ran out.
 */
function focusedChatPending({ focusedOwnerWaitOver, sessions }: ColdStartRestoreContext, chat: FocusedChat | null) {
  if (!chat) {
    return false
  }

  if (sessions.length === 0) {
    return true
  }

  return !focusedOwnerWaitOver && !focusedChatRow(sessions, chat) && !ownerHasListed(sessions, chat)
}

/**
 * The remembered last chat this window may reopen. A window launched for one agent
 * (`?profile=`, plus `?connectionId=` when it names one, e.g. a webapp tab) skips another
 * agent's entry: every window on the
 * connection shares the key, so it names some other window's last chat. Skipping it
 * here also keeps that entry from holding this window's restore in the owner wait,
 * and leaves it for the windows it belongs to.
 */
function focusedChatForWindow(): FocusedChat | null {
  const chat = getLastFocusedChat()
  const pinnedProfile = windowProfileOverride()
  const pinnedConnection = windowConnectionOverride()

  if (!chat || !pinnedProfile) {
    return chat
  }

  // The same profile name on another connection is another agent (#77318).
  const otherOwner =
    pinnedProfile !== chat.owner.profile || (pinnedConnection !== null && pinnedConnection !== chat.owner.connectionId)

  return otherOwner ? null : chat
}

/**
 * Whether this window is past restoring. Any key or pointer press ends every pending
 * restore, whatever it did: the user is already working in the window they were shown.
 */
function restoreDeclined({ creatingSessionRef, locationPathname, userInput }: ColdStartRestoreContext): boolean {
  return (
    userInput.acted ||
    Boolean(creatingSessionRef?.current) ||
    locationPathname !== NEW_CHAT_ROUTE ||
    Boolean(browserDraftOwnerFromHash())
  )
}

/**
 * Attempt the one-time cold-start navigation restore when landing on `/`.
 * Returns `true` when the restore latch should close (restored, skipped, or
 * declined), or `false` to keep waiting for async config / session / plugin data.
 */
function runColdStartRestore(ctx: ColdStartRestoreContext): boolean {
  const { activeProfile, diskPluginsScanPending, resumeLastSession, sessions } = ctx

  // Only cold-start navigation at the default route is replaceable; a deep
  // link, an in-flight session create from `/` (the user already submitted
  // before boot finished), or a hidden-then-shown window keeps its explicit
  // destination. Hijacking `/` mid-create aborts the submit and leaves the
  // restored session stranded while creatingSessionRef suppresses resume.
  if (restoreDeclined(ctx)) {
    return true
  }

  // display.resume_last_session (#60812): hold the latch until the config record answers.
  if (resumeLastSession === undefined) {
    return false
  }

  if (!resumeLastSession) {
    return true
  }

  const focused = focusedChatForWindow()
  const route = getRememberedRoute(activeProfile)
  const routeSession = route ? routeSessionId(route) : null
  const last = getRememberedSessionId(activeProfile)
  const restorableNonSessionRoute =
    !!route && route !== NEW_CHAT_ROUTE && !routeSession && !isOverlayView(appViewForPath(route))

  // Boot adoption can publish renderer.ready before sessions or disk plugins finish loading.
  if (
    (sessions.length === 0 && !restorableNonSessionRoute && (routeSession || last)) ||
    (routeSession && diskPluginsScanPending) ||
    focusedChatPending(ctx, focused)
  ) {
    return false
  }

  if (tryRestoreFocusedChat(ctx, focused) || tryRestoreRememberedRoute(ctx, route, routeSession)) {
    return true
  }

  if (last) {
    restoreRememberedSession(ctx, last)
  }

  return true
}

const MODIFIER_KEYS = new Set(['Alt', 'AltGraph', 'CapsLock', 'Control', 'Fn', 'Meta', 'Shift'])

/** A latch the input listener flips once; read live by restores still in flight. */
interface UserInputLatch {
  acted: boolean
}

/**
 * Whether the user has pressed a key or a pointer since this window was shown. One
 * window-level listener instead of a flag per action: typing, picking an agent, starting a
 * draft in another project or any future control all count, so no caller can forget to
 * cancel a pending restore. It is armed from mount, not from profileReady: no restore can
 * have run before then, and a click into the composer while the backend connects is input
 * too. A bare modifier press is not input.
 */
function useUserInputSinceShown(): { userActed: boolean; userInput: UserInputLatch } {
  const [userInput] = useState<UserInputLatch>(() => ({ acted: false }))
  const [userActed, setUserActed] = useState(false)

  useEffect(() => {
    const onInput = (event: Event) => {
      if (userInput.acted || (event instanceof KeyboardEvent && MODIFIER_KEYS.has(event.key))) {
        return
      }

      userInput.acted = true
      setUserActed(true)
    }

    window.addEventListener('keydown', onInput, true)
    window.addEventListener('pointerdown', onInput, true)

    return () => {
      window.removeEventListener('keydown', onInput, true)
      window.removeEventListener('pointerdown', onInput, true)
    }
  }, [userInput])

  return { userActed, userInput }
}

interface RememberedNavigationParams {
  activeProfile: string
  /** True while a new session is being created from `/` so cold-start restore must not hijack it. */
  creatingSessionRef?: { readonly current: boolean }
  locationPathname: string
  navigate: (to: string, options?: { replace?: boolean }) => void
  profileReady: boolean
  /** `display.resume_last_session`; `undefined` while the config record is still loading. */
  resumeLastSession: boolean | undefined
  resumeExhaustedSessionId: null | string
  routedSessionId: null | string
  sessions: readonly RememberedSession[]
}

export function useRememberedNavigation({
  activeProfile,
  creatingSessionRef,
  locationPathname,
  navigate,
  profileReady,
  resumeExhaustedSessionId,
  resumeLastSession,
  routedSessionId,
  sessions
}: RememberedNavigationParams): void {
  const restoredRef = useRef(false)
  const leftNewChatRef = useRef(false)
  const sessionPersistTokenRef = useRef(0)
  const [focusedOwnerWaitOver, setFocusedOwnerWaitOver] = useState(false)
  const { userActed, userInput } = useUserInputSinceShown()

  useEffect(() => {
    if (!profileReady) {
      return
    }

    const timer = setTimeout(() => setFocusedOwnerWaitOver(true), FOCUSED_OWNER_WAIT_MS)

    return () => clearTimeout(timer)
  }, [profileReady])
  const diskPluginsScanPending = useStore($diskPluginsScanPending)

  // Wait until boot has adopted the primary profile, then restore that profile's
  // navigation exactly once. The same effect owns subsequent writes so the
  // initial `/` cannot overwrite remembered history before it is read.
  // This ref is a one-time lifecycle latch, not a mirror of reactive atom state.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (locationPathname !== NEW_CHAT_ROUTE) {
      leftNewChatRef.current = true
    }

    // A peer instance window (Ctrl+Shift+N / New Window) boots on the fresh
    // draft route by design: it must not replay the primary window's
    // remembered-route/remembered-session restore, which lands it back on the
    // very session Window 1 has open (#74948). Connections' source
    // restoration already skips peers for the same reason.
    if (!profileReady || isHudWindow() || isBrowserWindow() || isPeerInstanceWindow()) {
      return
    }

    if (!restoredRef.current) {
      const settled = runColdStartRestore({
        activeProfile,
        creatingSessionRef,
        focusedOwnerWaitOver,
        diskPluginsScanPending,
        leftNewChatRef,
        locationPathname,
        navigate,
        resumeLastSession,
        sessions,
        userInput
      })

      if (!settled) {
        return
      }

      restoredRef.current = true

      if (locationPathname === NEW_CHAT_ROUTE) {
        return
      }
    }

    rememberNavigation({
      activeProfile,
      locationPathname,
      resumeExhaustedSessionId,
      routedSessionId,
      sessionPersistTokenRef,
      sessions
    })
  }, [
    activeProfile,
    creatingSessionRef,
    diskPluginsScanPending,
    focusedOwnerWaitOver,
    locationPathname,
    navigate,
    profileReady,
    resumeExhaustedSessionId,
    resumeLastSession,
    routedSessionId,
    sessions,
    userActed,
    userInput
  ])

  useEffect(() => {
    if (!profileReady || !resumeExhaustedSessionId) {
      return
    }

    if (getRememberedSessionId(activeProfile) === resumeExhaustedSessionId) {
      setRememberedSessionId(null, activeProfile)
    }

    if (routeSessionId(getRememberedRoute(activeProfile) ?? '') === resumeExhaustedSessionId) {
      setRememberedRoute(null, activeProfile)
    }

    if (getLastFocusedChat()?.id === resumeExhaustedSessionId) {
      setLastFocusedChat(null, undefined)
    }
  }, [activeProfile, profileReady, resumeExhaustedSessionId])
}
