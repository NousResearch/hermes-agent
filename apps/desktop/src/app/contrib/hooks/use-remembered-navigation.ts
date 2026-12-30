import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { sessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { getSession } from '@/hermes'
import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { useStoresSelector } from '@/lib/use-session-slice'
import { cloudMachineAsleep } from '@/store/cloud-machine-sleep'
import { announceNewSessionDraftKey } from '@/store/composer'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  type FocusedChat,
  focusedChatRow,
  getLastFocusedChat,
  ownerHasListed,
  setLastFocusedChat
} from '@/store/last-focused-chat'
import { $launchRestore, settleLaunchRestore } from '@/store/launch-restore'
import { normalizeProfileKey } from '@/store/profile'
import { $remoteLaunchActive, $remoteLaunchPicture } from '@/store/remote-launch'
import { savedResumeLastSession } from '@/store/resume-last-session'
import {
  $sessionResumeRequest,
  $sessions,
  $sessionsLoading,
  forgetSessionOwnerHintsForSession,
  getRememberedRoute,
  getRememberedSessionId,
  getSessionOwnerHint,
  requestSessionResume,
  resolveComposerSessionKey,
  sessionBelongsToProfile,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow,
  setRememberedRoute,
  setRememberedSessionId,
  setSessionOwnerHint
} from '@/store/session'
import { $botChatSessionIds, markSelectionRestore } from '@/store/session-states'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'
import {
  isBrowserWindow,
  isHudWindow,
  isPeerInstanceWindow,
  launchesOnThisMachine,
  windowConnectionOverride,
  windowProfileOverride
} from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { appViewForPath, isOverlayView, NEW_CHAT_ROUTE, routeSessionId, sessionRoute } from '../../routes'
import { showReopenedChat } from '../../session/hooks/use-saved-chat-preview'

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
  // A chat its agent had to confirm first opens late: the tab in front at quit still stays in front.
  markSelectionRestore(chat.id)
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
    .then(remembered => {
      if (!remembered || !sessionBelongsToProfile(sessions, remembered, activeProfile)) {
        setRememberedSessionId(null, activeProfile)
        settleLaunchRestore()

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

      repairOwnerHintsForRestore(sessions, remembered)
      announceNewSessionDraftKey(resolveComposerSessionKey(remembered, sessions))
      setRememberedSessionId(remembered, activeProfile)
      navigate(sessionRoute(remembered), { replace: true })
    })
    .catch(() => settleLaunchRestore())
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
  sessions: readonly RememberedSession[]
}

function rememberNavigation({
  activeProfile,
  locationPathname,
  resumeExhaustedSessionId,
  routedSessionId,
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
    const routedRow = sessions.find(session => sessionMatchesStoredId(session, routedSessionId))

    const rememberedSessionId = routedRow?.source === 'subagent' ? routedRow.parent_session_id || null : routedSessionId

    if (rememberedSessionId) {
      setRememberedSessionId(rememberedSessionId, activeProfile)
      setRememberedRoute(
        rememberedSessionId === routedSessionId ? locationPathname : sessionRoute(rememberedSessionId),
        activeProfile
      )
    }
  } else if (!routedSessionId && !isOverlayView(appViewForPath(locationPathname))) {
    setRememberedRoute(locationPathname, activeProfile)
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

/** Once the user starts working in the window they were shown, never replace it. */
function restoreDeclined({ creatingSessionRef, locationPathname, userInput }: ColdStartRestoreContext): boolean {
  return (
    userInput.acted ||
    Boolean(creatingSessionRef?.current) ||
    locationPathname !== NEW_CHAT_ROUTE ||
    Boolean(browserDraftOwnerFromHash())
  )
}

function rememberedDestination(activeProfile: string) {
  const focused = focusedChatForWindow()
  const route = getRememberedRoute(activeProfile)
  const routeSession = route ? routeSessionId(route) : null
  const last = getRememberedSessionId(activeProfile)
  const restorableNonSessionRoute =
    !!route && route !== NEW_CHAT_ROUTE && !routeSession && !isOverlayView(appViewForPath(route))

  return { focused, route, routeSession, last, restorableNonSessionRoute }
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
    settleLaunchRestore()

    return true
  }

  // display.resume_last_session (#60812): hold the latch until the config record answers.
  if (resumeLastSession === undefined) {
    return false
  }

  if (!resumeLastSession) {
    settleLaunchRestore()

    return true
  }

  const { focused, route, routeSession, last, restorableNonSessionRoute } = rememberedDestination(activeProfile)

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
  } else {
    settleLaunchRestore()
  }

  return true
}

/** Whether the list kept from the last launch names the chat to reopen, whoever's it is. */
function savedListNamesLastChat(profile: string, sessions: readonly SessionInfo[]): boolean {
  if (!sessions.some(isSidebarSnapshotRow)) {
    return false
  }

  const focused = focusedChatForWindow()

  if (focused) {
    return Boolean(focusedChatRow(sessions, focused))
  }

  const route = getRememberedRoute(profile)
  const last = route && route !== NEW_CHAT_ROUTE ? routeSessionId(route) : getRememberedSessionId(profile)

  return Boolean(last && sessionBelongsToProfile(sessions, last, profile) && findStoredSessionRow(sessions, last))
}

/**
 * Run once, before the first render: when the list kept from the last launch settles which chat to
 * reopen, the window opens on that chat, with its gateway up or still starting (`useSavedChatPreview`).
 * Whatever the list cannot settle waits for the live one, below.
 */
export function reopenLastChatBeforeRender(): void {
  if ($remoteLaunchActive.get()) {
    const last = $remoteLaunchPicture.get()?.lastSessionId
    if (last && liveRoutePath() === NEW_CHAT_ROUTE) {
      window.history.replaceState(null, '', `#${sessionRoute(last)}`)
      announceNewSessionDraftKey(null)
      settleLaunchRestore()
      showReopenedChat(last)
    }
    return
  }

  const activeProfile = normalizeProfileKey(window.hermesDesktop?.localProfile)
  const sessions = $sessions.get()

  if (!launchesOnThisMachine() || !savedListNamesLastChat(activeProfile, sessions)) {
    return
  }

  runColdStartRestore({
    activeProfile,
    diskPluginsScanPending: false,
    focusedOwnerWaitOver: false,
    leftNewChatRef: { current: false },
    locationPathname: liveRoutePath(),
    navigate: route => window.history.replaceState(null, '', `#${route}`),
    resumeLastSession: savedResumeLastSession(activeProfile),
    sessions,
    userInput: { acted: false }
  })
  // No draft was typed yet for the chat to take over.
  announceNewSessionDraftKey(null)

  const chat = routeSessionId(liveRoutePath())

  if (chat) {
    settleLaunchRestore()
    showReopenedChat(chat)
  }
}

const MODIFIER_KEYS = new Set(['Alt', 'AltGraph', 'CapsLock', 'Control', 'Fn', 'Meta', 'Shift'])
const REMOTE_BOOT_RETRY = 'button[data-remote-boot-retry]'

// Retry continues the same cold start. Keyboard users may need to Tab from the
// composer through the window controls before they can activate the button.
function isBootRetryInput(event: KeyboardEvent | PointerEvent): boolean {
  if (event instanceof KeyboardEvent) {
    if (event.altKey || event.ctrlKey || event.metaKey) {
      return false
    }

    if (event.key === 'Tab') {
      return window.document.querySelector(REMOTE_BOOT_RETRY) !== null
    }

    if (event.shiftKey || (event.key !== 'Enter' && event.key !== ' ')) {
      return false
    }
  }

  return event.target instanceof Element && event.target.closest(REMOTE_BOOT_RETRY) !== null
}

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
 * too. Bare modifiers and retrying the same connection are not new work.
 */
function useUserInputSinceShown(): { userActed: boolean; userInput: UserInputLatch } {
  const [userInput] = useState<UserInputLatch>(() => ({ acted: false }))
  const [userActed, setUserActed] = useState(false)

  useEffect(() => {
    const onInput = (event: KeyboardEvent | PointerEvent) => {
      if (
        userInput.acted ||
        (event instanceof KeyboardEvent && MODIFIER_KEYS.has(event.key)) ||
        isBootRetryInput(event)
      ) {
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

function hiddenBotOwner(id: string | null, focused: FocusedChat | null, sessions: readonly RememberedSession[]) {
  if (!id) {
    return undefined
  }

  const request = $sessionResumeRequest.get()
  const owner =
    focused?.owner ?? (request?.sessionId === id ? request.ownerRoute : undefined) ?? getSessionOwnerHint(id)

  return owner && !focusedChatRow(sessions, { id, owner }) ? owner : undefined
}

// A bot-mode tab can be absent from the sidebar even after every owner has
// listed. Its persisted id carries no ownership information. Only use a live
// response from the remembered owner, and keep it local to navigation.
function useHiddenBotChat(id: null | string, owner: FocusedChat['owner'] | undefined, ownerWaitOver: boolean) {
  const connectionId = owner?.connectionId
  const profile = owner?.targetProfile ?? owner?.profile
  const lookup = useMemo(
    () => (id && connectionId && profile ? { id, connectionId, profile } : null),
    [id, connectionId, profile]
  )
  const [checked, setChecked] = useState<{ lookup: NonNullable<typeof lookup>; row?: RememberedSession }>()

  // Nobody clicked: like any background contact, this never wakes a sleeping Cloud machine, and
  // until the saved machines are read any other machine may be one.
  const reachable = useStoresSelector(
    [$connectionsRegistry, $fleetRoster],
    () =>
      connectionId === LOCAL_CONNECTION_ID ||
      ($connectionsRegistry.get() !== null && !cloudMachineAsleep(connectionId ?? null))
  )

  // Past the wait the new chat shows; the keys stay for the next launch.
  useEffect(() => {
    if (lookup && !reachable && ownerWaitOver) {
      settleLaunchRestore()
    }
  }, [lookup, ownerWaitOver, reachable])

  useEffect(() => {
    if (!lookup || !reachable) {
      return
    }

    let current = true
    const { id, connectionId, profile } = lookup

    void getSession(id, { connectionId, profile })
      .then(row => {
        if (!current) {
          return
        }

        const live =
          row.id === id &&
          row.profile === profile &&
          (!row.connection_id || row.connection_id === connectionId) &&
          row.hidden &&
          !row.archived &&
          row.source !== 'subagent'

        setChecked({ lookup, row: live ? { ...row, connection_id: connectionId } : undefined })
      })
      // A failed read cannot prove deletion. Keep the keys for the next launch.
      .catch(() => current && settleLaunchRestore())

    return () => {
      current = false
    }
  }, [lookup, reachable])

  return !lookup ? undefined : checked?.lookup === lookup ? checked : null
}

function forgetRememberedChat(id: string, activeProfile: string): void {
  if (getRememberedSessionId(activeProfile) === id) {
    setRememberedSessionId(null, activeProfile)
  }

  if (routeSessionId(getRememberedRoute(activeProfile) ?? '') === id) {
    setRememberedRoute(null, activeProfile)
  }

  if (getLastFocusedChat()?.id === id) {
    setLastFocusedChat(null, undefined)
  }
}

/** The rows navigation may trust, a verified hidden Bot Chat included; null while nothing can be decided. */
function navigationRows(
  bot: ReturnType<typeof useHiddenBotChat>,
  restoring: boolean,
  sessions: readonly RememberedSession[],
  activeProfile: string
): null | readonly RememberedSession[] {
  if (bot === null || (bot && restoring && liveRoutePath() !== NEW_CHAT_ROUTE)) {
    return null
  }

  if (!bot || bot.row) {
    return bot?.row ? [bot.row, ...sessions] : sessions
  }

  if (!restoring) {
    return null
  }

  // A stale marker must never fall through to a same-id row on a peer.
  forgetRememberedChat(bot.lookup.id, activeProfile)

  return sessions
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
  const [focusedOwnerWaitOver, setFocusedOwnerWaitOver] = useState(false)
  const { userActed, userInput } = useUserInputSinceShown()
  const botChatIds = useStore($botChatSessionIds)
  const canRemember = profileReady && !isHudWindow() && !isBrowserWindow() && !isPeerInstanceWindow()
  const restoring =
    canRemember &&
    locationPathname === NEW_CHAT_ROUTE &&
    resumeLastSession &&
    !userActed &&
    !browserDraftOwnerFromHash() &&
    botChatIds.size > 0
  const destination = restoring ? rememberedDestination(activeProfile) : null
  const stored = destination
    ? (destination.focused?.id ??
      destination.routeSession ??
      (destination.restorableNonSessionRoute ? null : destination.last))
    : routedSessionId
  const botId = canRemember && stored && stored !== resumeExhaustedSessionId && botChatIds.has(stored) ? stored : null
  const bot = useHiddenBotChat(
    botId,
    hiddenBotOwner(botId, destination?.focused ?? null, sessions),
    focusedOwnerWaitOver
  )

  useEffect(() => {
    if (!profileReady) {
      return
    }

    const timer = setTimeout(() => setFocusedOwnerWaitOver(true), FOCUSED_OWNER_WAIT_MS)

    return () => clearTimeout(timer)
  }, [profileReady])
  const diskPluginsScanPending = useStore($diskPluginsScanPending)
  const sessionsLoading = useStore($sessionsLoading)

  // Wait until boot has adopted the primary profile, then restore that profile's
  // navigation exactly once. The same effect owns subsequent writes so the
  // initial `/` cannot overwrite remembered history before it is read.
  // This ref is a one-time lifecycle latch, not a mirror of reactive atom state.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (locationPathname !== NEW_CHAT_ROUTE) {
      leftNewChatRef.current = true
      $launchRestore.set('settled')
    } else if (userInput.acted) {
      settleLaunchRestore('declined')
    } else if (!sessionsLoading && sessions.length === 0 && bot !== null) {
      // The list came back empty and no hidden Bot Chat is being looked up: the remembered chat is gone.
      settleLaunchRestore()
    }

    // A peer instance window (Ctrl+Shift+N / New Window) boots on the fresh
    // draft route by design: it must not replay the primary window's
    // remembered-route/remembered-session restore, which lands it back on the
    // very session Window 1 has open (#74948). Connections' source
    // restoration already skips peers for the same reason.
    if (isHudWindow() || isBrowserWindow() || isPeerInstanceWindow()) {
      return
    }

    if (!profileReady) {
      // The socket can accept a first turn while startup reads are still pending.
      // Save that chat before quit, but never restore or persist an initial URL here.
      if (userActed && routedSessionId && sessionCreatedThisRun(routedSessionId)) {
        const row = routedOwnerRow(sessions, routedSessionId)

        if (row && row.source !== 'subagent' && sessionOwnerRouteFromRow(row)?.profile === activeProfile) {
          rememberNavigation({
            activeProfile,
            locationPathname,
            resumeExhaustedSessionId,
            routedSessionId,
            sessions: [row]
          })
        }
      }

      return
    }

    const rows = navigationRows(bot, Boolean(restoring), sessions, activeProfile)

    if (!rows) {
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
        sessions: rows,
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

    rememberNavigation({ activeProfile, locationPathname, resumeExhaustedSessionId, routedSessionId, sessions: rows })
  }, [
    activeProfile,
    bot,
    canRemember,
    creatingSessionRef,
    diskPluginsScanPending,
    restoring,
    focusedOwnerWaitOver,
    locationPathname,
    navigate,
    profileReady,
    resumeExhaustedSessionId,
    resumeLastSession,
    routedSessionId,
    sessions,
    sessionsLoading,
    userActed,
    userInput
  ])

  useEffect(() => {
    if (!profileReady || !resumeExhaustedSessionId) {
      return
    }

    forgetRememberedChat(resumeExhaustedSessionId, activeProfile)
  }, [activeProfile, profileReady, resumeExhaustedSessionId])
}
