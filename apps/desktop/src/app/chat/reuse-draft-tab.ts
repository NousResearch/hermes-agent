import { defaultNewSessionTarget } from '@/app/session/new-session-route'
import { noteActiveTreeGroup, revealTreePane } from '@/components/pane-shell/tree/store'
import { freshDraftScope, requestComposerDraftSync, takeSessionDraft } from '@/store/composer'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { draftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import {
  $activeGatewayProfile,
  $newChatProfile,
  type AgentProfileRoute,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { projectIdForCwd, resolveNewSessionCwd } from '@/store/projects'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  getSessionOwnerHints,
  sessionMatchesStoredId
} from '@/store/session'
import { $sessionStates, $sessionTiles, focusOpenSession, type SessionTile } from '@/store/session-states'

import { mainChatOccupied } from '../open-session'
import { $workspaceIsPage } from '../routes'

const hasQueued = (...keys: (string | undefined)[]): boolean => {
  const queues = $queuedPromptsBySession.get()

  return keys.some(key => Boolean(key && queues[key]?.length))
}

// A composer stashes its text on a debounce, so flush the live editor before
// reading: a word typed a moment ago still counts as touched.
const draftIsEmpty = (target: string, scope: string): boolean => {
  requestComposerDraftSync('flush', target)
  const draft = takeSessionDraft(scope)

  return !draft.text.trim() && draft.attachments.length === 0
}

const sameRoute = (a: AgentProfileRoute, b: AgentProfileRoute): boolean =>
  a.connectionId === b.connectionId && normalizeProfileKey(a.profile) === normalizeProfileKey(b.profile)

/** A new-tab request's owner and folder scope: the agent card's "+" and the sidebar "+". */
export interface DraftTabTarget {
  cwd?: null | string
  profile?: string
  route?: AgentProfileRoute | null
}

const ownerRoutesOf = (tile: SessionTile): AgentProfileRoute[] => {
  const hints = getSessionOwnerHints(tile.storedSessionId)

  if (hints.length > 0) {
    return hints
  }

  return tile.ownerRoute ? [tile.ownerRoute] : []
}

function ownerOfTarget(target: DraftTabTarget): null | { profile: string; route: AgentProfileRoute | null } {
  if (target.route === undefined && target.profile === undefined) {
    return defaultNewSessionTarget()
  }

  const route = target.route !== undefined ? target.route : resolveNewChatOwnerRoute(target.profile)
  const profile = normalizeProfileKey(
    target.profile || target.route?.profile || $newChatProfile.get() || $activeGatewayProfile.get()
  )

  return { profile, route: route ?? null }
}

function ownedByTarget(routes: AgentProfileRoute[], legacyProfile: string, target: DraftTabTarget): boolean {
  const owner = ownerOfTarget(target)

  if (!owner) {
    return true
  }

  if (owner.route) {
    return routes.some(route => sameRoute(route, owner.route!))
  }

  return routes.length === 0 && normalizeProfileKey(legacyProfile) === normalizeProfileKey(owner.profile)
}

function targetProjectCwd(target: DraftTabTarget): string {
  if (target.cwd === null) {
    return ''
  }

  if (typeof target.cwd === 'string') {
    return target.cwd.trim()
  }

  return resolveNewSessionCwd(target.route?.targetProfile || target.route?.profile || target.profile)
}

/**
 * A blank draft is only a stand-in for a new session when it already belongs
 * to the owner a new session would get. Changing the default device/profile
 * deliberately leaves existing drafts where they are, so a draft of the old
 * owner must not swallow a "+" meant for the new one: the caller creates
 * under the default instead. No default means the ambient owner, as before.
 * `routes` are the draft's exact owners; `legacyProfile` its profile-only
 * owner when it has none.
 */
function ownedByDefault(routes: AgentProfileRoute[], legacyProfile: string): boolean {
  const target = defaultNewSessionTarget()

  if (!target) {
    return true
  }

  if (target.route) {
    const route = target.route

    return routes.some(owner => sameRoute(owner, route))
  }

  return routes.length === 0 && normalizeProfileKey(legacyProfile) === normalizeProfileKey(target.profile)
}

// The project a folder belongs to; Home (no folder) and folders outside every
// project are no project. A tab is judged by the folder the client last asked
// it to use: a Home tab's live cwd is the gateway's fallback folder, not ''.
const projectOf = (cwd: string): null | string => (cwd.trim() ? projectIdForCwd(cwd) : null)

/**
 * A blank draft only stands in for a generic new chat when it sits in the
 * project that chat would start in (none for Home, else the configured default
 * folder's). A blank draft from a project's "+" is that project's chat:
 * fronting it for the tab-strip "+" would drop the user back into the project.
 * Both a blank project draft and a blank Home draft may therefore be open.
 */
const inNewChatProject = (cwd: string, profile?: string): boolean =>
  projectOf(cwd) === projectOf(resolveNewSessionCwd(profile))

/**
 * A Sessions tab nobody has used: no listed row, a bound runtime whose state
 * reads zero messages and idle, nothing typed, nothing queued. A tab whose
 * state is not known yet (restored, still resuming, failed) is NOT untouched,
 * except a persisted draft restored before its runtime binds: once the session
 * list loaded cleanly without it, its id is an unlisted draft.
 */
export function isUntouchedDraftTile(tile: SessionTile, target?: DraftTabTarget): boolean {
  if ((tile.workspaceMode ?? 'sessions') !== 'sessions' || tile.error) {
    return false
  }

  const state = tile.runtimeId ? $sessionStates.get()[tile.runtimeId] : undefined

  // A persisted draft binds its runtime on mount. Until then only the loaded session list tells
  // it apart from a restored listed chat: an id the list does not know is an unlisted draft.
  if (
    !state &&
    (tile.runtimeId ||
      $sessionsLoading.get() ||
      $sessionsLoadError.get() ||
      $sessions.get().some(session => sessionMatchesStoredId(session, tile.storedSessionId)))
  ) {
    return false
  }

  if (state && (state.messages.length > 0 || state.busy)) {
    return false
  }

  const routes = ownerRoutesOf(tile)
  const legacyProfile = tile.ownerProfile || 'default'
  // shortcut: a restored tab has no recorded folder until its state hydrates, so it reads as Home.
  const cwd = (tile.runtimeId ? draftTabFolder(tile.runtimeId) : undefined) ?? state?.cwd ?? ''

  return (
    (target
      ? ownedByTarget(routes, legacyProfile, target) && projectOf(cwd) === projectOf(targetProjectCwd(target))
      : ownedByDefault(routes, legacyProfile) &&
        inNewChatProject(cwd, tile.ownerRoute?.profile || tile.ownerProfile)) &&
    !$sessions.get().some(session => sessionMatchesStoredId(session, tile.storedSessionId)) &&
    draftIsEmpty(`tile:${tile.storedSessionId}`, tile.storedSessionId) &&
    !hasQueued(tile.storedSessionId, tile.runtimeId)
  )
}

/** Main holds a blank new chat in the new-chat project: no session yet, no page over it, nothing typed. */
function mainIsUntouchedDraft(): boolean {
  const owner = resolveNewChatOwnerRoute()

  return (
    !mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get()) &&
    !$workspaceIsPage.get() &&
    ownedByDefault(owner ? [owner] : [], $newChatProfile.get() || $activeGatewayProfile.get()) &&
    inNewChatProject(resolveFreshDraftCwd()) &&
    draftIsEmpty('main', freshDraftScope())
  )
}

/**
 * The tab-strip "+" / ⌘T opens a new session as a tab. When this window
 * already shows a blank one owned by the default new-session owner, in the
 * project a new chat starts in, front it
 * instead of minting another identical "New session" tab, so repeated clicks land on the one pending draft (#145594).
 * Returns true when a draft was fronted and the caller must not create one.
 */
export function frontUntouchedDraftTab(target?: DraftTabTarget): boolean {
  if (!target && mainIsUntouchedDraft()) {
    revealTreePane('workspace')
    noteActiveTreeGroup(null)

    return true
  }

  const tile = $sessionTiles.get().find(candidate => isUntouchedDraftTile(candidate, target))

  return Boolean(tile && focusOpenSession(tile.storedSessionId) === 'tile')
}
