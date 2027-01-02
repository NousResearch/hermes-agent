import { newChatProject } from '@/app/session/hooks/use-session-actions/pending-project-create'
import { defaultNewSessionTarget } from '@/app/session/new-session-route'
import { freshDraftScope, requestComposerDraftSync, takeSessionDraft } from '@/store/composer'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { draftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { frontPane } from '@/store/fronted-chat'
import { $newSessionTitle } from '@/store/new-session-title'
import { draftProjectChanging } from '@/store/portal-project-draft'
import {
  $activeGatewayProfile,
  $newChatProfile,
  type AgentProfileRoute,
  ambientNewChatProfile,
  normalizeProfileKey,
  resolveActiveSourceOwnerRoute,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { projectIdForCwd, projectProfile, resolveNewSessionCwd } from '@/store/projects'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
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

/** What a "+" asks for: an owner, a folder (null = Home) and, for a project's "+", the project. */
export interface DraftTabTarget {
  cwd?: null | string
  profile?: string
  projectId?: string
  route?: AgentProfileRoute | null
}

const ownedBy = (
  routes: AgentProfileRoute[],
  legacyProfile: string,
  owner: { profile: string; route: AgentProfileRoute | null }
): boolean => {
  const { route } = owner

  return route
    ? routes.some(candidate => sameRoute(candidate, route))
    : routes.length === 0 && normalizeProfileKey(legacyProfile) === normalizeProfileKey(owner.profile)
}

/** The owner `openNewSessionTile` would create this target under, or null for the generic default. */
function ownerOfTarget(target: DraftTabTarget): null | { profile: string; route: AgentProfileRoute | null } {
  if (target.route === undefined && target.profile === undefined && target.cwd === undefined) {
    return null
  }

  // A folder named without an owner belongs to the profile the project tree is rendered under.
  const treeProfile = target.profile === undefined && typeof target.cwd === 'string' ? projectProfile() : null

  const route =
    target.route !== undefined
      ? target.route
      : treeProfile
        ? resolveActiveSourceOwnerRoute(treeProfile)
        : resolveNewChatOwnerRoute(target.profile)

  return {
    profile: target.profile || treeProfile || route?.profile || $newChatProfile.get() || ambientNewChatProfile(),
    route
  }
}

const folderKey = (path: string): string => path.trim().replace(/(?<=.)[\\/]+$/, '')

/** Is the blank tab in the exact place `target` asks for? Compared by folder, not by project: two
 *  folders outside this window's project tree (another machine's) are both "no project" to it. */
function inTargetPlace(tile: SessionTile, folder: string, target: DraftTabTarget, ownerProfile: string): boolean {
  // The project alone is not enough: the tab's folder may have been changed since, or the project
  // given another one, and the next prompt would run there.
  if (target.projectId && newChatProject(tile.storedSessionId) !== target.projectId) {
    return false
  }

  // A tab restored from the last run has no recorded folder, only its live one: a Home tab's is the
  // gateway's fallback folder, so there the project is all that can be compared.
  if (!target.projectId && target.cwd === undefined && draftTabFolder(tile.runtimeId) === undefined) {
    return inNewChatProject(folder, ownerProfile)
  }

  return folderKey(folder) === folderKey(target.cwd === undefined ? resolveNewSessionCwd(ownerProfile) : (target.cwd ?? ''))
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

  return !target || ownedBy(routes, legacyProfile, target)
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

/** The list shows the chat, or it got a name (Rename, `/new <name>`) before its first message. */
const isListedOrNamed = (storedSessionId: string): boolean =>
  $sessions.get().some(row => sessionMatchesStoredId(row, storedSessionId)) ||
  $unlistedSessionOwnerRows.get().some(row => row.title && sessionMatchesStoredId(row, storedSessionId))

/**
 * A Sessions tab nobody has used: no listed row, no name given, a bound runtime
 * whose state reads zero messages and idle, nothing typed, nothing queued. A tab whose
 * state is not known yet (restored, still resuming, failed) is NOT untouched:
 * unknown never reads as empty. With `target`, it must also be the tab that
 * exact "+" would open.
 */
export function isUntouchedDraftTile(tile: SessionTile, target: DraftTabTarget = {}): boolean {
  if ((tile.workspaceMode ?? 'sessions') !== 'sessions' || tile.error || !tile.runtimeId) {
    return false
  }

  const state = $sessionStates.get()[tile.runtimeId]

  if (!state || state.messages.length > 0 || state.busy || draftProjectChanging(tile.runtimeId)) {
    return false
  }

  const hints = getSessionOwnerHints(tile.storedSessionId)
  const legacyProfile = tile.ownerProfile || 'default'
  const folder = draftTabFolder(tile.runtimeId) ?? state.cwd ?? ''
  const owner = ownerOfTarget(target)

  return (
    // A project's New chat stays that project's: only its own "+" goes back to it.
    Boolean(newChatProject(tile.storedSessionId)) === Boolean(target.projectId) &&
    (owner
      ? ownedBy(hints, legacyProfile, owner) && inTargetPlace(tile, folder, target, owner.profile)
      : ownedByDefault(hints, legacyProfile) &&
        inNewChatProject(folder, tile.ownerRoute?.profile || tile.ownerProfile)) &&
    !isListedOrNamed(tile.storedSessionId) &&
    draftIsEmpty(`tile:${tile.storedSessionId}`, tile.storedSessionId) &&
    !hasQueued(tile.storedSessionId, tile.runtimeId)
  )
}

/** Main holds a blank new chat in the new-chat project: no session yet, no name waiting for it
 *  (`/new <name>`), no page over it, nothing typed. */
export function mainIsUntouchedDraft(): boolean {
  const owner = resolveNewChatOwnerRoute()

  return (
    !mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get()) &&
    !$newSessionTitle.get() &&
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
 * A sidebar "+" passes its `target`: only the blank tab that "+" would open is fronted, and main is
 * not considered (those clicks stack a tab because main is taken, or because ⌘/⌃ asked for one).
 * Returns true when a draft was fronted and the caller must not create one.
 */
export function frontUntouchedDraftTab(target?: DraftTabTarget): boolean {
  if (!target && mainIsUntouchedDraft()) {
    return frontPane('workspace')
  }

  const tile = $sessionTiles.get().find(candidate => isUntouchedDraftTile(candidate, target))

  return Boolean(tile && focusOpenSession(tile.storedSessionId) === 'tile')
}
