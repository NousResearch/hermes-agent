import { atom } from 'nanostores'

import type { useSessionActions } from '@/app/session/hooks/use-session-actions'
import { $workspaceMode, $workspaceNewSessionTarget, $workspaceOwnerKey } from '@/components/pane-shell/workspace-scope'
import { $pendingPortalProjectForNewChat, clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import { $newChatProfile, $newChatRoute, type AgentProfileRoute, normalizeProfileKey } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { mainChatOccupied } from '../open-session'

import type { NewSessionSplitHandler } from './new-session-drag'
import { frontUntouchedDraftTab, mainIsUntouchedDraft } from './reuse-draft-tab'

type OpenNewSessionTile = ReturnType<typeof useSessionActions>['openNewSessionTile']
type TabTarget = Parameters<NewSessionSplitHandler>[1]

/** The tab-strip "+" / ⌘T create, which has no explicit owner. */
const DEFAULT_TAB_KEY = 'default'

/** Which new-tab creates are still waiting on `session.create`, by `newSessionTabKey`. A draft
 *  tab only exists once the create answers, which over a remote or busy gateway takes long
 *  enough to read as a dead click; the "+" that started it reads this to show it is working. */
export const $pendingNewSessionTabs = atom<ReadonlySet<string>>(new Set())

/** The identity of a new-tab request: same owner, same folder, same drop slot = same tab. */
export function newSessionTabKey(target?: TabTarget): string {
  if (!target) {
    return DEFAULT_TAB_KEY
  }

  const route: AgentProfileRoute | null | undefined = target.route

  return JSON.stringify([
    route?.connectionId ?? null,
    normalizeProfileKey(route?.targetProfile || route?.profile || target.profile) ?? null,
    target.cwd ?? null,
    target.anchor ?? null,
    target.before ?? null
  ])
}

const pendingCreates = new Map<string, Promise<unknown>>()

/** Run `create` unless one for `key` is still in flight. Clicks made while the first create waits
 *  on the gateway belong to that pending tab (the create fronts it when it lands) rather than each
 *  minting a twin "Untitled chat". Clears on success or failure, so a failed create never latches. */
function singleFlight(key: string, create: () => Promise<unknown>): void {
  if (pendingCreates.has(key)) {
    return
  }

  const publish = () => $pendingNewSessionTabs.set(new Set(pendingCreates.keys()))

  const pending = create().finally(() => {
    if (pendingCreates.get(key) === pending) {
      pendingCreates.delete(key)
      publish()
    }
  })

  pendingCreates.set(key, pending)
  publish()
}

/**
 * The tab-strip "+" and ⌘T: open a new session as its own tab (stacked into
 * the workspace zone) WITHOUT polluting the session list. Created
 * `listed: false`, so each new tab's in-memory session stays out of the
 * sidebar until its first message persists a turn and a refresh surfaces it —
 * Cursor-style. Several may be open, but only one blank: an untouched draft
 * (main or a tab) of the default owner is fronted instead of minting a
 * twin, and so is a draft still being created (#145594).
 *
 * Bot Mode aims the "+" at the selected bot's own profile. Anything short of
 * an exact route — a group chat's `blocked` target, an orphaned roster row —
 * falls THROUGH to the ordinary session rather than refusing: the main strip
 * carries plain session tabs alongside bot chats, so a "+" there must never
 * be dead just because the sidebar's current selection has nowhere to route.
 */
export function openNewSessionTab(openNewSessionTile: OpenNewSessionTile): void {
  const workspaceOwnerKey = $workspaceOwnerKey.get()
  const workspaceNewSessionTarget = $workspaceNewSessionTarget.get()

  if ($workspaceMode.get() === 'bots' && workspaceNewSessionTarget?.kind === 'route' && workspaceOwnerKey) {
    void openNewSessionTile('center', {
      listed: false,
      route: workspaceNewSessionTarget.route,
      workspaceScope: {
        ownerRoute: workspaceNewSessionTarget.route,
        workspaceMode: 'bots',
        workspaceOwnerKey
      }
    })

    return
  }

  // With a chat in main no draft owns these any more: an agent picked for an earlier draft must not
  // pull this tab away from the machine and agent the window has since moved to (#170832).
  if (mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())) {
    $newChatProfile.set(null)
    $newChatRoute.set(null)
  }

  if (pendingCreates.has(DEFAULT_TAB_KEY) || frontUntouchedDraftTab()) {
    return
  }

  singleFlight(DEFAULT_TAB_KEY, () => openNewSessionTile('center', { listed: false }))
}

/**
 * A sidebar New chat that stacks a tab (an agent card's, workspace's or project's "+" while main
 * holds a chat, or a center drop): the same unlisted draft tab, single-flight per target like the
 * tab-strip "+", and a blank tab this "+" already opened is fronted instead of stacking a twin
 * (#173782). A drop names a strip slot, so it always creates there.
 *
 * A project's "+" arms its own pending project claim on every click before it gets here, and only
 * the create that carries a claim clears it: a click that joins a create or goes back to a blank
 * tab disarms its claim itself, or a phantom "New chat" row stays behind.
 */
export function openNewSessionTabFor(openNewSessionTile: OpenNewSessionTile, target: TabTarget = {}): void {
  const create = () => openNewSessionTile('center', { ...target, listed: false })
  const claim = target.claimPendingProject ? $pendingPortalProjectForNewChat.get() : null

  // A named chat is never an existing blank one.
  if (target.title || (target.claimPendingProject && !claim)) {
    void create()

    return
  }

  const placed = target.anchor !== undefined || target.before !== undefined
  // Folderless projects of one agent share everything but the project.
  const key = claim ? `${newSessionTabKey(target)}:${claim.projectId}` : newSessionTabKey(target)
  const pending = pendingCreates.get(key)

  if (!pending && (placed || !frontUntouchedDraftTab({ ...target, projectId: claim?.projectId }))) {
    singleFlight(key, create)

    return
  }

  if (claim) {
    void Promise.resolve(pending).finally(() => clearPendingPortalProjectNewChat(claim.id))
  }
}

/** `/new` typed in a tab. A blank first tab takes the new chat itself, so nothing opens. */
export function openNewChatTab(openNewSessionTile: OpenNewSessionTile, target: TabTarget): boolean {
  if (mainIsUntouchedDraft()) {
    return false
  }

  openNewSessionTabFor(openNewSessionTile, target)

  return true
}
