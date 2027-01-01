import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { createElement, useMemo } from 'react'

import { $workspaceIsPage } from '@/app/routes'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { runtimeTranslations } from '@/i18n/runtime'
import { sessionTitle } from '@/lib/chat-runtime'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { confirm } from '@/store/confirm'
import { $activeConnectionId } from '@/store/connections'
import { $draftTabFolders, draftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { frontPane } from '@/store/fronted-chat'
import { $gateway } from '@/store/gateway'
import { $newChatShown } from '@/store/launch-restore'
import {
  $activeGatewayProfile,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  type AgentProfileRoute,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import { $projectScope } from '@/store/project-scope'
import {
  $activeSessionId,
  $cronSessions,
  $currentCwd,
  $freshDraftKey,
  $messagingSessions,
  $newChatWorkspaceTarget,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows
} from '@/store/session'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { $removedSessionIds } from '@/store/session-removal'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { runtimeSessionOwner } from '@/store/session-runtime-owners'
import { $sessionStates, $sessionTiles, type SessionTile } from '@/store/session-states'

import { DeleteChatDescription } from './delete-chat-description'
import { sessionRowKey } from './simplified-session-identity'

/** A synthetic identity for the sessionless fresh draft the main tab shows. Real
 *  ids never start with this prefix, and nothing sends it to a backend: the row
 *  only focuses the main pane and vanishes when its first send mints a session. */
export const NEW_SESSION_DRAFT_ID = '__hermes-new-session-draft__'

/** The fresh-draft lifecycle (`$freshDraftKey`) whose sidebar row the user
 *  deleted. The main tab's sessionless draft has nothing stored to delete, so
 *  Delete only takes its row out of the list; the next New chat rotates the key
 *  and brings a row back, and the first send lists the real chat as usual. */
export const $dismissedMainDraftKey = atom<null | string>(null)

const mainDraftDismissed = (dismissedKey: null | string, freshDraftKey: string) =>
  dismissedKey !== null && dismissedKey === freshDraftKey

interface DraftOwner {
  connectionId: string | null
  profile: string
}

/** The main draft's owner plus the folder its first send runs in, so its row
 *  is filed where the chat will live (a project's "+" → that project). */
interface MainDraft extends DraftOwner {
  cwd: string
}

interface ProvisionalChatInput {
  /** A chat that must look like a real row but is not in `$sessions` yet. */
  mainDraft: MainDraft | null
  realIds: ReadonlySet<string>
  removed: ReadonlySet<string>
  stubs: readonly SessionInfo[]
  /** The folder the client last asked each tab to use, by runtime id (`$draftTabFolders`). */
  tabFolders: Readonly<Record<string, string>>
  tiles: readonly Pick<SessionTile, 'runtimeId' | 'storedSessionId'>[]
  /** The localized "Untitled chat" copy for this shell. */
  untitledLabel: string
}

/** One owner resolution for every provisional row: the exact registry route
 *  `resolveNewChatOwnerRoute` reports, with the route's backend alias
 *  (`targetProfile`) winning over its display name. A row keyed by the alias
 *  lands under the agent card the backend serves; keying it by the display
 *  name would mint a phantom second card for the same agent. */
function ownerFromRoute(route: AgentProfileRoute | null, fallbackProfile: null | string): DraftOwner {
  return {
    connectionId: route?.connectionId ?? null,
    profile: normalizeProfileKey(route?.targetProfile || route?.profile || fallbackProfile)
  }
}

/** The provisional rows a new-chat state contributes to the sidebar:
 *
 *  - one for the main tab's sessionless fresh draft, and
 *  - one per OPEN unlisted draft tab (its stub in `$unlistedSessionOwnerRows`).
 *
 *  A stub is dropped the moment its first send lists a real row, so the same id
 *  promotes in place instead of duplicating. A stub whose tab has been closed is
 *  never rendered: an unsent chat has no history and no agent chat count. A
 *  hidden (bot/messaging), archived, archived-adjacent, or already-titled row is
 *  not a draft at all: it lives in this atom only so owner lookups can reach it,
 *  and painting it as "Untitled chat" would masquerade a real chat as unsent. */
export function collectProvisionalChats(input: ProvisionalChatInput): SessionInfo[] {
  const rows: SessionInfo[] = []
  const openTileIds = new Set(input.tiles.map(tile => tile.storedSessionId))
  const runtimeOf = new Map(input.tiles.map(tile => [tile.storedSessionId, tile.runtimeId]))
  const now = Date.now() / 1000

  if (input.mainDraft) {
    rows.push({
      connection_id: input.mainDraft.connectionId || undefined,
      cwd: input.mainDraft.cwd || null,
      ended_at: null,
      id: NEW_SESSION_DRAFT_ID,
      input_tokens: 0,
      is_active: true,
      is_default_profile: input.mainDraft.profile === 'default',
      last_active: now,
      message_count: 0,
      model: null,
      output_tokens: 0,
      preview: null,
      profile: input.mainDraft.profile,
      provisional: true,
      source: 'desktop',
      started_at: now,
      title: input.untitledLabel,
      tool_call_count: 0
    })
  }

  for (const stub of input.stubs) {
    if (!openTileIds.has(stub.id) || input.realIds.has(stub.id)) {
      continue
    }

    if (input.removed.has(stub.id) || input.removed.has(sessionRowKey(stub))) {
      continue
    }

    if (
      stub.hidden ||
      stub.is_internal_child ||
      stub.archived ||
      stub.title?.trim() ||
      stub.preview?.trim() ||
      stub.message_count > 0 ||
      stub.tool_call_count > 0
    ) {
      continue
    }

    // File the row by the folder the client asked the tab to use: a Home tab's
    // stub carries the gateway's fallback folder, which can sit inside a project.
    rows.push({
      ...stub,
      cwd: draftTabFolder(runtimeOf.get(stub.id), input.tabFolders) ?? stub.cwd,
      preview: null,
      provisional: true,
      title: input.untitledLabel
    })
  }

  return rows
}

/** The owner a sessionless main draft would send under: its pinned route first,
 *  then the profile pick, then the ambient gateway (matching
 *  `resolveNewChatOwnerRoute`). Null when main is not showing a fresh draft. */
export function mainDraftOwner(): MainDraft | null {
  if (
    !$newChatShown.get() ||
    $selectedStoredSessionId.get() ||
    $activeSessionId.get() ||
    $workspaceIsPage.get() ||
    mainDraftDismissed($dismissedMainDraftKey.get(), $freshDraftKey.get())
  ) {
    return null
  }

  const route = resolveNewChatOwnerRoute()

  return { ...ownerFromRoute(route, $newChatProfile.get() || $activeGatewayProfile.get()), cwd: resolveFreshDraftCwd() }
}

/** Everything `mainChatOwner` reads, for a listener. */
export const mainChatOwnerStores = [
  $activeSessionId,
  $dismissedMainDraftKey,
  $freshDraftKey,
  $newChatConnectionId,
  $newChatProfile,
  $newChatRoute,
  $newChatShown,
  $selectedStoredSessionId,
  $workspaceIsPage
] as const

/** Who answers the unsent chat on screen in main: the owner its row stands for, as the route Send uses. While
 *  its first message creates the session, the session's own. Null when main shows no chat. */
export function mainChatOwner(): SessionOwnerScope {
  const draft = mainDraftOwner()

  if (draft) {
    return resolveNewChatOwnerRoute() ?? draft.profile
  }

  return $workspaceIsPage.get() ? null : (runtimeSessionOwner($activeSessionId.get()) ?? null)
}

/** Live store snapshot for non-React callers and tests. */
export function collectCurrentProvisionalChats(untitledLabel: string): SessionInfo[] {
  return collectProvisionalChats({
    mainDraft: mainDraftOwner(),
    realIds: new Set(
      [...$sessions.get(), ...$cronSessions.get(), ...$messagingSessions.get()].map(row => row.id)
    ),
    removed: $removedSessionIds.get(),
    stubs: $unlistedSessionOwnerRows.get(),
    tabFolders: $draftTabFolders.get(),
    tiles: $sessionTiles.get(),
    untitledLabel
  })
}

/** The current draft owner, subscribed to every input `resolveNewChatOwnerRoute`
 *  reads: the explicit agent route, the profile pick, the source captured with
 *  that pick (`$newChatConnectionId`), and the ambient gateway/profile. */
export function useDraftOwner(): DraftOwner {
  // Selected, not memoized on the subscribed values: the resolver takes no arguments, so a compiled
  // memo kept the last machine when a new chat moved to the same agent name on another one.
  const key = useStoresSelector(
    [$newChatRoute, $newChatProfile, $newChatConnectionId, $activeGatewayProfile, $activeConnectionId, $gateway],
    () => {
      const owner = ownerFromRoute(resolveNewChatOwnerRoute(), $newChatProfile.get() || $activeGatewayProfile.get())

      return JSON.stringify([owner.connectionId, owner.profile])
    }
  )

  return useMemo(() => {
    const [connectionId, profile] = JSON.parse(key) as [null | string, string]

    return { connectionId, profile }
  }, [key])
}

/** The main draft's folder, computed FROM the subscribed values: the React
 *  Compiler memoizes an atom read whose inputs it cannot see, so a bare
 *  `resolveFreshDraftCwd()` here would keep the first folder forever. */
export function useFreshDraftCwd(): string {
  const target = useStore($newChatWorkspaceTarget)
  const cwd = useStore($currentCwd)
  const scope = useStore($projectScope)
  // The new-chat default folder is per profile.
  const newChatProfile = useStore($newChatProfile)
  const activeProfile = useStore($activeGatewayProfile)

  return useMemo(
    () => resolveFreshDraftCwd(target, cwd, scope, newChatProfile || activeProfile),
    [activeProfile, cwd, newChatProfile, scope, target]
  )
}

/** The sidebar's provisional rows, subscribed to the stores that move them. */
export function useProvisionalChats(): SessionInfo[] {
  const { t } = useI18n()
  const untitledLabel = t.sidebar.row.untitledPlaceholder
  const draftOwner = useDraftOwner()
  const draftCwd = useFreshDraftCwd()
  const stubs = useStore($unlistedSessionOwnerRows)
  const tabFolders = useStore($draftTabFolders)
  // Only the unsent drafts' own tabs: opening, moving or binding any other tab moves no row here.
  const draftTiles = useStoreSelector($sessionTiles, tiles =>
    JSON.stringify(
      tiles
        .filter(tile => stubs.some(stub => stub.id === tile.storedSessionId))
        .map(({ runtimeId, storedSessionId }) => ({ runtimeId, storedSessionId }))
    )
  )
  const sessions = useStore($sessions)
  const cron = useStore($cronSessions)
  const messaging = useStore($messagingSessions)
  const removed = useStore($removedSessionIds)
  // One flag, not the selection itself: moving from one chat to another must not rebuild the
  // sidebar's rows (and with them every agent card) when the draft row stays closed either way.
  const mainDraftOpen = useStoresSelector(
    [
      $newChatShown,
      $selectedStoredSessionId,
      $activeSessionId,
      $workspaceIsPage,
      $freshDraftKey,
      $dismissedMainDraftKey
    ],
    () =>
      $newChatShown.get() &&
      !$selectedStoredSessionId.get() &&
      !$activeSessionId.get() &&
      !$workspaceIsPage.get() &&
      !mainDraftDismissed($dismissedMainDraftKey.get(), $freshDraftKey.get())
  )

  return useMemo(() => {
    // The envelope (fresh draft, page, pin) lives in the same atoms the hook
    // subscribes to, so a session picked mid-render already closes the row.
    const mainDraft = mainDraftOpen ? { ...draftOwner, cwd: draftCwd } : null

    return collectProvisionalChats({
      mainDraft,
      realIds: new Set([...sessions, ...cron, ...messaging].map(row => row.id)),
      removed,
      stubs,
      tabFolders,
      tiles: JSON.parse(draftTiles) as ProvisionalChatInput['tiles'],
      untitledLabel
    })
  }, [
    cron,
    draftCwd,
    draftOwner,
    draftTiles,
    mainDraftOpen,
    messaging,
    removed,
    sessions,
    stubs,
    tabFolders,
    untitledLabel
  ])
}

/** Whether a provisional row's draft tab may have history: its live runtime
 *  holds messages or a turn. Some first sends (attachment-only, Bot Mode) do
 *  not list a real row, so the sidebar keeps painting "Untitled chat" until the
 *  next refresh even though the chat now has history.
 *
 *  Unknown never reads as empty (same rule as `isUntouchedDraftTile`): a
 *  reconnect or `session.reclaimed` unbinds the tab's runtime and drops its
 *  state while the row stays provisional, so a tab with no bound runtime or no
 *  state for it counts as having history. A freshly opened draft tab binds its
 *  runtime with an empty state, so it still reads as unsent. */
export function provisionalChatHasHistory(id: string): boolean {
  const runtimeId = $sessionTiles.get().find(tile => tile.storedSessionId === id)?.runtimeId
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  return !state || state.messages.length > 0 || state.busy || state.awaitingResponse
}

/** Delete a provisional chat from the sidebar.
 *
 *  - The main tab's sessionless draft has no session anywhere: its row is
 *    dismissed locally and nothing reaches a backend.
 *  - An unlisted draft tab already minted a 0-message session, so it goes
 *    through the ordinary delete (`removeSession`), which routes to its owner,
 *    tombstones the id, drops its stub and closes its tab.
 *  - A draft tab that has already sent is a real chat with history, so it asks
 *    the same confirmation every other session delete does. */
export function deleteProvisionalChat(
  row: SessionInfo,
  removeSession: (id: string, row?: SessionInfo) => unknown
): void {
  if (row.id === NEW_SESSION_DRAFT_ID) {
    $dismissedMainDraftKey.set($freshDraftKey.get())

    return
  }

  if (!provisionalChatHasHistory(row.id)) {
    removeSession(row.id, row)

    return
  }

  const t = runtimeTranslations()
  const r = t.sidebar.row

  void confirm({
    busyLabel: r.deleting,
    confirmLabel: t.common.delete,
    description: createElement(DeleteChatDescription, { sessionId: row.id, text: r.deleteDesc(sessionTitle(row)) }),
    destructive: true,
    doneLabel: r.deleted,
    onConfirm: async () => {
      await removeSession(row.id, row)
    },
    title: r.deleteTitle
  })
}

/** Switch to a provisional chat's own surface: its draft tab, or the main
 *  workspace for the fresh draft that has no session yet. */
export function openProvisionalChat(id: string): void {
  if (id === NEW_SESSION_DRAFT_ID) {
    frontPane('workspace')

    return
  }

  const tile = $sessionTiles.get().find(entry => entry.storedSessionId === id)

  if (tile) {
    frontPane(`${TILE_PANE_PREFIX}${tile.storedSessionId}`)
  }
}
