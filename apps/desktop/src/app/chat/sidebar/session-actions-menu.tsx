import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { createContext, useContext, useEffect, useRef, useState } from 'react'

import { $apiRequestScope, ambientOwnerConnectionId } from '@/api/client'
import { mutateSessionHttp } from '@/api/sessions'
import { openSession } from '@/app/open-session'
import {
  closeAllTreeTabs,
  closeOtherTreeTabs,
  closeTreeTabsToRight,
  reloadTreePane,
  treeTabCloseTargets
} from '@/components/pane-shell/tree/store'
import {
  type ActionItemSpec,
  ActionsContextMenu,
  ActionsMenu,
  type MenuKit,
  renderActionItem
} from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ColorSwatches } from '@/components/ui/color-swatches'
import { CopyButton } from '@/components/ui/copy-button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { renameSession } from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { ArchiveOff } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { PROFILE_SWATCHES } from '@/lib/profile-color'
import { exportSession } from '@/lib/session-export'
import { useStoreSelector } from '@/lib/use-session-slice'
import { confirm } from '@/store/confirm'
import { activeGateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  agentPortalProjectsFor,
  DETACHED_PORTAL_PROJECT,
  openPortalCreateProjectDialog,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalCarriedSessions, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import {
  moveSessionToPortalProjectSynced,
  portalSessionRowFor,
  restorePortalSessionMembershipSynced
} from '@/store/portal-projects-sync'
import { normalizeProfileKey } from '@/store/profile'
import {
  $projectTree,
  applyRenamedSessionTitle,
  moveSessionToProject,
  projectIdForCwd,
  projectRootCwd,
  refreshProjectTree
} from '@/store/projects'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessions,
  $unreadFinishedSessionIds,
  applySessionTitle,
  markSessionRead,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionPinId
} from '@/store/session'
import { $sessionColorOverrides, setSessionColorOverride } from '@/store/session-color'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { type SessionOwnerRoute, sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, closeAllOpenSessionTiles, requestForOwnedSession } from '@/store/session-states'
import { ackStoredSessionId } from '@/store/session-unread'
import { $sessionListSpansProfiles } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { canOpenSessionInTerminal, canOpenSessionWindow, openSessionInTerminal } from '@/store/windows'

import type { SessionTitleResponse } from '../../types'

import { $sidebarRowSelection, sidebarRowKey } from './selection'

// Rename a session, preferring the gateway's session.title RPC over REST.
//
// A freshly *branched* session (and any brand-new chat) lives only in the
// gateway's in-memory _sessions map keyed by its RUNTIME id — no row is
// persisted to state.db until the first turn. REST PATCH /api/sessions/{id}
// resolves against the stored sessions table, so it 404s ("Session not found")
// on these runtime-only sessions. The session.title RPC resolves the live
// runtime session AND persists the row on demand, so it succeeds where REST
// cannot. This mirrors the /title slash command's fix (use-prompt-actions.ts).
//
// We only take the RPC path for the ACTIVE/selected session: its runtime id is
// known ($activeSessionId) and it lives on the active gateway, so there is no
// profile-routing ambiguity. Every other row (already persisted, possibly on a
// background profile) keeps the REST path, which handles profile scoping and a
// non-empty title is required by the RPC (it rejects clears), so clears stay on
// REST too.
/** Resolve a live runtime id for a stored session id, from any surface that
 *  currently holds one — not just the selected-primary row.
 *
 *  A branched session opens as its own TAB and deliberately does NOT become the
 *  selected primary row, so `$selectedStoredSessionId`/`$activeSessionId` do not
 *  see it. Until its first turn it also has no persisted DB row, so a REST
 *  rename 404s "session not found". But the branch flow binds a runtime and
 *  stores it on the tile (`patchSessionTile(..., { runtimeId })`), and
 *  `$sessionStates` is keyed by runtime id with `storedSessionId` on each state.
 *  Consulting those lets the working `session.title` RPC path fire for a
 *  just-branched draft instead of falling through to a 404. (#70317) */
function resolveRuntimeIdForStored(storedSessionId: string): null | string {
  if (storedSessionId === $selectedStoredSessionId.get()) {
    const active = $activeSessionId.get()

    if (active) {
      return active
    }
  }

  const tileRuntimeId = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId

  if (tileRuntimeId) {
    return tileRuntimeId
  }

  for (const [runtimeId, state] of Object.entries($sessionStates.get())) {
    if (state.storedSessionId === storedSessionId) {
      return runtimeId
    }
  }

  return null
}

export async function renameSessionPreferringRpc(
  storedSessionId: string,
  title: string,
  profile?: string,
  ownerRoute?: SessionOwnerRoute
): Promise<{ title?: string }> {
  // Messaging-platform rows (telegram, discord, …) live in the messaging
  // slice, not recents — a recents-only lookup misses them and the rename
  // falls through to the active gateway profile instead of the owning bot
  // profile (#126732). Resolve across every sidebar slice.
  const requestedProfile = (profile ?? '').trim()
  const matchedRow = ownerLookupSessionRows().find(
    s =>
      sessionMatchesStoredId(s, storedSessionId) &&
      (!requestedProfile || (s.profile || 'default') === requestedProfile)
  )
  const resolvedProfile = requestedProfile || matchedRow?.profile || undefined
  const resolvedOwner = ownerRoute ?? (matchedRow ? sessionOwnerRouteFromRow(matchedRow) : undefined)

  const scope = $apiRequestScope.get()
  const ambientOwner = matchesAmbientSessionOwner(resolvedOwner, scope.profile, resolvedProfile)

  const runtimeId = ambientOwner
    ? resolveRuntimeIdForStored(storedSessionId)
    : resolvedOwner
      ? $sessionTiles
          .get()
          .find(
            tile =>
              tile.storedSessionId === storedSessionId &&
              tile.ownerRoute?.connectionId === resolvedOwner.connectionId &&
              tile.ownerRoute?.profile === resolvedOwner.profile
          )?.runtimeId
      : undefined

  const gateway = activeGateway()

  if (title && runtimeId && gateway) {
    try {
      // The runtime lives on its owner's backend; the ambient socket would
      // refuse a secondary profile's session and drop us to REST.
      const result = await requestForOwnedSession<SessionTitleResponse>(
        runtimeId,
        ambientRequestFor(gateway),
        'session.title',
        { session_id: runtimeId, title }
      )

      return { title: result?.title ?? title }
    } catch (err) {
      // Fall through to REST — e.g. the socket is mid-reconnect. REST still
      // works for any session that already has a persisted row. Log so a
      // genuine RPC-side failure (which then surfaces a REST 404 for the
      // runtime id) is at least diagnosable instead of silently swallowed.
      console.warn('session.title RPC rename failed; falling back to REST', err)
    }
  }

  return resolvedOwner
    ? mutateSessionHttp(storedSessionId, 'PATCH', { title }, resolvedOwner)
    : renameSession(storedSessionId, title, resolvedProfile)
}

interface SessionActions {
  sessionId: string
  title: string
  /** The row's multi-selection identity. Derivable from (profile, sessionId)
   *  via selection.ts `sidebarRowKey`, so sidebar rows need not pass it;
   *  override only where the row key differs from that pair. When the row is
   *  part of a 2+ row selection, the right menu escalates Archive/Delete into
   *  batch verbs acting on every selected row. Surfaces that are not sidebar
   *  rows (tabs, the chat header) keep the derived key — harmless, they never
   *  sit inside the sidebar's batch-action context. */
  rowKey?: string
  pinned?: boolean
  /** Backend-derived read state — drives the Mark as unread/read label. */
  unread?: boolean
  /** The row is already archived (the sidebar's Archived view): the shared
   *  archive verb becomes Unarchive and restores the session (#98813). */
  archived?: boolean
  profile?: string
  ownerRoute?: SessionOwnerRoute
  onPin?: () => void
  /** Toggle the persisted read-state watermark for this row. */
  onToggleUnread?: () => void
  onBranch?: () => void
  onArchive?: () => void
  onDelete?: () => void
  /** Close this surface (a tile tab) — omitted where nothing closes (sidebar
   *  rows, the main tab). */
  onClose?: () => void
  /** TAB surfaces: the session is already a tab, so "Open in new tab" is
   *  nonsense there — sidebar rows/dropdowns keep it. */
  surface?: 'row' | 'tab'
  /** May this session be renamed? False for a canonical Bot Chat tab: its
   *  exact title is the bot's identity (the backend guard refuses a user
   *  rename and the caption never reads the stored title anyway — #124857),
   *  so the Rename item and dialog are omitted instead of toasting success
   *  over a no-op. Mirrors how onPin/onBranch are gated. */
  renameable?: boolean
  /** The tab's layout-tree pane id (`session-tile:<id>` or `workspace`) — enables
   *  the Close-others / to-the-right / all tab verbs. Tab surfaces only. */
  tabPaneId?: string
  /** The MAIN tab's escape hatch: hide the zone's tab bar (it sticky-shows
   *  once a tab is ever gained; this is the explicit off switch). */
  onHideTabBar?: () => void
  /** Extra domain rows (a bot-mode agent chat tab's Hide/Show agent name) that
   *  ride along with the session verbs. Renders nothing when absent. */
  extraItems?: (kit: MenuKit) => React.ReactNode
}

// The color picker inside the session menu's Appearance submenu. Its own
// component so only an OPEN submenu subscribes to the stores (not every row's
// menu). Reads/writes the override keyed by the DURABLE id so a color survives
// compression; clearing falls back to the inherited project color.
function SessionColorSwatches({ sessionId }: { sessionId: string }) {
  const { t } = useI18n()
  const overrides = useStore($sessionColorOverrides)
  const session = useStore($sessions).find(s => sessionMatchesStoredId(s, sessionId))
  const durableId = session ? sessionPinId(session) : sessionId

  return (
    <ColorSwatches
      clearIcon="circle-slash"
      clearLabel={t.sidebar.projects.noColor}
      onChange={color => setSessionColorOverride(durableId, color)}
      swatches={PROFILE_SWATCHES}
      value={overrides[durableId] ?? null}
    />
  )
}

// The project list inside the session menu's "Move to project" submenu. Its own
// component so only an OPEN submenu subscribes to the stores (same reasoning as
// SessionColorSwatches). Re-homes the session's workspace at the target
// project's root — the fix for a chat created in the wrong folder. The current
// owner and folderless projects (the Home bucket) are excluded: there is
// nothing to move into.
function MoveToProjectItems({ kit, sessionId, profile }: { kit: MenuKit; sessionId: string; profile?: string }) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const tree = useStore($projectTree)
  const session = useStore($sessions).find(s => sessionMatchesStoredId(s, sessionId))
  const cwd = session?.cwd?.trim() || ''
  const currentProjectId = cwd ? projectIdForCwd(cwd) : null
  const targets = tree.filter(node => node.id !== currentProjectId && !node.isNoProject && projectRootCwd(node))

  // The flat (non-grouped) sidebar view only warms $projectTree on a
  // background timer (PROJECT_TREE_WARM_MS in sidebar/index.tsx), so opening
  // this submenu before that timer fires — or before the grouped view has
  // ever been visited this run — showed "No other projects" even when
  // projects exist. Refresh on open so the list is authoritative regardless
  // of sidebar grouping state or timing.
  useEffect(() => {
    void refreshProjectTree()
  }, [])

  if (targets.length === 0) {
    return <kit.Item disabled>{p.moveNoProjects}</kit.Item>
  }

  return (
    <>
      {targets.map(node => (
        <kit.Item
          key={node.id}
          onSelect={() => {
            triggerHaptic('selection')
            moveSessionToProject(sessionId, node.id, profile)
              .then(() => notify({ durationMs: 2_000, kind: 'success', message: p.movedTo(node.label) }))
              .catch(err => notifyError(err, p.moveFailed))
          }}
        >
          {node.label}
        </kit.Item>
      ))}
    </>
  )
}

function PortalMoveToProjectItems({
  kit,
  ownerRoute,
  profile,
  sessionId,
  title
}: {
  kit: MenuKit
  ownerRoute?: SessionOwnerRoute
  profile?: string
  sessionId: string
  title: string
}) {
  const allProjects = useStore($portalAgentProjects)
  const backendSupport = useStore($portalProjectBackendSupport)
  const optimisticMap = useStore($portalOptimisticSessionProject)
  const liveRows = useStore($sessions)
  const hydratedRows = useStore($portalProjectSessions)
  const carried = useStore($portalCarriedSessions)

  const owner = {
    connectionId: ownerRoute?.connectionId ?? null,
    profile: ownerRoute?.targetProfile || ownerRoute?.profile || profile || 'default'
  }

  const session = portalSessionRowFor(liveRows, hydratedRows, owner, sessionId, {
    carried: visiblePortalCarriedRows(carried),
    unrouted: !ownerRoute
  })

  const agentLabel = owner.profile
  const entry = agentPortalProjectsFor(allProjects, owner)

  const backendSupportsProjectId = ownerSupportsProjectMembership(
    owner,
    session ? [session] : undefined,
    backendSupport
  )

  const optimistic = optimisticMap[portalOptimisticKey(owner, sessionId)]

  const sessionProbe = {
    cwd: session?.cwd,
    git_repo_root: session?.git_repo_root,
    id: sessionId,
    ...(session && Object.hasOwn(session, 'project_id') ? { project_id: session.project_id } : {})
  }

  const currentProjectId = resolvePortalProjectForSession(entry, sessionProbe, undefined, {
    backendSupportsProjectId,
    optimistic
  })

  const activeProjects = entry.projects.filter(project => !project.archived)

  return (
    <>
      <div className="portal-project-submenu-heading">{agentLabel} projects</div>
      {activeProjects.map(project => {
        const active = project.id === currentProjectId

        return (
          <kit.Item
            key={project.id}
            onSelect={() => {
              if (active) {
                return
              }

              triggerHaptic('selection')

              const previousProject = currentProjectId
                ? (entry.projects.find(item => item.id === currentProjectId) ?? null)
                : null

              const prior = {
                backendSupported: backendSupportsProjectId,
                fallbackProject: previousProject,
                movedTo: project.backend
                  ? { storedProjectId: project.id }
                  : { localProjectId: project.id, storedProjectId: null },
                storedProjectId: session?.project_id
              }

              void moveSessionToPortalProjectSynced(owner, sessionId, project).then(ok => {
                if (!ok) {
                  return
                }

                notify({
                  action: {
                    label: 'Undo',
                    onClick: () => void restorePortalSessionMembershipSynced(owner, sessionId, prior)
                  },
                  durationMs: 4_000,
                  kind: 'success',
                  message: `Moved to ${project.name}.`
                })
              })
            }}
          >
            <Codicon
              aria-hidden
              name={project.icon || 'folder'}
              size="0.875rem"
              style={project.color ? { color: project.color } : undefined}
            />
            <span className="truncate">{project.name}</span>
            {active ? <Codicon aria-hidden className="ml-auto" name="check" size="0.75rem" /> : null}
          </kit.Item>
        )
      })}
      {currentProjectId ? (
        <kit.Item
          onSelect={() => {
            triggerHaptic('selection')

            const previousProject = currentProjectId
              ? (entry.projects.find(item => item.id === currentProjectId) ?? null)
              : null

            const prior = {
              backendSupported: backendSupportsProjectId,
              fallbackProject: previousProject,
              movedTo: { storedProjectId: DETACHED_PORTAL_PROJECT },
              storedProjectId: session?.project_id
            }

            void moveSessionToPortalProjectSynced(owner, sessionId, null, { detach: true }).then(ok => {
              if (!ok) {
                return
              }

              notify({
                action: {
                  label: 'Undo',
                  onClick: () => void restorePortalSessionMembershipSynced(owner, sessionId, prior)
                },
                durationMs: 4_000,
                kind: 'info',
                message: 'Removed from project.'
              })
            })
          }}
        >
          <Codicon aria-hidden name="close" size="0.875rem" />
          <span>Remove from project</span>
        </kit.Item>
      ) : null}
      {activeProjects.length > 0 && <kit.Separator />}
      <kit.Item
        onSelect={() => {
          triggerHaptic('selection')
          openPortalCreateProjectDialog({
            agentLabel,
            owner,
            session: { id: sessionId, title },
            unrouted: !ownerRoute
          })
        }}
      >
        <Codicon aria-hidden name="add" size="0.875rem" />
        <span>New project…</span>
      </kit.Item>
    </>
  )
}
/** Whether a row is the ambient owner. An untagged row rides the ambient CONNECTION, but only
 *  when its own profile names the ambient profile: a search-only hit served by another profile is
 *  a different backend profile, never this window's owner — treating it as ambient let Rename
 *  resolve a same-id runtime from the active profile's tile and retitle the wrong chat (HADESK-608). */
function matchesAmbientSessionOwner(
  ownerRoute: SessionOwnerRoute | undefined,
  profile: string | null,
  rowProfile?: string | null
): boolean {
  if (ownerRoute) {
    return ownerRoute.connectionId === ambientOwnerConnectionId() && ownerRoute.profile === (profile || 'default')
  }

  return !rowProfile || normalizeProfileKey(rowProfile) === normalizeProfileKey(profile)
}

/** The redesign's list spans every profile and machine, so a row's terminal and project moves are
 *  offered only for the ambient owner (both act through this window's profile). Classic lists one
 *  connection and offers them on every row, as main does. */
function sessionActionScope(
  ownerRoute: SessionOwnerRoute | undefined,
  profile: string | undefined,
  ambientOnly: boolean,
  scopeProfile: string | null
) {
  const ambient = !ambientOnly || matchesAmbientSessionOwner(ownerRoute, scopeProfile, profile)

  return {
    profile: ownerRoute ?? profile,
    ambient,
    canOpenTerminal: canOpenSessionInTerminal() && ambient,
    workspace: ownerRoute ? { workspaceMode: 'sessions' as const, ownerRoute } : undefined
  }
}

/** The row menu always leads with this item; when the session is already a tab it stays in place,
 *  disabled with the "Already open" hint so the rest of the menu never shifts. */
function openInNewTabMenuItem({
  alreadyOpen,
  alreadyTabbed,
  hint,
  label,
  onOpen,
  sessionId
}: {
  alreadyOpen: string
  alreadyTabbed: boolean
  hint: string
  label: string
  onOpen: () => void
  sessionId: string | null
}): ActionItemSpec {
  return {
    ...(alreadyTabbed ? { ariaLabel: alreadyOpen, hint } : {}),
    disabled: !sessionId || alreadyTabbed,
    icon: 'browser',
    label,
    onSelect: () => {
      triggerHaptic('selection')
      onOpen()
    }
  }
}


/** What a batch verb does to the row-selection keys. The sidebar containers
 *  (classic ChatSidebar, PortalSidebar) resolve row keys to their own session
 *  rows and dispatch the SAME per-session verb each row uses (fire-and-forget,
 *  reports its own failures), then clear the selection. Provided once per
 *  shell, consumed by every row's menu through the React tree (Radix portals
 *  keep context). */
export interface RowSelectionBatchActions {
  archiveRows: (keys: ReadonlySet<string>) => void
  deleteRows: (keys: ReadonlySet<string>) => void
}

export const RowSelectionBatchActionsContext = createContext<RowSelectionBatchActions | null>(null)

/** Batch mode for a row's menus: non-null when the row is a member of a 2+
 *  row multi-selection AND the surrounding sidebar provides the batch verbs.
 *  Archive and Delete then act on EVERY selected row (labels carry the
 *  count); the single-row items (rename, pin, branch, export, …) keep
 *  addressing the right-clicked row. `run` reads the live selection at click
 *  time, not the snapshot the labels were built from. `rowKey` defaults to the
 *  sidebar identity of (profile, sessionId) — rows omit it, non-sidebar
 *  surfaces can override. */
function useRowBatchMode(args: { profile?: string; rowKey?: string; sessionId: string }) {
  const { rowKey = sidebarRowKey({ id: args.sessionId, profile: args.profile }) } = args
  const batchActions = useContext(RowSelectionBatchActionsContext)
  const count = useStoreSelector($sidebarRowSelection, selection =>
    rowKey && batchActions && selection.selected.has(rowKey) && selection.selected.size > 1
      ? selection.selected.size
      : 0
  )

  if (!batchActions || count === 0) {
    return null
  }

  return {
    count,
    run: (pick: (actions: RowSelectionBatchActions) => (keys: ReadonlySet<string>) => void) =>
      pick(batchActions)($sidebarRowSelection.get().selected)
  }
}

function formatBatchLabel(batch: { count: number } | null, label: string): string {
  return batch ? `${label} (${batch.count})` : label
}

/** Confirm-dialog subject: the selection count when the menu is in batch mode,
 *  else the right-clicked row's title ("…permanently delete “4 selected”. …").
 *  Lives at module scope so the return-JSX pays no branch — and `formatCount`
 *  receives the batch, keeping the null-guard in the one place. */
function batchConfirmTitle(
  batch: { count: number } | null,
  formatCount: (selection: { count: number }) => string,
  title: string
) {
  return batch ? formatCount(batch) : title
}

function useSessionActions({
  sessionId,
  title,
  rowKey,
  pinned = false,
  unread = false,
  archived = false,
  profile,
  ownerRoute,
  onPin,
  onToggleUnread,
  onBranch,
  onArchive,
  onDelete,
  onClose,
  onHideTabBar,
  extraItems,
  renameable = true,
  surface = 'row',
  tabPaneId
}: SessionActions) {
  const { t } = useI18n()
  const r = t.sidebar.row
  const scope = useStore($apiRequestScope)
  const ambientOnly = useStore($sessionListSpansProfiles)
  const portal = usePortalShell()

  const actionScope = sessionActionScope(ownerRoute, profile, ambientOnly, scope.profile)
  const batch = useRowBatchMode({ profile, rowKey, sessionId })
  const [renameOpen, setRenameOpen] = useState(false)
  // The rename item opens a Dialog. When a menu closes, Radix restores focus to
  // its trigger — for a sidebar row that trigger is the row's own <button>, so
  // focus lands there instead of the dialog's input: Space then activates the
  // row (selecting the session) and the arrow keys move the list rather than
  // the caret. Suppress that one restore so the dialog keeps focus; every other
  // action leaves the restore alone (it's the correct behavior for them). Mirrors
  // the project menu's appearance-popover guard.
  const suppressCloseFocusRef = useRef(false)
  const tiles = useStore($sessionTiles)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const isRemote = useStore($connection)?.mode === 'remote'
  // The row's finished-unread dot is cleared by opening the session (main or
  // tile) — this menu item is the explicit escape hatch for the rest.
  const isUnread = useStore($unreadFinishedSessionIds).includes(sessionId)

  // Already showing as a tab somewhere (a tile, or loaded in main — main IS
  // a tab). The item stays in the row menu for a stable order, disabled with
  // an "Already open" hint instead of vanishing.
  const alreadyTabbed = sessionId === selectedStoredSessionId || tiles.some(tile => tile.storedSessionId === sessionId)

  const spec = (partial: Omit<ActionItemSpec, 'onSelect'> & { onSelect: () => void }): ActionItemSpec => partial

  // OPEN — where else this session can go. A row always leads with "Open in
  // new tab"; when the session is already a tab it stays first but disabled,
  // so the menu's order never shifts. A tab surface IS a tab already, so it
  // only offers the window hop (and its own Close, below).
  const openItems: ActionItemSpec[] = [
    ...(surface === 'row'
      ? [
          openInNewTabMenuItem({
            alreadyOpen: r.openInNewTabAlreadyOpen,
            alreadyTabbed,
            hint: r.alreadyOpen,
            label: r.openInNewTab,
            // Stack into the MAIN zone as a tab (center dock; the strip
            // sticky-shows on gain) — the door to the tab bar. Focuses first
            // if the session is already on screen.
            onOpen: () => openSession(sessionId, () => undefined, 'tab', actionScope.workspace),
            sessionId
          })
        ]
      : []),
    ...(canOpenSessionWindow()
      ? [
          spec({
            disabled: !sessionId,
            icon: 'link-external',
            label: r.newWindow,
            onSelect: () => {
              triggerHaptic('selection')
              openSession(sessionId, () => undefined, 'window', actionScope.workspace)
            }
          })
        ]
      : []),
    // The user's OWN terminal, not the in-app pane: resumes the session in the
    // TUI. Hidden on a remote connection — the emulator we'd open runs on this
    // machine while the session (and its runtime) lives on the remote host.
    ...(actionScope.canOpenTerminal && !isRemote
      ? [
          spec({
            disabled: !sessionId,
            icon: 'terminal',
            label: r.openInTerminal,
            onSelect: () => {
              triggerHaptic('selection')

              // Read the row lazily: subscribing every row's menu to $sessions
              // would re-render the whole sidebar on each session update.
              const cwd =
                $sessions
                  .get()
                  .find(s => sessionMatchesStoredId(s, sessionId))
                  ?.cwd?.trim() || undefined

              void openSessionInTerminal(sessionId, { cwd, profile })
            }
          })
        ]
      : [])
  ]

  // IDENTITY — name/mark/reference the session. Rename is omitted (not
  // disabled) for a session whose title is not its name — a canonical Bot
  // Chat — so the menu never offers a verb whose result the user cannot see.
  const identityItems: ActionItemSpec[] = [
    ...(renameable
      ? [
          spec({
            disabled: !sessionId,
            icon: 'edit',
            label: r.rename,
            onSelect: () => {
              triggerHaptic('selection')
              // Keep focus off the row trigger so it lands in the dialog input.
              suppressCloseFocusRef.current = true
              setRenameOpen(true)
            }
          })
        ]
      : []),
    spec({
      disabled: !onPin,
      icon: 'pin',
      label: pinned ? r.unpin : r.pin,
      onSelect: () => {
        triggerHaptic('selection')
        onPin?.()
      }
    }),
    // One read-state item, driven by BOTH unread sources: the transient
    // finished-unread dot (isUnread) and the backend watermark (unread).
    // "Mark as read" clears whichever is lit; "Mark as unread" arms the
    // persisted watermark so the dot survives restarts.
    spec({
      disabled: !sessionId || (!onToggleUnread && !isUnread),
      // Closed envelope = unread, open envelope = read (codicon has mail and
      // mail-read, but no mail-unread glyph — verified against the font css).
      icon: unread || isUnread ? 'mail-read' : 'mail',
      label: unread || isUnread ? r.markRead : r.markUnread,
      onSelect: () => {
        triggerHaptic('selection')

        if (unread || isUnread) {
          // Clear the transient family dot immediately (and ack the persisted
          // watermark/marker so a list refresh doesn't repaint it)…
          markSessionRead(sessionId)
          ackStoredSessionId(sessionId)

          // …and retire the persisted watermark when the row carries one.
          if (unread) {
            onToggleUnread?.()
          }
        } else {
          onToggleUnread?.()
        }
      }
    })
  ]

  // WORK — derive/extract from the session.
  const workItems: ActionItemSpec[] = [
    spec({
      disabled: !onBranch,
      // Fork glyph to match the inline message action's GitFork icon
      // (assistant-message.tsx). NB: this codicon font has no `git-fork`
      // glyph (only `git-fork-private`); `repo-forked` is the fork icon.
      icon: 'repo-forked',
      label: r.branchFrom,
      onSelect: () => {
        triggerHaptic('selection')
        onBranch?.()
      }
    }),
    spec({
      disabled: !sessionId,
      icon: 'cloud-download',
      label: r.export,
      onSelect: () => {
        triggerHaptic('selection')
        void exportSession(sessionId, { profile: actionScope.profile, title })
      }
    })
  ]

  // TAB — verbs that act on the strip (tabs only; a row isn't a tab).
  const closeTargets = surface === 'tab' && tabPaneId ? treeTabCloseTargets(tabPaneId) : null

  const tabItems: ActionItemSpec[] =
    surface === 'tab'
      ? [
          ...(tabPaneId
            ? [
                spec({
                  icon: 'refresh',
                  label: t.zones.reload,
                  onSelect: () => {
                    triggerHaptic('selection')
                    reloadTreePane(tabPaneId)
                  }
                })
              ]
            : []),
          ...(onClose
            ? [
                spec({
                  disabled: false,
                  icon: 'close',
                  label: t.common.close,
                  onSelect: () => {
                    triggerHaptic('selection')
                    onClose()
                  }
                })
              ]
            : []),
          ...(tabPaneId
            ? [
                spec({
                  disabled: !closeTargets?.others,
                  icon: 'close-all',
                  label: t.zones.closeOthers,
                  onSelect: () => {
                    triggerHaptic('selection')
                    closeOtherTreeTabs(tabPaneId)
                  }
                }),
                spec({
                  disabled: !closeTargets?.right,
                  icon: 'arrow-right',
                  label: t.zones.closeToRight,
                  onSelect: () => {
                    triggerHaptic('selection')
                    closeTreeTabsToRight(tabPaneId)
                  }
                }),
                spec({
                  disabled: !closeTargets?.all,
                  icon: 'clear-all',
                  label: t.zones.closeAll,
                  onSelect: () => {
                    triggerHaptic('selection')
                    // Persist-close session tiles before dismissing the
                    // remaining tree panes, or Bot Mode rehydrates them
                    // from the shared tile bucket (#94137).
                    closeAllOpenSessionTiles(tabPaneId)
                    closeAllTreeTabs(tabPaneId)
                  }
                })
              ]
            : [])
        ]
      : []

  // DANGER — put it away / destroy it (delete stays last, destructive-red).
  const dangerItems: ActionItemSpec[] = [
    spec({
      disabled: !onArchive,
      // Already archived (the Archived view): the same verb restores the row
      // instead of re-archiving it (#98813). The wiring dispatches the shared
      // onArchive callback to the restore path based on the row's state. No
      // unarchive codicon exists, so the restore item carries the ArchiveOff
      // glyph the Settings → Archived Chats restore button already uses.
      icon: archived ? undefined : 'archive',
      iconNode: archived ? <ArchiveOff className="size-3.5" /> : undefined,
      label: formatBatchLabel(batch, archived ? r.unarchive : r.archive),
      onSelect: () => {
        triggerHaptic('selection')

        if (batch) {
          batch.run(actions => actions.archiveRows)

          return
        }

        onArchive?.()
      }
    }),
    {
      className: 'text-destructive focus:text-destructive',
      disabled: !onDelete,
      icon: 'trash',
      label: formatBatchLabel(batch, t.common.delete),
      onSelect: () => {
        triggerHaptic('warning')

        // Deleting is irreversible (the CLI path asks y/N; the desktop used to
        // fire instantly on click). Gate it behind an explicit confirm — see
        // #61470. The dialog owns the delete call, so every surface that routes
        // through this menu (sidebar rows, tab menus, the chat header) gets the
        // guard for free.
        if (onDelete) {
          const deleteTitle = batch ? batchConfirmTitle(batch, b => t.sidebar.selectedCount(b.count), title) : title
          const deleteAction = batch ? async () => batch.run(actions => actions.deleteRows) : async () => onDelete()
          // The question lives in the shell-level confirm() host, not this
          // menu: the sidebar unmounts at the narrow breakpoint, and a dialog
          // owned here would vanish mid-resize. The host keeps it open.
          void confirm({
            busyLabel: r.deleting,
            confirmLabel: t.common.delete,
            description: r.deleteDesc(deleteTitle),
            destructive: true,
            doneLabel: r.deleted,
            onConfirm: deleteAction,
            title: r.deleteTitle
          })
        }
      },
      variant: 'destructive'
    }
  ]

  const renderItems = (kit: MenuKit) => (
    <>
      {openItems.map(item => renderActionItem(kit, item))}
      {openItems.length > 0 && <kit.Separator />}
      {identityItems.map(item => renderActionItem(kit, item))}
      <kit.Sub>
        <kit.SubTrigger disabled={!sessionId}>
          <Codicon name="symbol-color" size="0.875rem" />
          <span>{t.sidebar.projects.menuAppearance}</span>
        </kit.SubTrigger>
        <kit.SubContent className="p-2">
          <SessionColorSwatches sessionId={sessionId} />
        </kit.SubContent>
      </kit.Sub>
      <CopyButton
        appearance={kit.copyAppearance}
        disabled={!sessionId}
        errorMessage={r.copyIdFailed}
        iconClassName="size-3.5 text-current"
        key={r.copyId}
        label={r.copyId}
        onCopyError={err => notifyError(err, r.copyIdFailed)}
        text={sessionId}
      />
      <kit.Separator />
      {workItems.map(item => renderActionItem(kit, item))}
      <kit.Sub>
        <kit.SubTrigger disabled={!sessionId || (!portal && !actionScope.ambient)}>
          <Codicon name="folder" size="0.875rem" />
          <span>{t.sidebar.projects.moveToProject}</span>
        </kit.SubTrigger>
        <kit.SubContent>
          {portal ? (
            <PortalMoveToProjectItems
              kit={kit}
              ownerRoute={ownerRoute}
              profile={profile}
              sessionId={sessionId}
              title={title}
            />
          ) : (
            <MoveToProjectItems kit={kit} profile={profile} sessionId={sessionId} />
          )}
        </kit.SubContent>
      </kit.Sub>
      {tabItems.length > 0 && (
        <>
          <kit.Separator />
          {tabItems.map(item => renderActionItem(kit, item))}
        </>
      )}
      {extraItems?.(kit)}
      <kit.Separator />
      {dangerItems.map(item => renderActionItem(kit, item))}
      {onHideTabBar && (
        <>
          <kit.Separator />
          {renderActionItem(kit, {
            disabled: false,
            icon: 'eye-closed',
            label: r.hideTabBar,
            onSelect: () => {
              triggerHaptic('selection')
              onHideTabBar()
            }
          })}
        </>
      )}
    </>
  )

  const renameDialog = renameable ? (
    <RenameSessionDialog
      currentTitle={title}
      onOpenChange={setRenameOpen}
      open={renameOpen}
      ownerRoute={ownerRoute}
      profile={profile}
      sessionId={sessionId}
    />
  ) : null

  // Consumed once per close: when rename was the action that closed the menu,
  // block Radix's focus-restore to the trigger so the dialog input keeps focus.
  const onCloseAutoFocus = (event: Event) => {
    if (suppressCloseFocusRef.current) {
      suppressCloseFocusRef.current = false
      event.preventDefault()
    }
  }

  return { onCloseAutoFocus, renameDialog, renderItems }
}

interface SessionActionsMenuProps
  extends
    SessionActions,
    Pick<React.ComponentProps<typeof ActionsMenu>, 'align' | 'onOpenChange' | 'open' | 'side' | 'sideOffset'> {
  children: React.ReactNode
}

/** The redesign's longer rows ("Move to project") keep one line: the menu grows past 160px. */
const SESSION_MENU_WIDTH = { classic: 'w-max min-w-40', portal: 'w-max min-w-40' } as const

export function SessionActionsMenu({
  children,
  align = 'end',
  onOpenChange,
  open,
  side,
  sideOffset = 6,
  ...actions
}: SessionActionsMenuProps) {
  const { t } = useI18n()
  const { onCloseAutoFocus, renameDialog, renderItems } = useSessionActions(actions)
  const menuWidth = SESSION_MENU_WIDTH[usePortalShell() ? 'portal' : 'classic']

  return (
    <>
      <ActionsMenu
        align={align}
        ariaLabel={t.sidebar.row.sessionActions}
        contentClassName={menuWidth}
        items={renderItems}
        onCloseAutoFocus={onCloseAutoFocus}
        onOpenChange={onOpenChange}
        open={open}
        side={side}
        sideOffset={sideOffset}
      >
        {children}
      </ActionsMenu>
      {renameDialog}
    </>
  )
}

interface SessionContextMenuProps extends SessionActions {
  children: React.ReactNode
}

export function SessionContextMenu({ children, ...actions }: SessionContextMenuProps) {
  const { t } = useI18n()
  const { onCloseAutoFocus, renameDialog, renderItems } = useSessionActions(actions)
  const menuWidth = SESSION_MENU_WIDTH[usePortalShell() ? 'portal' : 'classic']

  return (
    <>
      <ActionsContextMenu
        ariaLabel={t.sidebar.row.sessionActions}
        contentClassName={menuWidth}
        items={renderItems}
        onCloseAutoFocus={onCloseAutoFocus}
      >
        {children}
      </ActionsContextMenu>
      {renameDialog}
    </>
  )
}

interface RenameSessionDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  sessionId: string
  currentTitle: string
  profile?: string
  ownerRoute?: SessionOwnerRoute
}

function RenameSessionDialog({
  open,
  onOpenChange,
  sessionId,
  currentTitle,
  profile,
  ownerRoute
}: RenameSessionDialogProps) {
  const { t } = useI18n()
  const r = t.sidebar.row
  // The redesign names the field by its dialog: its placeholder ("Untitled chat") is not a name.
  const portal = usePortalShell()
  const [value, setValue] = useState(currentTitle)
  const [submitting, setSubmitting] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (open) {
      setValue(currentTitle)
      window.setTimeout(() => inputRef.current?.select(), 0)
    }
  }, [currentTitle, open])

  const submit = async () => {
    const next = value.trim()

    if (!sessionId || submitting) {
      return
    }

    if (next === currentTitle.trim()) {
      onOpenChange(false)

      return
    }

    setSubmitting(true)

    try {
      // Same all-slices resolution as above: a messaging row's rename must
      // carry its owning bot profile, not the ambient gateway profile.
      const targetProfile =
        (profile ?? '').trim() ||
        ownerLookupSessionRows().find(s => sessionMatchesStoredId(s, sessionId))?.profile ||
        undefined

      const result = await renameSessionPreferringRpc(sessionId, next, targetProfile, ownerRoute)
      const finalTitle = result.title || next || ''
      // One write, every list: patch the main store AND the project surfaces.
      // Bare-id patching only the recents slice left project-scoped rows
      // (overview previews, entered-project lanes) on the stale title until a
      // profile switch forced a refetch (#123337).
      applySessionTitle(sessionId, finalTitle || null)
      applyRenamedSessionTitle(sessionId, finalTitle || null)
      notify({ durationMs: 2_000, kind: 'success', message: r.renamed })
      onOpenChange(false)
    } catch (err) {
      notifyError(err, r.renameFailed)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{r.renameTitle}</DialogTitle>
        </DialogHeader>
        <Input
          aria-label={portal ? r.renameTitle : undefined}
          autoFocus
          disabled={submitting}
          onChange={event => setValue(event.target.value)}
          onKeyDown={event => {
            if (isSubmitEnter(event)) {
              event.preventDefault()
              void submit()
            } else if (event.key === 'Escape') {
              onOpenChange(false)
            }
          }}
          placeholder={r.untitledPlaceholder}
          ref={inputRef}
          value={value}
        />
        <DialogFooter>
          <Button disabled={submitting} onClick={() => onOpenChange(false)} type="button" variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={submitting} onClick={() => void submit()} type="button">
            {t.common.save}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
