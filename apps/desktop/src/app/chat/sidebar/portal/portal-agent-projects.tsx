import { useStore } from '@nanostores/react'
import { type DragEvent, type ReactNode, useEffect, useRef, useState } from 'react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { $contextMenu } from '@/app/context-menu/store'
import { ActionsContextMenu, ActionsMenu, type MenuKit } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Tip } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { ChevronRight, GitBranch, MoreVertical, Pencil, Plus, Trash2 } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { isGitRepoPath, openWorktreeDialog } from '@/store/coding-status'
import { confirm } from '@/store/confirm'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $hydratingSecondaryConnections } from '@/store/gateway-kept-routes'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { notify } from '@/store/notifications'
import {
  $portalProjectOrderByAgent,
  moveProjectOrder,
  persistProjectOrder,
  reorderProjectList,
  sortPortalProjects
} from '@/store/portal-agent-order'
import { $portalProjectTrees } from '@/store/portal-project-trees'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectImportDismissed,
  activePortalProjects,
  agentPortalProjectsFor,
  armPortalProjectNewChat,
  dismissPortalProjectImport,
  legacyPortalProjectImportCandidates,
  ownerSupportsProjectMembership,
  PORTAL_PROJECT_NAME_MAX,
  type PortalProject,
  setPortalProjectExpanded
} from '@/store/portal-projects'
import { $portalProjectImporting, importLegacyPortalProjectMemberships } from '@/store/portal-projects-import'
import { fetchLocalPortalProjectSessions } from '@/store/portal-projects-local'
import {
  addPortalProjectFolderSynced,
  deletePortalProjectSynced,
  fetchPortalProjectSessions,
  loadMorePortalProjectSessions,
  removePortalProjectAgentSynced,
  renamePortalProjectSynced,
  setPortalProjectAgentsSynced,
  setPortalProjectAppearanceSynced
} from '@/store/portal-projects-sync'
import type { AgentProfileRoute } from '@/store/profile'
import {
  $activeProjectId,
  copyPath,
  pickProjectFolder,
  requestStartWorkSession,
  revealPath,
  setActiveProject
} from '@/store/projects'
import { $selectedStoredSessionId } from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'

import type { NewSessionSplitHandler } from '../../new-session-drag'
import { drawableProjectIcon, ProjectAppearancePicker } from '../projects/project-appearance'
import { newChatOpensNewTab, newSessionSplitTarget, startSimplifiedAgentSession } from '../simplified-new-session-model'
import type { SimplifiedAgent } from '../use-simplified-agents'

import { formatCollapsedRollupSpoken, PortalCollapsedRollup } from './portal-collapsed-rollup'
import { useCollapsedLiveSummary } from './portal-live-mark'
import { portalProjectDropProps } from './portal-project-drop'
import { buildProjectWorktreeTags, type PortalWorktreeTags } from './portal-project-worktree-tags'
import { usePortalProjectsCopy } from './portal-projects-copy'
import { agentsOnMachine, backendProfileOf, isSharedProject, ShareAgentsDialog } from './portal-share-agents'

/** Custom MIME type keeps project reorders from claiming agent, machine, or session drags. */
const PROJECT_DRAG_TYPE = 'application/x-hermes-portal-project'

/** The drop affordance, painted with the sidebar's own focus ring token. */
const DROP_TARGET = [
  'data-[drop-hover=true]:outline-2',
  'data-[drop-hover=true]:-outline-offset-2',
  'data-[drop-hover=true]:outline-sidebar-ring'
].join(' ')

/** The dragged row's dimmed state, so the source reads as lifted. */
const DRAGGING = 'opacity-60'

const DEFAULT_PROJECT_ICON = 'folder'

/** Draws one open project's chats. A search or filter (`searching`) lists every match. */
export type RenderProjectChats = (
  sessions: SessionInfo[],
  worktreeTags: PortalWorktreeTags | undefined,
  fold: { hasMore: boolean; loadingMore: boolean; onLoadOlder: () => void; projectId: string; searching: boolean }
) => ReactNode

interface ProjectRowProps {
  agent: SimplifiedAgent
  allAgentSessionIds: readonly string[]
  count: number
  failed: boolean
  gatewayOpen: boolean
  hydrated: boolean
  loading: boolean
  /** Sorted filed session ids for local-only projects so an open project fetches newly filed older chats. */
  localFiledKey?: string
  owner: AgentSidebarOwner
  project: PortalProject
  /** Every agent the Desktop knows, for same-machine share controls. */
  roster: readonly SimplifiedAgent[]
  searching: boolean
  sessions: SessionInfo[]
  worktreeTags?: PortalWorktreeTags
  open: boolean
  onToggleOpen: () => void
  /** Create the project's New chat as its own tab when main already holds a chat (classic's
   *  rule); a ⌘/⌃-click always stacks (HADESK-437). */
  onNewSessionSplit?: NewSessionSplitHandler
  renderChats: RenderProjectChats
  /** Reorder state/handlers; absent for a lone project and while the row renames. */
  dragging?: boolean
  dropHover?: boolean
  hasMore?: boolean
  loadingMore?: boolean
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onLoadOlder?: () => void
  onDragEnd?: (event: DragEvent<HTMLDivElement>) => void
  onDragLeave?: (event: DragEvent<HTMLDivElement>) => void
  onDragOver?: (event: DragEvent<HTMLDivElement>) => void
  onDragStart?: (event: DragEvent<HTMLDivElement>) => void
  onDrop?: (event: DragEvent<HTMLDivElement>) => void
  onMove?: (delta: -1 | 1) => void
}

interface PortalProjectMenuProps {
  moveDownDisabled: boolean
  moveUpDisabled: boolean
  onAttachFolder: () => void
  onCloseAutoFocus?: (event: Event) => void
  onCopyPath: () => void
  onMove?: (delta: -1 | 1) => void
  onRequestDelete: () => void
  onRequestRename: () => void
  onShare: () => void
  shareable: boolean
  onStartChat: (event?: { ctrlKey?: boolean; metaKey?: boolean }) => void
  owner: AgentSidebarOwner
  project: PortalProject
}

/** Shared project actions for both the ⋯ dropdown and the row's right-click menu. */
function PortalProjectMenuItems({
  kit,
  moveDownDisabled,
  moveUpDisabled,
  onAttachFolder,
  onCopyPath,
  onMove,
  onRequestDelete,
  onRequestRename,
  onShare,
  shareable,
  onStartChat,
  owner,
  project
}: PortalProjectMenuProps & { kit: MenuKit }) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const copy = usePortalProjectsCopy()
  const activeProjectId = useStore($activeProjectId)

  return (
    <>
      <kit.Item onSelect={() => onStartChat()}>
        <Plus aria-hidden className="size-3.5" />
        {copy.newChat}
      </kit.Item>
      <kit.Separator />
      {project.path ? (
        <>
          {/* A browser tab has no file manager: its folders are on the gateway serving it. */}
          {hostHas('nativeHostFiles') && (
            <kit.Item onSelect={() => void revealPath(project.path ?? null)}>
              <Codicon aria-hidden name="folder-opened" size="0.875rem" />
              {p.reveal}
            </kit.Item>
          )}
          <kit.Item onSelect={() => void onCopyPath()}>
            <Codicon aria-hidden name="copy" size="0.875rem" />
            {p.copyPath}
          </kit.Item>
        </>
      ) : null}
      <kit.Item onSelect={() => void onAttachFolder()}>
        <Codicon aria-hidden name="new-folder" size="0.875rem" />
        {project.path ? copy.addFolder : copy.attachFolder}
      </kit.Item>
      <kit.Sub>
        <kit.SubTrigger>
          <Codicon aria-hidden name="symbol-color" size="0.875rem" />
          {p.menuAppearance}
        </kit.SubTrigger>
        <kit.SubContent className="w-48 p-2.5">
          <ProjectAppearancePicker
            color={project.color ?? null}
            defaultIcon={{ label: p.defaultIcon, name: DEFAULT_PROJECT_ICON }}
            icon={project.icon ?? null}
            noColorLabel={p.noColor}
            onColor={color => setPortalProjectAppearanceSynced(owner, project, { color })}
            onIcon={icon => setPortalProjectAppearanceSynced(owner, project, { icon })}
          />
        </kit.SubContent>
      </kit.Sub>
      <kit.Separator />
      <kit.Item onSelect={onRequestRename}>
        <Pencil aria-hidden className="size-3.5" />
        {p.menuRename}
      </kit.Item>
      {shareable ? (
        <kit.Item onSelect={onShare}>
          <Codicon aria-hidden name="organization" size="0.875rem" />
          {p.shareAgents}
        </kit.Item>
      ) : null}
      {project.backend ? (
        activeProjectId === project.id ? (
          <kit.Item onSelect={() => void setActiveProject(null)}>
            <Codicon aria-hidden name="circle-slash" size="0.875rem" />
            {p.menuClearActive}
          </kit.Item>
        ) : (
          <kit.Item onSelect={() => void setActiveProject(project.id)}>
            <Codicon aria-hidden name="target" size="0.875rem" />
            {p.menuSetActive}
          </kit.Item>
        )
      ) : null}
      {onMove && (
        <>
          <kit.Separator />
          <kit.Item disabled={moveUpDisabled} onSelect={() => onMove(-1)}>
            {t.sidebar.gatewayGroups.moveUp}
          </kit.Item>
          <kit.Item disabled={moveDownDisabled} onSelect={() => onMove(1)}>
            {t.sidebar.gatewayGroups.moveDown}
          </kit.Item>
        </>
      )}
      <kit.Separator />
      <kit.Item className="text-destructive focus:text-destructive" onSelect={onRequestDelete} variant="destructive">
        <Trash2 aria-hidden className="size-3.5" />
        {copy.deleteProject}
      </kit.Item>
    </>
  )
}

/** The project row's ⋯ menu. Kept out of `PortalProjectRow` so the row stays a
 *  thin composition of header, actions, and chats. */
function PortalProjectMenu(props: PortalProjectMenuProps) {
  const copy = usePortalProjectsCopy()

  return (
    <ActionsMenu
      align="end"
      ariaLabel={copy.projectActions(props.project.name)}
      items={kit => <PortalProjectMenuItems {...props} kit={kit} />}
      onCloseAutoFocus={props.onCloseAutoFocus}
      sideOffset={4}
    >
      <Button
        aria-label={copy.projectActions(props.project.name)}
        className="portal-project-action-btn portal-project-menu-trigger"
        onClick={event => event.stopPropagation()}
        size="icon-xs"
        variant="ghost"
      >
        <MoreVertical aria-hidden />
      </Button>
    </ActionsMenu>
  )
}

interface ProjectRowHeaderProps {
  checkTruncation: (node: HTMLSpanElement | null) => void
  collapsedLive: ReturnType<typeof useCollapsedLiveSummary>
  count: number
  draft: string
  onCancelRename: () => void
  onCommitRename: () => void
  onDraftChange: (value: string) => void
  onToggle: () => void
  open: boolean
  project: PortalProject
  renameLabel: string
  renaming: boolean
  rowTooltip: string
  sharedLabel?: string
  truncated: boolean
}

/** Keyed by folder and owner so a stale probe cannot reveal another row's action. */
function ProjectWorktreeButton({
  foreign,
  repoPath,
  sessionOwner
}: {
  foreign: boolean
  repoPath: string
  sessionOwner: AgentProfileRoute
}) {
  const { t } = useI18n()
  const [isRepo, setIsRepo] = useState(false)
  const { connectionId, profile, targetProfile } = sessionOwner
  useEffect(() => {
    let current = true
    const owner = foreign ? { connectionId, profile: targetProfile ?? profile } : undefined
    void isGitRepoPath(repoPath, owner).then(valid => {
      if (current) {
        setIsRepo(valid)
      }
    })
    return () => {
      current = false
    }
  }, [connectionId, foreign, profile, repoPath, targetProfile])

  if (!isRepo) {
    return null
  }

  const label = t.sidebar.projects.newWorktreeTitle
  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="portal-project-action-btn portal-project-worktree"
        onClick={event => {
          event.stopPropagation()
          const owner = foreign ? { connectionId, profile: targetProfile ?? profile } : undefined
          void openWorktreeDialog({ owner, repoPath, sessionOwner })
        }}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <GitBranch aria-hidden />
      </Button>
    </Tip>
  )
}

/** New worktree on a project's row: the new chat goes to the row's agent, Git runs on the machine holding the folder. */
function ProjectWorktreeAction({
  agent,
  owner,
  ownerReady,
  repoPath
}: {
  agent: SimplifiedAgent
  owner: AgentSidebarOwner
  ownerReady: boolean
  repoPath: string
}) {
  const here = activeGatewayConnectionId() ?? 'local'

  const sessionOwner: AgentProfileRoute = {
    connectionId: owner.connectionId ?? here,
    profile: agent.profile,
    ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
  }

  const foreign = sessionOwner.connectionId !== here

  if (foreign && !ownerReady) {
    return null
  }

  return (
    <ProjectWorktreeButton
      foreign={foreign}
      key={JSON.stringify([repoPath, here, sessionOwner])}
      repoPath={repoPath}
      sessionOwner={sessionOwner}
    />
  )
}

/** The project's name row: an inline rename field or the disclosure button. */
function ProjectRowHeader({
  checkTruncation,
  collapsedLive,
  count,
  draft,
  onCancelRename,
  onCommitRename,
  onDraftChange,
  onToggle,
  open,
  project,
  renameLabel,
  renaming,
  rowTooltip,
  sharedLabel,
  truncated
}: ProjectRowHeaderProps) {
  const { t } = useI18n()
  const cancelMenuFocusRestoreRef = useRef<(() => void) | null>(null)
  const iconName = drawableProjectIcon(project.icon) ?? DEFAULT_PROJECT_ICON
  const iconStyle = project.color ? { color: project.color } : undefined
  const rollupSpoken = formatCollapsedRollupSpoken(collapsedLive.summary, t.sidebar.row)
  const labelSpan = (
    <span className="portal-project-name" onMouseEnter={event => checkTruncation(event.currentTarget)}>
      {project.name}
    </span>
  )

  useEffect(
    () => () => {
      cancelMenuFocusRestoreRef.current?.()
      cancelMenuFocusRestoreRef.current = null
    },
    [renaming]
  )

  if (renaming) {
    return (
      <div className="portal-project-row is-renaming">
        <Codicon aria-hidden className="portal-project-icon" name={iconName} size="0.875rem" style={iconStyle} />
        <input
          aria-label={renameLabel}
          autoFocus
          className="portal-project-rename-input"
          maxLength={PORTAL_PROJECT_NAME_MAX}
          onBlur={event => {
            const input = event.currentTarget
            const openMenu = $contextMenu.get()

            if (openMenu?.kind === 'dom' && openMenu.target.editable === input) {
              cancelMenuFocusRestoreRef.current?.()
              let frame: number | null = null

              const unsubscribe = $contextMenu.listen(nextMenu => {
                if (nextMenu) {
                  return
                }

                unsubscribe()
                // AppContextMenu prevents Radix auto-focus on close, so return keyboard
                // focus once its focus trap finishes unmounting (matching its edit-verb handoff).
                frame = window.requestAnimationFrame(() => {
                  frame = null

                  if (input.isConnected && input.ownerDocument.activeElement !== input) {
                    input.focus()
                  }
                })
              })

              cancelMenuFocusRestoreRef.current = () => {
                unsubscribe()

                if (frame !== null) {
                  window.cancelAnimationFrame(frame)
                  frame = null
                }
              }

              return
            }

            onCommitRename()
          }}
          onChange={event => onDraftChange(event.target.value)}
          onKeyDown={event => {
            if (isSubmitEnter(event)) {
              event.preventDefault()
              onCommitRename()
            } else if (event.key === 'Escape') {
              event.preventDefault()
              onCancelRename()
            }
          }}
          type="text"
          value={draft}
        />
      </div>
    )
  }

  return (
    <button
      aria-expanded={open}
      aria-label={rollupSpoken ? `${project.name}, ${rollupSpoken}` : undefined}
      className="portal-project-row"
      data-slot="portal-project-row"
      data-working={collapsedLive.workingAttr}
      onClick={onToggle}
      onFocus={event => checkTruncation(event.currentTarget.querySelector('.portal-project-name'))}
      type="button"
    >
      <Codicon aria-hidden className="portal-project-icon" name={iconName} size="0.875rem" style={iconStyle} />
      {truncated || project.path ? (
        // Above the row: beside the name it would cover the row's own New chat and menu buttons.
        <Tip label={rowTooltip} placement="row" side="top">
          {labelSpan}
        </Tip>
      ) : (
        labelSpan
      )}
      <span className="portal-project-meta">
        {sharedLabel ? (
          <Tip label={sharedLabel} placement="row" side="top">
            <span aria-label={sharedLabel} className="portal-project-shared" data-slot="portal-project-shared" role="img">
              <Codicon aria-hidden name="organization" size="0.75rem" />
              <span aria-hidden>{project.agents?.length}</span>
            </span>
          </Tip>
        ) : null}
        <PortalCollapsedRollup
          align="end"
          className="portal-collapsed-rollup--project"
          slotKey={`project:${project.id}`}
          summary={collapsedLive.summary}
        />
        <span className="portal-project-count">{count}</span>
      </span>
      <ChevronRight aria-hidden className="portal-project-chevron" />
    </button>
  )
}

interface ProjectChatsProps {
  hasDraftHere: boolean
  hasMore?: boolean
  loading: boolean
  loadingLabel: string
  loadingMore?: boolean
  loadOlderLabel: string
  newChatLabel: string
  onLoadOlder?: () => void
  onStartChat: (event?: { ctrlKey?: boolean; metaKey?: boolean }) => void
  open: boolean
  projectId: string
  renderChats: RenderProjectChats
  searching: boolean
  sessions: SessionInfo[]
  worktreeTags?: PortalWorktreeTags
}

/** The expanded project's chats, or its loading/empty states. */
function ProjectChats({
  hasDraftHere,
  hasMore = false,
  loading,
  loadingLabel,
  loadingMore = false,
  loadOlderLabel,
  newChatLabel,
  onLoadOlder,
  onStartChat,
  open,
  projectId,
  renderChats,
  searching,
  sessions,
  worktreeTags
}: ProjectChatsProps) {
  if (!open) {
    return null
  }

  // The armed draft's own row already renders here once its folder files it into
  // this project; the placeholder only stands in until then.
  const showDraftPlaceholder = hasDraftHere && !sessions.some(session => session.provisional)

  return (
    <div className="portal-project-chats">
      {showDraftPlaceholder && (
        <div className="portal-session-item">
          <div
            aria-current="page"
            className="portal-session-row"
            data-slot="portal-project-draft-chat"
            onClick={() => requestComposerFocus()}
          >
            <span aria-hidden className="portal-row-mark" data-slot="session-status" data-state="idle">
              <span>
                <span />
              </span>
            </span>
            <span className="truncate">{newChatLabel}</span>
          </div>
        </div>
      )}
      {sessions.length > 0 ? (
        <>
          {renderChats(sessions, worktreeTags, {
            hasMore,
            loadingMore,
            onLoadOlder: () => onLoadOlder?.(),
            projectId,
            searching
          })}
          {searching && hasMore && onLoadOlder && (
            <button
              className="portal-session-more w-full justify-start"
              data-slot="portal-project-load-older"
              disabled={loadingMore}
              onClick={onLoadOlder}
              type="button"
            >
              {loadingMore ? loadingLabel : loadOlderLabel}
            </button>
          )}
        </>
      ) : loading && !hasDraftHere ? (
        <div className="portal-project-loading" data-slot="portal-project-loading">
          {loadingLabel}
        </div>
      ) : hasMore && onLoadOlder ? (
        <button
          className="portal-session-more w-full justify-start"
          data-slot="portal-project-load-older"
          disabled={loadingMore}
          onClick={onLoadOlder}
          type="button"
        >
          {loadingMore ? loadingLabel : loadOlderLabel}
        </button>
      ) : !hasDraftHere ? (
        <button className="portal-project-empty-new" onClick={onStartChat} type="button">
          <Plus aria-hidden className="size-3.5" />
          <span>{newChatLabel}</span>
        </button>
      ) : null}
    </div>
  )
}

function PortalProjectRow({
  agent,
  allAgentSessionIds,
  count,
  failed,
  gatewayOpen,
  hasMore = false,
  hydrated,
  loading,
  loadingMore = false,
  localFiledKey = '',
  open,
  onToggleOpen,
  owner,
  project,
  renderChats,
  roster,
  searching,
  sessions,
  worktreeTags,
  onNewSessionSplit,
  dragging = false,
  dropHover = false,
  moveDownDisabled = false,
  moveUpDisabled = false,
  onDragEnd,
  onDragLeave,
  onDragOver,
  onDragStart,
  onDrop,
  onLoadOlder,
  onMove
}: ProjectRowProps) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const copy = usePortalProjectsCopy()
  const hasDraftHere = useStoreSelector($pendingPortalProjectForNewChat, pending => pending?.projectId === project.id)
  const collapsedLive = useCollapsedLiveSummary(open, sessions)
  const [truncated, setTruncated] = useState(false)
  const [renaming, setRenaming] = useState(false)
  const [draft, setDraft] = useState(project.name)
  const [shareOpen, setShareOpen] = useState(false)
  const [sharedDeleteOpen, setSharedDeleteOpen] = useState(false)
  const suppressCloseFocusRef = useRef(false)

  const machineAgents = agentsOnMachine(roster.length ? roster : [agent], owner.connectionId)
  const shareable = Boolean(project.backend) && Array.isArray(project.agents) && machineAgents.length >= 2
  const sharedAgentNames = (project.agents ?? []).map(
    name =>
      machineAgents.find(candidate => backendProfileOf(candidate).toLowerCase() === name.toLowerCase())?.label ?? name
  )
  const sharedLabel = isSharedProject(project) ? p.sharedWith(sharedAgentNames.join(', ')) : undefined

  const checkTruncation = (node: HTMLSpanElement | null) => {
    if (node) {
      setTruncated(node.scrollWidth > node.clientWidth + 1)
    }
  }

  useEffect(() => {
    if (!open || !project.backend || searching || !gatewayOpen || hydrated || loading || failed) {
      return
    }

    void fetchPortalProjectSessions(owner, project.id)
  }, [failed, gatewayOpen, hydrated, loading, open, owner, project.backend, project.id, searching])

  // A remote owner still refreshing after its connect would answer lookups unreliably; wait for it.
  const ownerConnecting = useStoreSelector($hydratingSecondaryConnections, ids =>
    Boolean(owner.connectionId && ids.has(owner.connectionId))
  )

  // The row's actions show on hover or focus: only then is its folder worth a Git probe.
  const [engaged, setEngaged] = useState(false)
  useEffect(() => {
    if (open && !project.backend && !searching && gatewayOpen && !ownerConnecting) {
      void fetchLocalPortalProjectSessions(owner, project.id)
    }
  }, [gatewayOpen, localFiledKey, open, owner, ownerConnecting, project.backend, project.id, searching])

  const startChatInProject = (event?: { ctrlKey?: boolean; metaKey?: boolean }) => {
    armPortalProjectNewChat(owner, project.id, allAgentSessionIds, $selectedStoredSessionId.get(), {
      backend: Boolean(project.backend)
    })

    // Classic's rule: once main holds a chat, a project's New chat stacks a fresh tab instead of
    // replacing it; ⌘/⌃-click always stacks (HADESK-437). The tab create claims the armed project
    // so the chat still lands in this project.
    if (newChatOpensNewTab(event) && onNewSessionSplit) {
      onNewSessionSplit('center', {
        ...(project.path ? { cwd: project.path } : {}),
        ...newSessionSplitTarget(agent),
        claimPendingProject: true
      })
    } else if (project.path) {
      noteUserSessionOpen()
      requestStartWorkSession(project.path, undefined, {
        owner: {
          connectionId: owner.connectionId ?? activeGatewayConnectionId() ?? 'local',
          profile: agent.profile,
          ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
        }
      })
    } else {
      startSimplifiedAgentSession(agent, { preservePendingProject: true })
    }

    requestComposerFocus()
  }

  const attachFolder = async () => {
    try {
      const picked = await pickProjectFolder(owner)

      if (picked) {
        addPortalProjectFolderSynced(owner, project, picked)
        notify({ durationMs: 3_000, kind: 'success', message: copy.attachedFolderToast(project.name) })
      }
    } catch {
      // Picker cancelled or unavailable.
    }
  }

  const commitRename = () => {
    suppressCloseFocusRef.current = false
    const trimmed = draft.trim()

    if (trimmed && trimmed.length <= PORTAL_PROJECT_NAME_MAX && trimmed !== project.name) {
      renamePortalProjectSynced(owner, project, trimmed)
    }

    setRenaming(false)
  }

  // Git-GUI parity with classic rows: copy needs a folder, and the toast repeats it.
  const copyProjectPath = async () => {
    if (!project.path) {
      return
    }

    await copyPath(project.path)
    notify({ durationMs: 2_000, kind: 'success', message: project.path, title: t.common.copied })
  }

  const confirmDelete = async () => {
    deletePortalProjectSynced(owner, project)
    notify({ durationMs: 3_000, kind: 'info', message: copy.deletedToast(project.name) })
  }

  // One shell-level confirm host keeps the question alive across the narrow
  // breakpoint, where this row (and its sidebar) unmounts. A shared project
  // instead opens a two-action dialog so it is never deleted for everyone by reflex.
  const requestDelete = () => {
    if (isSharedProject(project)) {
      setSharedDeleteOpen(true)

      return
    }

    void confirm({
      confirmLabel: p.menuDelete,
      description: p.deleteConfirm,
      destructive: true,
      onConfirm: confirmDelete,
      title: copy.deleteConfirmTitle(project.name)
    })
  }

  const removeFromThisAgent = () => {
    if (removePortalProjectAgentSynced(owner, project)) {
      setSharedDeleteOpen(false)
    }
  }

  const requestRename = () => {
    suppressCloseFocusRef.current = true
    setDraft(project.name)
    setRenaming(true)
  }
  const cancelRename = () => {
    suppressCloseFocusRef.current = false
    setDraft(project.name)
    setRenaming(false)
  }
  const onMenuCloseAutoFocus = (event: Event) => {
    if (suppressCloseFocusRef.current) {
      suppressCloseFocusRef.current = false
      event.preventDefault()
    }
  }
  const dragHandlers = renaming ? {} : { onDragEnd, onDragLeave, onDragOver, onDragStart, onDrop }
  const rowTooltip = project.path ? `${project.name} — ${project.path}` : project.name
  const menuProps: PortalProjectMenuProps = {
    moveDownDisabled,
    moveUpDisabled,
    onAttachFolder: attachFolder,
    onCloseAutoFocus: onMenuCloseAutoFocus,
    onCopyPath: copyProjectPath,
    onMove,
    onRequestDelete: requestDelete,
    onRequestRename: requestRename,
    onShare: () => setShareOpen(true),
    onStartChat: startChatInProject,
    owner,
    project,
    shareable
  }

  return (
    <div
      className="portal-project-group"
      data-open={open || undefined}
      data-slot="portal-project-group"
      {...portalProjectDropProps(agentSidebarKey(owner), project.id)}
    >
      <ActionsContextMenu
        ariaLabel={copy.projectActions(project.name)}
        disabled={renaming}
        items={kit => <PortalProjectMenuItems {...menuProps} kit={kit} />}
        onCloseAutoFocus={onMenuCloseAutoFocus}
      >
        <div
          className={cn('portal-project-item', DROP_TARGET, dragging && DRAGGING)}
          data-dragging={dragging ? 'true' : undefined}
          data-drop-hover={dropHover ? 'true' : undefined}
          data-slot="portal-project-item"
          draggable={Boolean(onDragStart) && !renaming}
          onContextMenu={renaming ? undefined : event => event.stopPropagation()}
          onFocus={() => setEngaged(true)}
          onPointerEnter={() => setEngaged(true)}
          {...dragHandlers}
        >
          <ProjectRowHeader
            checkTruncation={checkTruncation}
            collapsedLive={collapsedLive}
            count={count}
            draft={draft}
            onCancelRename={cancelRename}
            onCommitRename={commitRename}
            onDraftChange={setDraft}
            onToggle={onToggleOpen}
            open={open}
            project={project}
            renameLabel={copy.renameLabel(project.name)}
            renaming={renaming}
            rowTooltip={rowTooltip}
            sharedLabel={sharedLabel}
            truncated={truncated}
          />

          {!renaming && (
            <div className="portal-project-actions">
              <Tip label={copy.newChatIn(project.name)}>
                <Button
                  aria-label={copy.newChatIn(project.name)}
                  className="portal-project-action-btn portal-project-new"
                  onClick={event => {
                    event.stopPropagation()
                    startChatInProject(event)
                  }}
                  size="icon-xs"
                  variant="ghost"
                >
                  <Plus aria-hidden />
                </Button>
              </Tip>
              {engaged && project.path && (
                <ProjectWorktreeAction
                  agent={agent}
                  owner={owner}
                  ownerReady={gatewayOpen && !ownerConnecting}
                  repoPath={project.path}
                />
              )}
              <PortalProjectMenu {...menuProps} />
            </div>
          )}
        </div>
      </ActionsContextMenu>

      <ProjectChats
        hasDraftHere={hasDraftHere}
        hasMore={hasMore}
        loading={loading}
        loadingLabel={t.common.loading}
        loadingMore={loadingMore}
        loadOlderLabel={t.sidebar.loadOlder}
        newChatLabel={copy.newChat}
        onLoadOlder={onLoadOlder}
        onStartChat={startChatInProject}
        open={open}
        projectId={project.id}
        renderChats={renderChats}
        searching={searching}
        sessions={sessions}
        worktreeTags={worktreeTags}
      />

      <ShareAgentsDialog
        agents={machineAgents}
        hint={p.shareAgentsHint}
        onClose={() => setShareOpen(false)}
        onSave={nextAgents => {
          setPortalProjectAgentsSynced(owner, project, nextAgents)
          setShareOpen(false)
        }}
        open={shareOpen}
        selected={Array.from(new Set([owner.profile, ...(project.agents ?? [])].map(name => name.trim())))}
        title={p.shareAgentsTitle(project.name)}
      />

      <Dialog onOpenChange={next => !next && setSharedDeleteOpen(false)} open={sharedDeleteOpen}>
        <DialogContent className="sm:max-w-md" data-slot="portal-shared-delete-dialog">
          <DialogHeader>
            <DialogTitle>{p.deleteSharedTitle(project.name)}</DialogTitle>
            <DialogDescription>{p.deleteSharedBody}</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button onClick={() => setSharedDeleteOpen(false)} type="button" variant="outline">
              {t.common.cancel}
            </Button>
            <Button onClick={removeFromThisAgent} type="button" variant="outline">
              <Codicon aria-hidden name="debug-disconnect" size="0.875rem" />
              {p.removeFromAgent(agent.label)}
            </Button>
            <Button
              onClick={() => {
                setSharedDeleteOpen(false)
                void confirmDelete()
              }}
              type="button"
              variant="destructive"
            >
              <Trash2 aria-hidden className="size-3.5" />
              {p.deleteForAllAgents}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}

export interface PortalAgentProjectsProps {
  agent: SimplifiedAgent
  /** Every agent the Desktop knows, for same-machine share controls. */
  agentRoster?: readonly SimplifiedAgent[]
  allAgentSessionIds: readonly string[]
  gatewayOpen: boolean
  onLoadOlderProject?: (projectId: string) => void
  /** Create a new chat as its own tab (classic's occupied-"+" rule; ⌘/⌃ always). */
  onNewSessionSplit?: NewSessionSplitHandler
  owner: AgentSidebarOwner
  projects: readonly PortalProject[]
  projectCounts?: ReadonlyMap<string, number>
  projectFailed?: ReadonlyMap<string, boolean>
  projectHasMore?: ReadonlyMap<string, boolean>
  projectHydrated?: ReadonlyMap<string, boolean>
  projectLoading?: ReadonlyMap<string, boolean>
  projectLoadingMore?: ReadonlyMap<string, boolean>
  sessionsByProject: ReadonlyMap<string, SessionInfo[]>
  searching: boolean
  renderChats: RenderProjectChats
}

/** A search or status filter opens every matching project; a click on one still collapses (and
 *  reopens) it for that view without touching its saved expand state (HADESK-792). */
function useResultsViewCollapse(active: boolean) {
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(() => new Set())

  useEffect(() => {
    if (!active) {
      setCollapsed(new Set())
    }
  }, [active])

  return {
    isOpen: (id: string) => !collapsed.has(id),
    toggle: (id: string) =>
      setCollapsed(current => {
        const next = new Set(current)

        if (!next.delete(id)) {
          next.add(id)
        }

        return next
      })
  }
}

/** Projects nested inside an expanded agent block, above its loose chats (Figma 1701:9935). */
export function PortalAgentProjects({
  agent,
  agentRoster,
  allAgentSessionIds,
  gatewayOpen,
  onLoadOlderProject,
  onNewSessionSplit,
  owner,
  projectCounts,
  projectFailed,
  projectHasMore,
  projectHydrated,
  projectLoading,
  projectLoadingMore,
  projects,
  renderChats,
  searching,
  sessionsByProject
}: PortalAgentProjectsProps) {
  // These stores hold every agent's entry, and each agent's answer writes its own: read only ours.
  const ownerKey = agentSidebarKey(owner)
  const expanded = useStore($portalProjectExpanded)
  const projectOrder = useStoreSelector($portalProjectOrderByAgent, orders => orders[ownerKey])
  const entry = useStoreSelector($portalAgentProjects, all => agentPortalProjectsFor(all, owner))
  const backendSupported = useStoreSelector($portalProjectBackendSupport, support =>
    ownerSupportsProjectMembership(owner, undefined, support)
  )
  const importDismissed = useStoreSelector($portalProjectImportDismissed, dismissed => Boolean(dismissed[ownerKey]))
  const isImporting = useStoreSelector($portalProjectImporting, importing => Boolean(importing[ownerKey]))
  const showsAdvancedChrome = useStore($showsAdvancedChrome)
  const projectTrees = useStoreSelector($portalProjectTrees, trees => trees[ownerKey])
  const ownerProjectTree = Object.values(projectTrees ?? {}).map(snapshot => snapshot.node)
  const copy = usePortalProjectsCopy()
  const resultsView = useResultsViewCollapse(searching)
  const [dragProject, setDragProject] = useState<null | string>(null)
  const [dropTarget, setDropTarget] = useState<null | string>(null)
  const ordered = sortPortalProjects(activePortalProjects(projects), projectOrder)
  const keys = ordered.map(project => project.id)
  const reorderable = keys.length > 1
  const legacyCandidates = legacyPortalProjectImportCandidates(entry, backendSupported)
  const showImportBanner = !searching && legacyCandidates.length > 0 && !importDismissed
  const worktreeTagsByProject = new Map<string, PortalWorktreeTags>()

  for (const project of ordered) {
    const tags = buildProjectWorktreeTags({
      advanced: showsAdvancedChrome,
      project,
      sessions: sessionsByProject.get(project.id) ?? [],
      tree: ownerProjectTree
    })

    if (tags.size > 0) {
      worktreeTagsByProject.set(project.id, tags)
    }
  }

  if (ordered.length === 0 && !showImportBanner) {
    return null
  }

  const clearDrag = () => {
    setDragProject(null)
    setDropTarget(null)
  }

  const orderFor = (projectId: string, index: number) => {
    const isDragging = dragProject === projectId

    return {
      dragging: isDragging,
      dropHover: dropTarget === projectId && !isDragging,
      moveDownDisabled: index >= keys.length - 1,
      moveUpDisabled: index <= 0,
      onDragEnd: (event: DragEvent<HTMLDivElement>) => {
        event.stopPropagation()
        clearDrag()
      },
      onDragLeave: (event: DragEvent<HTMLDivElement>) => {
        event.stopPropagation()

        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setDropTarget(current => (current === projectId ? null : current))
        }
      },
      onDragOver: (event: DragEvent<HTMLDivElement>) => {
        if (!event.dataTransfer.types.includes(PROJECT_DRAG_TYPE) || isDragging) {
          return
        }

        event.preventDefault()
        event.stopPropagation()
        setDropTarget(projectId)
      },
      onDragStart: (event: DragEvent<HTMLDivElement>) => {
        const target = event.target as HTMLElement

        // The row's verbs and its chats are not drag handles.
        if (target.closest('.portal-project-actions, .portal-project-chats')) {
          event.preventDefault()

          return
        }

        event.stopPropagation()
        event.dataTransfer.effectAllowed = 'move'
        event.dataTransfer.setData(PROJECT_DRAG_TYPE, projectId)
        setDragProject(projectId)
      },
      onDrop: (event: DragEvent<HTMLDivElement>) => {
        if (!event.dataTransfer.types.includes(PROJECT_DRAG_TYPE) || !dragProject) {
          return
        }

        event.preventDefault()
        event.stopPropagation()

        const next = reorderProjectList(ownerKey, keys, dragProject, projectId)

        if (next !== keys) {
          persistProjectOrder(ownerKey, keys, next)
        }

        clearDrag()
      },
      onMove: reorderable
        ? (delta: -1 | 1) => {
            const next = moveProjectOrder(ownerKey, keys, projectId, delta)

            if (next !== keys) {
              persistProjectOrder(ownerKey, keys, next)
            }
          }
        : undefined
    }
  }

  return (
    <div className="portal-agent-projects" data-slot="portal-agent-projects">
      {showImportBanner && (
        <div className="portal-project-import-banner" data-slot="portal-project-import-banner" role="region">
          <span className="portal-project-import-text">{copy.importPrompt(legacyCandidates.length)}</span>
          <div className="portal-project-import-actions">
            <Button
              disabled={isImporting}
              onClick={() => void importLegacyPortalProjectMemberships(owner)}
              size="xs"
              variant="secondary"
            >
              {isImporting ? copy.importSyncing : copy.importSync}
            </Button>
            <Button disabled={isImporting} onClick={() => dismissPortalProjectImport(owner)} size="xs" variant="ghost">
              {copy.importDismiss}
            </Button>
          </div>
        </div>
      )}
      {ordered.map((project, index) => {
        const chats = sessionsByProject.get(project.id) ?? []
        const count = projectCounts?.get(project.id) ?? chats.length
        const hasMore = projectHasMore?.get(project.id) ?? false

        if (searching && chats.length === 0 && !hasMore) {
          return null
        }

        const open = searching ? resultsView.isOpen(project.id) : (expanded[project.id] ?? false)
        const order = orderFor(project.id, index)
        const localFiledKey = project.backend
          ? ''
          : Object.entries(entry.sessionProject)
              .filter(([, pid]) => pid === project.id)
              .map(([sid]) => sid)
              .sort()
              .join('\0')

        return (
          <PortalProjectRow
            agent={agent}
            allAgentSessionIds={allAgentSessionIds}
            count={count}
            dragging={order.dragging}
            dropHover={order.dropHover}
            failed={projectFailed?.get(project.id) ?? false}
            gatewayOpen={gatewayOpen}
            hasMore={hasMore}
            hydrated={projectHydrated?.get(project.id) ?? !project.backend}
            key={project.id}
            loading={projectLoading?.get(project.id) ?? false}
            loadingMore={projectLoadingMore?.get(project.id) ?? false}
            localFiledKey={localFiledKey}
            moveDownDisabled={order.moveDownDisabled}
            moveUpDisabled={order.moveUpDisabled}
            onDragEnd={reorderable ? order.onDragEnd : undefined}
            onDragLeave={reorderable ? order.onDragLeave : undefined}
            onDragOver={reorderable ? order.onDragOver : undefined}
            onDragStart={reorderable ? order.onDragStart : undefined}
            onDrop={reorderable ? order.onDrop : undefined}
            onLoadOlder={() => {
              if (onLoadOlderProject) {
                onLoadOlderProject(project.id)
              } else {
                void loadMorePortalProjectSessions(owner, project.id)
              }
            }}
            onMove={order.onMove}
            onNewSessionSplit={onNewSessionSplit}
            onToggleOpen={() => {
              if (searching) {
                resultsView.toggle(project.id)

                return
              }

              setPortalProjectExpanded(project.id, !open)

              // Opening a folder again is the user's retry of a load that failed.
              if (!open && project.backend && projectFailed?.get(project.id)) {
                void fetchPortalProjectSessions(owner, project.id, { force: true })
              }
            }}
            open={open}
            owner={owner}
            project={project}
            renderChats={renderChats}
            roster={agentRoster ?? [agent]}
            searching={searching}
            sessions={chats}
            worktreeTags={worktreeTagsByProject.get(project.id)}
          />
        )
      })}
    </div>
  )
}
