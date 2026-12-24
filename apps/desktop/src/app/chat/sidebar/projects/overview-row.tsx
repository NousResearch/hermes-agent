import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useMemo, useRef, useState } from 'react'

import { type NewSessionSplitHandler, startNewSessionDrag } from '@/app/chat/new-session-drag'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $sidebarShowAllSessions } from '@/store/layout'
import type { AgentProfileRoute } from '@/store/profile'
import { fetchProjectSessions, projectProfile } from '@/store/projects'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  removedFromProjectSnapshot,
  type SessionTombstoneGenerationSnapshot
} from '@/store/session-removal'

import {
  SIDEBAR_LEAD_ICON_SIZE,
  SidebarGroupRow,
  SidebarRowBody,
  SidebarRowGrab,
  SidebarRowLabel,
  SidebarRowLead,
  SidebarRowLeadGlyph,
  SidebarRowLink,
  SidebarRowNest,
  SidebarRowShell
} from '../chrome'
import { shellOwnsPress } from '../reorderable-list'

import { ownedNewSessionHandlers } from './gateway-project-rows'
import { ProjectLiveRollup } from './live-rollup'
import {
  expandedProjectSessions,
  latestProjectSessions,
  PROJECT_PREVIEW_COUNT,
  PROJECT_SESSION_PAGE,
  useRevealedRows,
  useWorkspaceNodeOpen
} from './model'
import { ProjectContextMenu, ProjectMenu } from './project-menu'
import { excludeProjectSessions, mergePagedProjectTreePage, type SidebarProjectTree } from './workspace-groups'
import { WorkspaceAddButton, WorkspaceShowMoreRow } from './workspace-header'

// A bare color dot (no icon) or an icon glyph — tinted by `color` when set, else
// the lead's default tertiary. The glyph wrapper centers + caps size either way.
// Auto-discovered repos (git lanes Desktop found by scanning disk, not rows in
// projects.db) get the `repo` glyph so a glance tells explicit projects
// (`folder-library`) apart from incidental disk/session findings.
export function projectIcon({ color, icon, isAuto, isNoProject }: SidebarProjectTree) {
  if (color && !icon) {
    return (
      <SidebarRowLeadGlyph>
        <span aria-hidden="true" className="size-1 rounded-full" style={{ backgroundColor: color }} />
      </SidebarRowLeadGlyph>
    )
  }

  return (
    <SidebarRowLeadGlyph style={color ? { color } : undefined}>
      <Codicon
        name={icon || (isNoProject ? 'home' : isAuto ? 'repo' : 'folder-library')}
        size={SIDEBAR_LEAD_ICON_SIZE}
      />
    </SidebarRowLeadGlyph>
  )
}

export function ProjectBackRow({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <SidebarRowShell>
      <SidebarRowBody
        className="group/back w-full text-(--ui-text-tertiary) opacity-40 hover:text-foreground"
        onClick={onClick}
      >
        <SidebarRowLead>
          <SidebarRowLeadGlyph>
            <Codicon name="arrow-left" size={SIDEBAR_LEAD_ICON_SIZE} />
          </SidebarRowLeadGlyph>
        </SidebarRowLead>
        <SidebarRowLabel className="text-xs underline-offset-4 group-hover/back:underline">{label}</SidebarRowLabel>
      </SidebarRowBody>
    </SidebarRowShell>
  )
}

interface ProjectOverviewRowProps {
  project: SidebarProjectTree
  onEnter?: (id: string) => void
  /** `owner` is set for a project another gateway owns: the session starts there. */
  onNewSession?: (path: null | string, owner?: AgentProfileRoute) => void
  /** Drag the project's "+" onto a chat zone: create a new session pinned to
   *  this project's cwd, placed exactly where it's dropped. */
  onNewSessionSplit?: NewSessionSplitHandler
  renderRows?: (sessions: SessionInfo[]) => React.ReactNode
  activeProjectId?: null | string
  previewSessions?: SessionInfo[]
  /** What the project tree drops (pins, filter misses, just-deleted rows) —
   *  the same predicate `previewSessions` was built with, so a "Show all"
   *  hydration can't resurrect them. */
  isSessionHidden?: (session: SessionInfo) => boolean
  /** How many of the backend's `sessionCount` that predicate hides, so
   *  "Show all N" promises only rows the view will actually render. */
  hiddenSessionCount?: number
  /** Exclude hidden or unverified backend members without changing project ownership. */
  isRollupIdExcluded?: (projectId: string, id: string) => boolean
  reorderable?: boolean
  dragging?: boolean
  dragHandleProps?: React.HTMLAttributes<HTMLElement>
  ref?: React.Ref<HTMLDivElement>
  style?: React.CSSProperties
}

function useOverviewProjectExpansion(
  project: SidebarProjectTree,
  showAllSessions: boolean,
  onEnter?: (id: string) => void
) {
  const [expansion, setExpansion] = useState<{
    tree: SidebarProjectTree
    removalSnapshot: SessionTombstoneGenerationSnapshot
  } | null>(null)
  const expanded = expansion?.tree ?? null
  const [expanding, setExpanding] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const activeCursor = expanded
    ? expanded.hasMore
      ? expanded.nextCursor
      : null
    : showAllSessions && project.hasMore
      ? project.nextCursor
      : null

  const showAll = () => {
    if (!projectProfile()) {
      onEnter?.(project.id)

      return
    }

    const removalSnapshot = captureSessionTombstoneGenerations()
    setExpanding(true)
    fetchProjectSessions(project.id, { supersedable: false })
      .then(tree => void (tree && setExpansion({ tree, removalSnapshot })))
      .catch(() => onEnter?.(project.id))
      .finally(() => setExpanding(false))
  }

  const loadOlder = () => {
    if (!activeCursor || loadingMore || !projectProfile()) {
      return
    }

    const removalSnapshot = captureSessionTombstoneGenerations()
    setLoadingMore(true)
    fetchProjectSessions(project.id, { cursor: activeCursor, supersedable: false })
      .then(nextPage => {
        if (nextPage) {
          setExpansion(current => ({
            tree: mergePagedProjectTreePage(current?.tree ?? project, nextPage),
            removalSnapshot: current?.removalSnapshot ?? removalSnapshot
          }))
        }
      })
      .catch(() => undefined)
      .finally(() => setLoadingMore(false))
  }

  return { activeCursor, expansion, expanding, loadingMore, loadOlder, showAll }
}

function OverviewLoadOlderRow({
  activeCursor,
  expanded,
  loadingMore,
  loadingLabel,
  loadOlderLabel,
  onLoadOlder,
  pageMore
}: {
  activeCursor: null | string | undefined
  expanded: SidebarProjectTree | null
  loadingMore: boolean
  loadingLabel: string
  loadOlderLabel: string
  onLoadOlder: () => void
  pageMore: number
}) {
  if (!activeCursor || (expanded && pageMore > 0)) {
    return null
  }

  return (
    <WorkspaceShowMoreRow
      disabled={loadingMore}
      label={loadingMore ? loadingLabel : loadOlderLabel}
      onClick={onLoadOlder}
    />
  )
}

export function ProjectOverviewRow({
  project,
  onEnter,
  onNewSession: onNewSessionIn,
  onNewSessionSplit: onNewSessionSplitIn,
  renderRows,
  activeProjectId,
  previewSessions,
  isSessionHidden,
  hiddenSessionCount = 0,
  isRollupIdExcluded,
  reorderable = false,
  dragging = false,
  dragHandleProps,
  ref,
  style
}: ProjectOverviewRowProps) {
  const { t } = useI18n()
  const s = t.sidebar
  const isActive = project.id === activeProjectId
  const { onNewSession, onNewSessionSplit } = ownedNewSessionHandlers(project, onNewSessionIn, onNewSessionSplitIn)
  const [open, toggleOpen] = useWorkspaceNodeOpen(project.id)
  // The appearance popover anchors here (the full row) so it opens flush with
  // the sidebar's content edge regardless of which side the sidebar is on.
  const rowRef = useRef<HTMLDivElement>(null)
  const showAllSessions = useStore($sidebarShowAllSessions)

  // The tree payload previews only the most-recent few sessions per project
  // (kept light on purpose); "Show all" hydrates THIS project's lanes on demand
  // rather than widening every project's preview window.
  const { activeCursor, expansion, expanding, loadingMore, loadOlder, showAll } = useOverviewProjectExpansion(
    project,
    showAllSessions,
    onEnter
  )
  const expanded = expansion?.tree ?? null
  const removed = useStore($removedSessionIds)
  const limit = showAllSessions || expanded ? Infinity : PROJECT_PREVIEW_COUNT
  const fetched = (previewSessions ?? []).slice(0, limit)
  const recent = fetched.length ? fetched : latestProjectSessions(project, limit)

  // The hydrated lanes come straight from the backend, so — like the drill-in
  // (index.tsx) — they haven't been through the tree's exclusion filter yet.
  // A successful tree refresh prunes optimistic tombstones. The hydrated
  // cache still predates that archive, so retain its removal generation too.
  const visible = expansion
    ? excludeProjectSessions(
        expansion.tree,
        session =>
          Boolean(isSessionHidden?.(session)) || removedFromProjectSnapshot(session, expansion.removalSnapshot, removed)
      )
    : null

  const preview = renderRows ? (visible ? expandedProjectSessions(recent, visible) : recent) : []
  // Once hydrated, the whole project is reachable but mounts a page at a time
  // (a project can hold thousands of chats; the collapsed preview stays 3).
  const page = useRevealedRows(preview, PROJECT_SESSION_PAGE)
  const rows = expanded ? page.shown : preview
  const total = project.sessionCount - hiddenSessionCount
  const hiddenCount = total - preview.length
  const offerShowAll = !showAllSessions && !expanded && preview.length > 0 && hiddenCount > 0

  // #124808: a path-less explicit project (multi-folder, never assigned a
  // primary_path) still carries repo roots. Its trunk "+" must anchor at
  // the first repo root — passing the null wire path through would take the
  // reserved Home/detached branch downstream and silently create a global
  // session. Home itself keeps null ("no folder" is its contract).
  const newSessionPath =
    !project.isNoProject && !(project.path ?? '').trim()
      ? ((project.repos ?? []).map(repo => repo.path).find(root => (root ?? '').trim()) ?? project.path)
      : project.path

  const lead = reorderable ? (
    <SidebarRowGrab
      ariaLabel={s.projects.reorder(project.label)}
      dragging={dragging}
      dragHandleProps={dragHandleProps}
      leadClassName="overflow-visible"
    >
      {projectIcon(project)}
    </SidebarRowGrab>
  ) : (
    <SidebarRowLead>{projectIcon(project)}</SidebarRowLead>
  )

  const labelLink = (
    <SidebarRowLink
      // The glyph is aria-hidden and the tooltip only speaks on hover, so the
      // link's own name carries the auto cue — screen readers get it too.
      aria-label={
        project.isAuto
          ? `${s.projects.enter(project.label)} (${s.projects.autoDiscovered})`
          : s.projects.enter(project.label)
      }
      labelClassName={cn('hover:text-foreground hover:underline', isActive && 'text-foreground')}
      onClick={() => onEnter?.(project.id)}
    >
      {project.label}
    </SidebarRowLink>
  )

  // A collapsed project row mounts no session rows, so the only place a live
  // turn can surface is the header itself. The id set comes from the backend
  // tree's `sessionIds` (every session the project owns, not just the 3-row
  // preview), with preview/shelf rows folded in for older backends; ids the
  // view hides (pinned, filtered, just-deleted) drop out so the count never
  // promises a row the project list will not show. The overview supplies the
  // ID predicate because hidden rows may already be gone from the preview.
  const rollupIds = useMemo(() => {
    const members = new Set(project.sessionIds ?? [])
    const rowVisibility = new Map<string, boolean>()
    for (const session of [
      ...(project.previewSessions ?? []),
      ...(project.shelfSessions ?? []),
      ...(previewSessions ?? [])
    ]) {
      rowVisibility.set(session.id, rowVisibility.get(session.id) === true || !isSessionHidden?.(session))
    }

    return [...new Set([...members, ...rowVisibility.keys()])].filter(id => {
      if (members.has(id) && isRollupIdExcluded?.(project.id, id)) {
        return false
      }
      return rowVisibility.get(id) !== false
    })
  }, [
    project.id,
    project.sessionIds,
    project.previewSessions,
    project.shelfSessions,
    previewSessions,
    isSessionHidden,
    isRollupIdExcluded
  ])

  const shell = (
    <SidebarGroupRow
      actions={
        <>
          {/* Home is a bucket, not a record, so there's nothing to rename or
              delete — but it still starts sessions: a null path is the "no
              folder" chat. New session sits outermost: it's the one you reach
              for. */}
          {!project.isNoProject && <ProjectMenu anchorRef={rowRef} isActive={isActive} project={project} />}
          {onNewSession && (
            <WorkspaceAddButton
              label={s.newSessionIn(project.label)}
              onClick={() => onNewSession(newSessionPath)}
              onPointerDown={
                onNewSessionSplit
                  ? event => {
                      // Drag the "+" onto a chat zone: create the session
                      // pinned to this project's cwd, exactly where it's
                      // dropped. A sub-threshold release falls through to the
                      // onClick above (ordinary new session in main).
                      startNewSessionDrag(
                        placement => {
                          onNewSessionSplit(placement.dir, {
                            anchor: placement.anchor,
                            before: placement.before,
                            cwd: newSessionPath
                          })
                        },
                        event,
                        { cwd: newSessionPath, label: s.newSessionIn(project.label) }
                      )
                    }
                  : undefined
              }
            />
          )}
        </>
      }
      className={cn(dragging && 'cursor-grabbing bg-(--ui-sidebar-surface-background)')}
      data-glass-opaque={dragging ? '' : undefined}
      label={project.isAuto ? <Tip label={s.projects.autoDiscovered}>{labelLink}</Tip> : labelLink}
      lead={lead}
      live={<ProjectLiveRollup ids={rollupIds} open={open} />}
      // The label is grab surface too, not just the lead's grabber — the
      // pointer activator only (the full handle stays on the grabber, see
      // useSortableBindings), minus the controls that keep their own gestures.
      // A project row has no rival drag (its title navigates on CLICK), so the
      // sortable owns the press outright.
      onPointerDown={event => {
        // The project row's ⋯ menu and its confirm dialog portal out of this
        // row's React subtree — a press on either arrives with a target outside
        // the row, so gate the shell on presses that started inside it.
        if (!shellOwnsPress(event)) {
          return
        }

        if ((event.target as HTMLElement).closest('[data-reorder-handle], [data-row-actions]')) {
          return
        }

        dragHandleProps?.onPointerDown?.(event)
      }}
      ref={rowRef}
      toggle={
        preview.length > 0
          ? { ariaLabel: s.projects.toggle(project.label, !open), onToggle: toggleOpen, open }
          : undefined
      }
      totals={{ costUsd: project.totalCostUsd ?? 0, tokens: project.totalTokens ?? 0 }}
    />
  )

  return (
    // Tag each project sibling with its id so a custom skin can target one
    // project in the overview — the parallel to the entered-project wrapper's
    // `data-sessions-project` (index.tsx), which only fires once you've drilled
    // in. Here it's present on every row of the list.
    <div
      className={cn(
        dragging && 'relative z-10',
        // Painted imperatively by session-drag.ts while a dragged session
        // hovers this row — a live "drop here to move" cue, not React state
        // (it must not repaint the sidebar on every pixel of pointer travel).
        'rounded-[6px] data-[session-drop-hover=true]:outline-2 data-[session-drop-hover=true]:-outline-offset-2 data-[session-drop-hover=true]:outline-sidebar-ring'
      )}
      data-sessions-project={project.id}
      ref={ref}
      style={style}
    >
      {/* Home has no per-project actions, so it gets no right-click menu. */}
      {project.isNoProject ? (
        shell
      ) : (
        <ProjectContextMenu isActive={isActive} project={project}>
          {shell}
        </ProjectContextMenu>
      )}
      {open && preview.length > 0 && (
        <SidebarRowNest>
          {renderRows?.(rows)}
          {offerShowAll && (
            <WorkspaceShowMoreRow disabled={expanding} label={s.projects.showAllCount(total)} onClick={showAll} />
          )}
          {expanded && page.more > 0 && (
            <WorkspaceShowMoreRow label={s.showMoreIn(page.more, project.label)} onClick={page.showMore} />
          )}
          <OverviewLoadOlderRow
            activeCursor={activeCursor}
            expanded={expanded}
            loadingLabel={s.loading}
            loadingMore={loadingMore}
            loadOlderLabel={s.loadOlder}
            onLoadOlder={loadOlder}
            pageMore={page.more}
          />
        </SidebarRowNest>
      )}
    </div>
  )
}
