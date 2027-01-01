import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useMemo } from 'react'

import { type NewSessionSplitHandler, startNewSessionDrag } from '@/app/chat/new-session-drag'
import { Codicon } from '@/components/ui/codicon'
import type { HermesGitWorktree } from '@/global'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { confirm } from '@/store/confirm'
import {
  $dismissedWorktreeIds,
  $removedWorktreeIds,
  dismissWorktree,
  setWorkspaceNodeOpen,
  worktreeDismissalId
} from '@/store/layout'
import { notifyError } from '@/store/notifications'
import type { AgentProfileRoute } from '@/store/profile'
import { removeWorktreePath } from '@/store/projects'

import { SidebarRowStack } from '../chrome'

import { type NewSessionOwner, ownedNewSessionHandlers, projectOwnerRoute } from './gateway-project-rows'
import { PROJECT_SESSION_PAGE, type RowPager, useRevealedRows, useWorkspaceNodeOpen } from './model'
import { SidebarWorkspaceGroup } from './workspace-group'
import {
  computeProjectPageTail,
  mergeRepoWorktreeGroups,
  overlayRepoLanes,
  type ProjectPageTail,
  type SidebarProjectTree,
  type SidebarSessionGroup,
  type SidebarWorkspaceTree
} from './workspace-groups'
import { WorkspaceAddButton, WorkspaceHeader, WorkspaceShowMoreRow } from './workspace-header'

// The entered project's body. Main-checkout sessions render directly — no
// redundant repo/branch header (the breadcrumb already names the project). Only
// linked worktrees nest, shown by branch. Multi-folder projects keep per-repo
// headers so the folders stay distinguishable.
export function EnteredProjectContent({
  project,
  renderRows,
  onNewSession,
  onNewSessionSplit,
  repoWorktrees,
  liveSessions,
  removedSessionIds,
  paging
}: {
  project: SidebarProjectTree
  renderRows: (sessions: SessionInfo[]) => React.ReactNode
  /** `owner` is set for a project another gateway owns: the session starts there. */
  onNewSession?: (path: null | string, owner?: NewSessionOwner) => void
  onNewSessionSplit?: NewSessionSplitHandler
  repoWorktrees?: Record<string, HermesGitWorktree[]>
  liveSessions?: SessionInfo[]
  removedSessionIds?: ReadonlySet<string>
  paging?: RowPager
}) {
  const { t } = useI18n()
  const knownSnapshotIds = useMemo(() => new Set(project.sessionIds ?? []), [project.sessionIds])
  const effectiveHasMore = Boolean(paging?.cursor) || Boolean(project.hasMore)
  const pageTail = useMemo(
    () =>
      project.pageTail !== undefined
        ? project.pageTail
        : effectiveHasMore
          ? computeProjectPageTail(project)
          : null,
    [effectiveHasMore, project]
  )

  if (!project.repos.length) {
    return null
  }

  // Home's rows aren't anchored to a folder, so there's no repo or worktree
  // structure to show — just the chats, paged so a huge Home stays cheap.
  if (project.isNoProject) {
    return (
      <HomeSessions paging={paging} project={project} renderRows={renderRows} />
    )
  }

  // A lane says how many of its chats are still on the gateway and loads them
  // itself. The project's next page is offered on its own when no lane does, or
  // when chats are left over that belong to no lane loaded so far.
  const lanes = project.repos.flatMap(repo => repo.groups)
  const inLanes = lanes.reduce((n, lane) => n + Math.max(lane.sessionCount ?? 0, lane.sessions.length), 0)
  const inRepos = project.repos.reduce((n, repo) => n + repo.sessionCount, 0)
  const counted = lanes.some(lane => (lane.sessionCount ?? 0) > lane.sessions.length) && inRepos <= inLanes
  const single = project.repos.length === 1
  const owned = ownedNewSessionHandlers(project, onNewSession, onNewSessionSplit)

  return (
    <>
      {project.repos.map(repo => (
        <RepoFlatSection
          discoveredWorktrees={repo.path ? repoWorktrees?.[repo.path] : undefined}
          hasMore={effectiveHasMore}
          key={repo.id}
          knownSnapshotIds={knownSnapshotIds}
          liveSessions={liveSessions}
          onNewSession={owned.onNewSession}
          onNewSessionSplit={owned.onNewSessionSplit}
          owner={projectOwnerRoute(project)}
          pageTail={pageTail}
          paging={paging}
          removedSessionIds={removedSessionIds}
          renderRows={renderRows}
          repo={repo}
          showHeader={!single}
        />
      ))}
      {paging?.cursor && !counted && (
        <WorkspaceShowMoreRow
          disabled={paging.loading}
          label={paging.loading ? t.sidebar.loading : t.sidebar.loadOlder}
          onClick={paging.loadOlder}
        />
      )}
    </>
  )
}

function HomeSessions({
  paging,
  project,
  renderRows
}: {
  paging?: RowPager
  project: SidebarProjectTree
  renderRows: (sessions: SessionInfo[]) => React.ReactNode
}) {
  const { t } = useI18n()
  const sessions = useMemo(() => project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions)), [project])
  const home = useRevealedRows(sessions, PROJECT_SESSION_PAGE, project.sessionCount, paging)

  return (
    <>
      {renderRows(home.shown)}
      {(home.more > 0 || home.uncounted) && (
        <WorkspaceShowMoreRow
          disabled={paging?.loading}
          label={
            paging?.loading
              ? t.sidebar.loading
              : home.uncounted
                ? t.sidebar.loadOlder
                : t.sidebar.showMoreIn(home.more, project.label)
          }
          onClick={home.showMore}
        />
      )}
    </>
  )
}

function RepoFlatSection({
  repo,
  showHeader,
  renderRows,
  onNewSession,
  onNewSessionSplit,
  discoveredWorktrees,
  hasMore,
  knownSnapshotIds,
  liveSessions,
  owner,
  pageTail,
  paging,
  removedSessionIds
}: {
  repo: SidebarWorkspaceTree
  showHeader: boolean
  renderRows: (sessions: SessionInfo[]) => React.ReactNode
  onNewSession?: (path: null | string) => void
  onNewSessionSplit?: NewSessionSplitHandler
  discoveredWorktrees?: HermesGitWorktree[]
  hasMore?: boolean
  knownSnapshotIds?: ReadonlySet<string>
  liveSessions?: SessionInfo[]
  /** Another gateway's project: its worktrees are removed and switched on that gateway. */
  owner?: AgentProfileRoute
  pageTail?: ProjectPageTail | null
  paging?: RowPager
  removedSessionIds?: ReadonlySet<string>
}) {
  const { t } = useI18n()
  const s = t.sidebar
  const [open, toggleOpen] = useWorkspaceNodeOpen(repo.id)
  const dismissedWorktrees = useStore($dismissedWorktreeIds)
  const removedWorktrees = useStore($removedWorktreeIds)

  // The repo's session lanes already come fully built from the backend; this
  // only injects empty VISUAL lanes from a live `git worktree list`.
  const mergedGroups = useMemo(() => mergeRepoWorktreeGroups(repo, discoveredWorktrees), [repo, discoveredWorktrees])

  // Optimistic placement runs against the MERGED lane set (backend + visual
  // git-worktree lanes) so out-of-tree/sibling worktrees — which exist as visual
  // lanes before the snapshot carries their sessions — get the new row. The
  // overlay drops lanes it empties, so re-merge to restore still-real worktrees.
  const overlaidGroups = useMemo(() => {
    if (!(liveSessions?.length || removedSessionIds?.size)) {
      return mergedGroups
    }

    const { groups } = overlayRepoLanes({ ...repo, groups: mergedGroups }, liveSessions ?? [], removedSessionIds, {
      hasMore,
      knownSnapshotIds,
      pageTail
    })

    return mergeRepoWorktreeGroups({ id: repo.id, path: repo.path, groups }, discoveredWorktrees)
  }, [repo, mergedGroups, discoveredWorktrees, hasMore, knownSnapshotIds, liveSessions, pageTail, removedSessionIds])

  const discoveredWorktreePaths = useMemo(
    () =>
      new Set(
        (discoveredWorktrees ?? [])
          .map(worktree => worktree.path?.trim())
          .filter((path): path is string => Boolean(path))
      ),
    [discoveredWorktrees]
  )

  // Main lanes are always visible; linked worktrees can be user-dismissed.
  // Discovery may resurrect a removed worktree, never an explicit sidebar hide.
  const laneKey = (group: SidebarSessionGroup) => worktreeDismissalId(group.id, owner)

  const ordered = overlaidGroups.filter(
    group =>
      group.isMain ||
      !dismissedWorktrees.includes(laneKey(group)) ||
      (removedWorktrees.includes(laneKey(group)) && group.path && discoveredWorktreePaths.has(group.path))
  )

  // Removal asks how: actually `git worktree remove` it, or just hide the lane
  // and leave the worktree on disk. A dirty worktree escalates to a force prompt
  // instead of erroring (those changes are usually throwaway).
  const removeViaGit = async (group: SidebarSessionGroup, force = false) => {
    if (!repo.path || !group.path) {
      return
    }

    try {
      await removeWorktreePath(repo.path, group.path, { force }, owner)
      dismissWorktree(laneKey(group), { removed: true })
    } catch (err) {
      // git refuses a non-force remove on a dirty/locked worktree — offer force
      // rather than dead-ending on an error toast.
      if (!force && /force|modified|untracked|dirty|locked|contains/i.test(String((err as Error)?.message ?? ''))) {
        await requestForceRemove(group)
      } else {
        notifyError(err, s.projects.removeWorktreeFailed)
      }
    }
  }

  const body = (
    <>
      {ordered.map(group => (
        <SidebarWorkspaceGroup
          group={group}
          key={group.id}
          // The kanban bucket is read-only: it aggregates many task worktrees, so
          // "new session here" and "remove worktree" have no single target.
          onNewSession={group.isKanban ? undefined : onNewSession}
          onNewSessionSplit={group.isKanban ? undefined : onNewSessionSplit}
          onRemove={group.isMain || group.isKanban ? undefined : () => void requestRemove(group)}
          owner={owner}
          paging={paging}
          renderRows={renderRows}
        />
      ))}
    </>
  )

  // Both removal prompts are shell-level confirm()s: this project body is a
  // sidebar pane, and a dialog mounted here would unmount with the sidebar at
  // the narrow breakpoint. The primary action closes the question, then the
  // remove runs; a dirty worktree asks again through the same host.
  const requestRemove = async (group: SidebarSessionGroup) => {
    const ok = await confirm({
      confirmLabel: s.projects.removeWorktree,
      description: s.projects.removeWorktreeConfirm,
      destructive: true,
      secondaryAction: {
        label: s.projects.removeFromSidebar,
        onClick: () => dismissWorktree(laneKey(group))
      },
      title: `${s.projects.removeWorktree} "${group.label}"?`
    })

    if (ok) {
      await removeViaGit(group)
    }
  }

  const requestForceRemove = async (group: SidebarSessionGroup) => {
    const ok = await confirm({
      confirmLabel: s.projects.forceRemove,
      description: s.projects.removeWorktreeDirty,
      destructive: true,
      secondaryAction: {
        label: s.projects.removeFromSidebar,
        onClick: () => dismissWorktree(laneKey(group))
      },
      title: `${s.projects.removeWorktree} "${group.label}"?`
    })

    if (ok) {
      await removeViaGit(group, true)
    }
  }

  if (!showHeader) {
    return (
      <>
        {body}
      </>
    )
  }

  return (
    <SidebarRowStack>
      <WorkspaceHeader
        action={
          onNewSession && (
            <WorkspaceAddButton
              label={s.newSessionIn(repo.label)}
              onClick={() => {
                // Reveal the repo the new session targets if the user had it
                // collapsed — the session lands in one of its lanes.
                setWorkspaceNodeOpen(repo.id, true)
                onNewSession(repo.path)
              }}
              onPointerDown={
                onNewSessionSplit
                  ? event => {
                      startNewSessionDrag(
                        placement => {
                          setWorkspaceNodeOpen(repo.id, true)
                          onNewSessionSplit(placement.dir, {
                            anchor: placement.anchor,
                            before: placement.before,
                            cwd: repo.path
                          })
                        },
                        event,
                        { cwd: repo.path, label: s.newSessionIn(repo.label) }
                      )
                    }
                  : undefined
              }
            />
          )
        }
        emphasis
        icon={<Codicon className="shrink-0 text-(--ui-text-tertiary)" name="repo" size="0.75rem" />}
        label={repo.label}
        onToggle={toggleOpen}
        open={open}
        title={repo.path ? displayPath(repo.path) : undefined}
      />
      {open && <SidebarRowStack className="pl-2.5">{body}</SidebarRowStack>}
    </SidebarRowStack>
  )
}
