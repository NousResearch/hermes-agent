import { memo } from 'react'

import type { SessionInfo } from '@/hermes'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $agentChatDepths } from '@/store/agent-chat-pages'
import {
  $portalAgentChatExpansion,
  $portalProjectChatExpansion,
  type AgentChatOrder,
  agentSidebarKey,
  type AgentSidebarOwner,
  setAgentChatExpansion,
  setAgentChatOrder,
  setProjectChatExpansion
} from '@/store/agent-sidebar-preferences'
import { $sessionsLimit, $sidebarFiltersActive, SIDEBAR_SESSIONS_PAGE_SIZE } from '@/store/layout'
import {
  type AgentPortalProjects,
  mergePortalProjectView,
  type PortalLocalProjectReads,
  type PortalProjectBackendSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'

import type { NewSessionSplitHandler } from '../../new-session-drag'
import { FocusedSessionList } from '../focused-session-list'
import { sessionRowKey } from '../simplified-session-identity'
import type { SessionListCap } from '../simplified-session-list'
import type { useAgentSidebar } from '../use-agent-sidebar'
import { agentOwner, type SimplifiedAgent } from '../use-simplified-agents'

import { AGENT_CHAT_CAP, AGENT_CHAT_STEP, computeShowMoreStep } from './agent-chat-cap'
import { arrangeAgentChats, orderProjectChats } from './agent-chat-order'
import { bucketAgentSessions } from './agent-session-buckets'
import { PortalAgentProjects, type RenderProjectChats } from './portal-agent-projects'
import { countPortalTopLevelClusters } from './portal-branch-groups'
import { filterPortalSessions, sortPortalSessions } from './portal-session-filter'

type Sidebar = ReturnType<typeof useAgentSidebar>

/** Move one agent's Show more position, kept across restarts with the page window it needs. A filter
 *  deepens that window on its own and hands it back when cleared, so it is not recorded. */
function expandAgentChats(key: string, next: (extra: number) => number) {
  const previous = $portalAgentChatExpansion.get()[key]
  const window = $sidebarFiltersActive.get()
    ? (previous?.window ?? SIDEBAR_SESSIONS_PAGE_SIZE)
    : $sessionsLimit.get()

  setAgentChatExpansion(key, next(previous?.extra ?? 0), window, $agentChatDepths.get()[key])
}

/** An expanded agent's own paging (HADESK-268), offered only while its profile has older chats on
 *  the backend. Paging in also reveals a step of them, so they land in view instead of folding
 *  behind Show more again. */
function agentLoadMore(params: {
  baseLimit: number
  expand: (next: (extra: number) => number) => void
  hasMore: boolean
  loaded: number
  loading: boolean
  loadMore: () => unknown
}): SessionListCap['loadMore'] {
  if (!params.hasMore) {
    return undefined
  }

  return {
    loading: params.loading,
    onLoad: () => {
      // Paging deepens the window before it fetches, so the position is saved with the new one.
      void params.loadMore()
      params.expand(extra => Math.max(extra, params.loaded - params.baseLimit) + AGENT_CHAT_STEP)
    }
  }
}

/** The fold every chat list under an agent shares: Show more steps, Show less, and paging past them. */
function steppedCap(params: {
  expand: (next: (extra: number) => number) => void
  extra: number
  limit: number
  loaded: number
  loadMore: SessionListCap['loadMore']
  view: string
}): SessionListCap {
  const { expand, extra, limit, loaded, loadMore, view } = params

  return {
    extra,
    limit,
    loadMore,
    showAll: false,
    view,
    onPushed: count => expand(current => current + count),
    onShowLess: () => expand(() => 0),
    onShowMore: () => expand(current => current + computeShowMoreStep(Math.max(0, loaded - (limit + current)))),
    onToggle: () =>
      expand(current => (current > 0 ? 0 : Math.max(loaded - limit, computeShowMoreStep(loaded - limit))))
  }
}

// Provisional rows sit outside the stored-chat cap, so Show more / Load more steps
// measure stored top-level clusters only.
const countStoredClusters = (rows: readonly SessionInfo[]) =>
  countPortalTopLevelClusters(rows.filter(row => !row.provisional))

/** One open project's chats, folded like the agent's own list. */
function ProjectSessionList({
  agentKey,
  branchTags,
  fold,
  limit,
  list,
  sessions,
  view
}: {
  agentKey: string
  branchTags: Parameters<RenderProjectChats>[1]
  fold: NonNullable<Parameters<RenderProjectChats>[2]>
  limit: number
  list: Sidebar['shared']
  sessions: SessionInfo[]
  view: string
}) {
  const { projectId } = fold
  const extra = useStoreSelector($portalProjectChatExpansion, all => all[agentKey]?.[projectId] ?? 0)
  const loaded = countStoredClusters(sessions)

  const expand = (next: (extra: number) => number) =>
    setProjectChatExpansion(agentKey, projectId, next($portalProjectChatExpansion.get()[agentKey]?.[projectId] ?? 0))

  const loadMore = agentLoadMore({
    baseLimit: limit,
    expand,
    hasMore: fold.hasMore,
    loaded,
    loading: fold.loadingMore,
    loadMore: fold.onLoadOlder
  })

  return (
    <FocusedSessionList
      {...list}
      branchTags={branchTags}
      cap={steppedCap({ expand, extra, limit, loaded, loadMore: loadMore && { ...loadMore, older: true }, view })}
      sessions={sessions}
    />
  )
}

export function isOwnerSessionPinned(
  pinnedKeys: ReadonlySet<string>,
  owner: AgentSidebarOwner,
  id: string,
  row?: { connection_id?: string; id: string; profile?: string }
): boolean {
  if (row && pinnedKeys.has(sessionRowKey(row))) {
    return true
  }

  const profile = owner.profile || 'default'

  if (pinnedKeys.has(sessionRowKey({ connection_id: owner.connectionId ?? undefined, id, profile }))) {
    return true
  }

  return owner.connectionId === 'local' && pinnedKeys.has(sessionRowKey({ connection_id: undefined, id, profile }))
}

/** Per-row project filter predicate (undefined when neither status nor hide-messaging narrows rows). */
function projectSessionFilter(
  statusFilter: Sidebar['statusFilter'],
  dotStates: Sidebar['dotStates'],
  hideMessaging: boolean
): ((row: SessionInfo) => boolean) | undefined {
  if (statusFilter.length === 0 && !hideMessaging) {
    return undefined
  }

  return row => filterPortalSessions([row], statusFilter, dotStates, hideMessaging).length > 0
}

/** Everything the list under one agent is made of. Each value is this agent's own, and the same
 *  object while nothing about this agent changed: the sidebar renders for every answer of every
 *  agent, and only the agent it is about may draw again. */
interface AgentSessionsProps
  extends Pick<Sidebar, 'dotStates' | 'hideMessaging' | 'loadMore' | 'ordering' | 'showArchived' | 'statusFilter' | 'turnActivity'> {
  agent: SimplifiedAgent
  agentProjects: AgentPortalProjects
  /** Every listed agent, for the projects' share controls. */
  agentRoster: readonly SimplifiedAgent[]
  /** Ids of all the agent's loaded chats, listed or not. */
  allAgentSessionIds: readonly string[]
  archivedIds: ReadonlySet<string>
  backendOwnerMap?: ReadonlyMap<string, string>
  backendSupportsProjectId: boolean
  /** How many chats its share of the sidebar's height holds, before Show more. */
  baseLimit: number
  chatOrder?: AgentChatOrder
  /** Rows its Show more added. */
  extraChats: number
  /** A status or archive filter narrows the list. */
  filtering: boolean
  gatewayOpen: boolean
  hasMore: boolean
  /** What every chat list of the sidebar is handed. */
  list: Sidebar['shared']
  loadingMore: boolean
  localProjectSessions: Readonly<Record<string, PortalLocalProjectReads>>
  onNewSessionSplit?: NewSessionSplitHandler
  /** How many chats each open project folder holds before its Show more, by its page's key. */
  projectLimits: Readonly<Record<string, number>>
  optimisticMap: Readonly<Record<string, string | null | undefined>>
  projectSessions: Readonly<Record<string, PortalProjectBackendSessions>>
  removedIds: ReadonlySet<string>
  resolvedMap?: ReadonlyMap<string, string | null>
  sessions: SessionInfo[]
}

/** The projects and chats under one agent's card. */
export const AgentSessions = memo(function AgentSessions({
  agent,
  agentProjects,
  agentRoster,
  allAgentSessionIds,
  archivedIds,
  backendOwnerMap,
  backendSupportsProjectId,
  baseLimit,
  chatOrder,
  dotStates,
  extraChats,
  filtering,
  gatewayOpen,
  hasMore,
  hideMessaging,
  list,
  loadMore,
  loadingMore,
  localProjectSessions,
  onNewSessionSplit,
  optimisticMap,
  ordering,
  projectLimits,
  projectSessions,
  removedIds,
  resolvedMap,
  sessions,
  showArchived,
  statusFilter,
  turnActivity
}: AgentSessionsProps) {
  const { searching } = list
  const owner = agentOwner(agent)
  const key = agentSidebarKey(owner)
  const expand = (next: (extra: number) => number) => expandAgentChats(key, next)
  // A resting agent list leaves pinned chats to the Pinned section above it, so its
  // rows and its cap count unpinned chats only; a search still lists every match.
  const listedSessions = searching
    ? sessions
    : sessions.filter(row => !list.pinnedIds.has(sessionRowKey(row)))
  const ordered = sortPortalSessions(listedSessions, ordering, dotStates, chatOrder, turnActivity)
  const allAgentSessionsById = new Map(
    sessions.filter(row => !row.provisional).map(row => [row.id, row])
  )
  const { draftsByProject, loadedByProject, looseSessions } = showArchived
    ? { draftsByProject: new Map<string, typeof ordered>(), loadedByProject: new Map<string, typeof ordered>(), looseSessions: ordered }
    : bucketAgentSessions(ordered, {
        agentProjects,
        backendOwnerMap,
        backendSupportsProjectId,
        draftsLoose: searching || filtering,
        optimisticMap,
        owner,
        resolvedMap
      })

  const sessionsByProject = new Map<string, typeof ordered>()
  const projectCounts = new Map<string, number>()
  const projectHasMore = new Map<string, boolean>()
  const projectHydrated = new Map<string, boolean>()
  const projectLoading = new Map<string, boolean>()
  const projectLoadingMore = new Map<string, boolean>()
  const projectFailed = new Map<string, boolean>()
  const filterProjectRow = projectSessionFilter(statusFilter, dotStates, hideMessaging)

  if (!showArchived) {
    for (const project of agentProjects.projects) {
      const view = mergePortalProjectView({
        agentProjects,
        allAgentSessionsById,
        archivedIds: archivedIds,
        backendEntry: portalProjectSessionsEntry(
          project,
          owner,
          projectSessions,
          localProjectSessions
        ),
        backendOwnerMap,
        backendSupportsProjectId,
        filtering: filtering,
        filterSession: filterProjectRow,
        isPinned: (id, row) => isOwnerSessionPinned(list.pinnedIds, owner, id, row),
        loadedProjectSessions: loadedByProject.get(project.id) ?? [],
        optimisticMap,
        owner,
        project,
        removedIds: removedIds,
        searching
      })
      const projectRows = orderProjectChats(view.sessions, turnActivity)
      const sortedProjectSessions = sortPortalSessions(projectRows, ordering, dotStates, chatOrder, turnActivity)
      sessionsByProject.set(project.id, [...(draftsByProject.get(project.id) ?? []), ...sortedProjectSessions])
      projectCounts.set(project.id, view.count)
      projectHasMore.set(project.id, view.hasMore)
      projectHydrated.set(project.id, view.hydrated)
      projectLoading.set(project.id, view.loading)
      projectLoadingMore.set(project.id, view.loadingMore)
      projectFailed.set(project.id, view.failed)
    }
  }

  const looseClusterCount = countStoredClusters(looseSessions)
  const view = [ordering, showArchived, hideMessaging, ...statusFilter].join(' ')

  return (
    <div className="portal-agent-sessions">
      {!showArchived && (
        <PortalAgentProjects
          agent={agent}
          agentRoster={agentRoster}
          allAgentSessionIds={allAgentSessionIds}
          gatewayOpen={gatewayOpen}
          onNewSessionSplit={onNewSessionSplit}
          owner={owner}
          projectCounts={projectCounts}
          projectFailed={projectFailed}
          projectHasMore={projectHasMore}
          projectHydrated={projectHydrated}
          projectLoading={projectLoading}
          projectLoadingMore={projectLoadingMore}
          projects={agentProjects.projects}
          renderChats={(projectChats, worktreeTags, fold) =>
            fold ? (
              <ProjectSessionList
                agentKey={key}
                branchTags={worktreeTags}
                fold={fold}
                limit={projectLimits[portalProjectCacheKey(owner, fold.projectId)] ?? AGENT_CHAT_CAP}
                list={list}
                sessions={projectChats}
                // Its first page fills the list, whatever this window already held of the project.
                view={`${view} ${projectHydrated.get(fold.projectId)}`}
              />
            ) : (
              <FocusedSessionList {...list} branchTags={worktreeTags} searching={searching} sessions={projectChats} />
            )
          }
          searching={searching || filtering}
          sessionsByProject={sessionsByProject}
        />
      )}
      <FocusedSessionList
        {...list}
        cap={steppedCap({
          expand,
          extra: extraChats,
          limit: baseLimit,
          loaded: looseClusterCount,
          loadMore: agentLoadMore({
            baseLimit,
            expand,
            hasMore: hasMore,
            loaded: looseClusterCount,
            loading: loadingMore,
            loadMore: () => loadMore(agent)
          }),
          view
        })}
        onReorder={
          ordering === 'updated' || ordering === 'manual'
            ? rows => setAgentChatOrder(owner, arrangeAgentChats(rows))
            : undefined
        }
        sessions={looseSessions}
      />
    </div>
  )
})
