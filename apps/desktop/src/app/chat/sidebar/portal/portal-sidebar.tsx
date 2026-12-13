import './portal-sidebar.css'
import './portal-sidebar-indicators.css'

import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'
import {
  type ComponentProps,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useEffect,
  useMemo,
  useState
} from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { $sessionTileDragging } from '@/components/pane-shell/tree/store'
import { Sidebar, SidebarContent } from '@/components/ui/sidebar'
import { useContributions } from '@/contrib/react/use-contributions'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { forkParentId } from '@/lib/session-branch-tree'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $portalAgentChatOrder,
  $portalPinnedSectionOpen,
  agentSidebarKey,
  type AgentSidebarOwner,
  setAgentChatOrder
} from '@/store/agent-sidebar-preferences'
import { $activeConnectionId } from '@/store/connections'
import { setPinnedSessionOrder } from '@/store/layout'
import { $portalDensity } from '@/store/portal-density'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectSessions,
  activePortalProjects,
  agentPortalProjectsFor,
  backendProjectOwnerMapForAgent,
  claimPendingPortalProjectSession,
  clearPendingPortalProjectNewChat,
  markPendingPortalProjectLeftArmed,
  mergePortalProjectView,
  ownerSupportsProjectMembership,
  pendingProjectClaimCandidate,
  portalOptimisticKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'
import { $activeGatewayProfile, $newChatProfile } from '@/store/profile'
import { refreshProjectTree, scanAndRecordRepos } from '@/store/projects'
import { $gatewayState, $selectedStoredSessionId, knownSessionOwner, sessionPinId } from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import { $sidebarSnapshotRefreshing } from '@/store/sidebar-snapshot'

import { FocusedSessionList } from '../focused-session-list'
import type { ChatSidebar } from '../index'
import { ProjectDialog } from '../project-dialog'
import { WorktreeDialog } from '../projects/worktree-dialog'
import { $sessionListPinDragging } from '../reorderable-list'
import { moveRowFocus } from '../row-focus'
import { SidebarLoadErrorState, SidebarSessionSkeletons, SidebarStorageCorruptNotice } from '../section-states'
import { defaultSessionView, SessionViewContext, SIDEBAR_SESSIONS_AREA, type SidebarSessionView } from '../session-view'
import { SimplifiedAgentList } from '../simplified-agent-list'
import { useBotModeLoaded } from '../simplified-bot-chat-row'
import { SimplifiedNewSession } from '../simplified-new-session'
import { SimplifiedPinnedSessions } from '../simplified-pinned-sessions'
import { sessionRowKey } from '../simplified-session-identity'
import type { SessionListCap } from '../simplified-session-list'
import { useAgentSidebar } from '../use-agent-sidebar'
import { useSidebarMessagingViewMetric } from '../use-sidebar-messaging'
import { agentKey, agentOwner, sessionAgentLabeler } from '../use-simplified-agents'

import { AGENT_CHAT_CAP, AGENT_CHAT_STEP, computeAgentChatLimits, computeShowMoreStep } from './agent-chat-cap'
import { arrangeAgentChats } from './agent-chat-order'
import { bucketAgentSessions } from './agent-session-buckets'
import { CreateAccountCard } from './create-account-card'
import { PortalAgentProjects } from './portal-agent-projects'
import { PortalBotAgentDialogs } from './portal-bot-agent-items'
import { countPortalTopLevelClusters } from './portal-branch-groups'
import { PortalCreateProjectDialog } from './portal-create-project-dialog'
import { PortalActiveFilterBar } from './portal-filter-menu'
import {
  type GroupChatMatches,
  PortalGroupChats,
  PortalNewGroupChatAction,
  useGroupChatMatches
} from './portal-group-chats'
import { PortalPinnedEmpty } from './portal-pinned-empty'
import { PortalSectionHeader } from './portal-section-header'
import { filterPortalSessions, sortPortalSessions } from './portal-session-filter'
import { PortalSidebarHead, PortalSidebarSearchField, usePortalSidebarSearch } from './portal-sidebar-head'
import { PortalSidebarLiveRegion } from './portal-sidebar-live-region'
import { PortalSubagentPopoverHost } from './portal-subagent-popover'
import { UsageStatsCard } from './usage-stats-card'
import { useSyncPortalBackendProjects } from './use-sync-portal-backend-projects'

/** The owner pair an agent card filters its machine's sessions by: connection and served profile. */
function ownerBucketKey(connectionId: string | null | undefined, profile: string | null | undefined): string {
  return JSON.stringify([connectionId ?? null, profile || 'default'])
}

/** Shared empty list: a machine with no chats keeps one reference across renders. */
const NO_SESSION_IDS: readonly string[] = []

interface PortalSidebarListStatesProps {
  empty: boolean
  error: boolean
  filtering?: boolean
  onRetry: () => void
  pendingSearch: boolean
  showSkeletons: boolean
}

/** What sits under the sections: skeletons while loading, the no-sessions note and errors. Paging
 *  is not here: it sits inside the expanded agent whose chats it loads (HADESK-268). */
function PortalSidebarListStates(props: PortalSidebarListStatesProps) {
  const { t } = useI18n()

  return (
    <>
      {props.showSkeletons && <SidebarSessionSkeletons />}
      {props.pendingSearch && (
        <p className="sr-only" role="status">
          {t.common.loading}
        </p>
      )}
      {props.empty && (
        <p className="portal-sidebar-empty">{props.filtering ? t.sidebar.noFilterMatches : t.sidebar.noSessions}</p>
      )}
      {props.error && <SidebarLoadErrorState onRetry={props.onRetry} />}
    </>
  )
}

/** An expanded agent's own paging (HADESK-268), offered only while its profile has older chats on
 *  the backend. Paging in also reveals a step of them, so they land in view instead of folding
 *  behind Show more again. */
function agentLoadMore(params: {
  baseLimit: number
  hasMore: boolean
  key: string
  loaded: number
  loading: boolean
  loadMore: () => Promise<void>
  setExtraChats: Dispatch<SetStateAction<Record<string, number>>>
}): SessionListCap['loadMore'] {
  if (!params.hasMore) {
    return undefined
  }

  return {
    loading: params.loading,
    onLoad: () => {
      params.setExtraChats(current => ({
        ...current,
        [params.key]: Math.max(current[params.key] ?? 0, params.loaded - params.baseLimit) + AGENT_CHAT_STEP
      }))
      void params.loadMore()
    }
  }
}

/** Group chats are Bot Mode's: their search runs only inside this, mounted while the plugin is loaded. */
function BotModeGroupChats({ children, query }: { children: (groups: GroupChatMatches) => ReactNode; query: string }) {
  return children(useGroupChatMatches(query))
}

/** An empty Pinned (HADESK-132): the section stands down, but its drop target stays mounted — out
 *  of flow, so it costs no space — and comes out only while a session drag is in flight, so a chat
 *  dragged from the sidebar, or a session's own tab, can still be dropped onto Pinned (HADESK-58).
 *  Its box stands the same size with and without the caption and hint, so the drop geometry the
 *  drag snapshots at lift never moves under it. */
function PortalPinnedShelf() {
  const { t } = useI18n()
  // A session dragged by its own tab, or a sidebar row dragged by dnd-kit (whose list keeps no
  // dragging state the shelf could read), both bring the drop target out (HADESK-58, HADESK-132).
  const tileDragging = useStore($sessionTileDragging)
  const listDragging = useStore($sessionListPinDragging)
  const dragging = tileDragging || listDragging

  return (
    <section
      className="portal-section portal-pinned-shelf"
      data-dragging={dragging ? '' : undefined}
      data-session-pin-drop=""
      data-slot="pinned-shelf"
    >
      {dragging && (
        <>
          <PortalSectionHeader label={t.sidebar.pinned} />
          <PortalPinnedEmpty />
        </>
      )}
    </section>
  )
}

function isOwnerSessionPinned(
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
  statusFilter: ReturnType<typeof useAgentSidebar>['statusFilter'],
  dotStates: ReturnType<typeof useAgentSidebar>['dotStates'],
  hideMessaging: boolean
): ((row: SessionInfo) => boolean) | undefined {
  if (statusFilter.length === 0 && !hideMessaging) {
    return undefined
  }

  return row => filterPortalSessions([row], statusFilter, dotStates, hideMessaging).length > 0
}

function resolveAgentProjectSessions(
  agentProjects: ReturnType<typeof agentPortalProjectsFor>,
  agentSessions: readonly SessionInfo[],
  backendOwnerMap?: ReadonlyMap<string, string>,
  options?: {
    backendSupportsProjectId?: boolean
    optimisticMap?: Readonly<Record<string, string | null | undefined>>
    owner?: AgentSidebarOwner
  }
): Map<string, string | null> {
  const map = new Map<string, string | null>()

  for (const row of agentSessions) {
    const optimistic =
      options?.owner && options.optimisticMap
        ? options.optimisticMap[portalOptimisticKey(options.owner, row.id)]
        : undefined
    const pid = resolvePortalProjectForSession(agentProjects, row, backendOwnerMap, {
      backendSupportsProjectId: options?.backendSupportsProjectId,
      optimistic
    })
    map.set(row.id, pid)
  }

  // Keep a branch without its own explicit project assignment beside its parent's project.
  const byId = new Map<string, string>()

  for (const row of agentSessions) {
    const pid = map.get(row.id)

    if (!pid) {
      continue
    }

    byId.set(row.id, pid)

    if (row._lineage_root_id?.trim()) {
      byId.set(row._lineage_root_id.trim(), pid)
    }
  }

  for (const row of agentSessions) {
    if (!map.get(row.id) && row.project_id !== '') {
      const parentId = forkParentId(row)
      const inherited = parentId ? byId.get(parentId) : undefined

      if (inherited) {
        map.set(row.id, inherited)
      }
    }
  }

  return map
}

function countExpandedProjectRows(
  projects: readonly { id: string }[],
  expandedProjects: Record<string, boolean>,
  resolvedMap: Map<string, string | null>,
  projectCounts?: ReadonlyMap<string, number>
): number {
  let rows = projects.length

  for (const project of projects) {
    if (!expandedProjects[project.id]) {
      continue
    }

    let inProject = projectCounts?.get(project.id) ?? 0

    if (projectCounts === undefined) {
      for (const pid of resolvedMap.values()) {
        if (pid === project.id) {
          inProject += 1
        }
      }
    }

    rows += Math.max(1, inProject)
  }

  return rows
}

/** What every agent's cap is measured from: its resolved projects and the rows its open card
 *  spends. Selection-independent, so it is memoized on these inputs alone. */
function measureAgentChats(params: {
  agents: ReturnType<typeof useAgentSidebar>['agents']
  allProjects: ReturnType<typeof $portalAgentProjects.get>
  backendSupport: Readonly<Record<string, boolean>>
  optimisticMap: Readonly<Record<string, string | null | undefined>>
  projectSessionsCache: ReturnType<typeof $portalProjectSessions.get>
  localProjectSessions: ReturnType<typeof $portalLocalProjectSessions.get>
  removedIds: ReadonlySet<string>
  archivedIds: ReadonlySet<string>
  expanded: Record<string, boolean>
  expandedProjects: Record<string, boolean>
  activeConnection: string | null
  activeProfile: string | null
  custom: boolean
  /** Chats already shown above the agents do not spend an agent's rows or cap. */
  pinnedKeys: ReadonlySet<string>
}) {
  const machineIds = new Set(params.agents.agents.map(a => a.connectionId))
  const openAgents: { key: string; count: number; showAll: boolean; active: boolean }[] = []
  const resolvedProjectsByAgent = new Map<string, Map<string, string | null>>()
  const backendOwnersByAgent = new Map<string, Map<string, string>>()
  let collapsedAgentCount = 0
  let projectRowsOverhead = 0
  let provisionalRowsOverhead = 0

  for (const agent of params.agents.agents) {
    const isOpen = params.expanded[agentKey(agent)] ?? true
    const owner = agentOwner(agent)
    const key = agentSidebarKey(owner)
    const agentProjects = agentPortalProjectsFor(params.allProjects, owner)
    const validProjectIds = new Set(agentProjects.projects.filter(p => !p.archived).map(project => project.id))
    const backendOwnerMap = backendProjectOwnerMapForAgent(params.projectSessionsCache, owner, validProjectIds)
    backendOwnersByAgent.set(agentKey(agent), backendOwnerMap)
    const agentRows = params.agents.sessionsByAgent.get(agentKey(agent)) ?? []
    // Open unsent drafts are rendered rows, not chats: they must not take a
    // project slot or move a project's count.
    const rawAgentSessions = agentRows.filter(row => !row.provisional)
    const backendSupportsProjectId = ownerSupportsProjectMembership(owner, rawAgentSessions, params.backendSupport)
    const allAgentSessionsById = new Map(rawAgentSessions.map(row => [row.id, row]))
    // Resolve before partitioning: a branch and its parent can sit in different sections.
    const agentSessions = rawAgentSessions.filter(row => !params.pinnedKeys.has(sessionRowKey(row)))
    const resolved = resolveAgentProjectSessions(
      agentProjects,
      params.custom ? rawAgentSessions : agentSessions,
      backendOwnerMap,
      {
        backendSupportsProjectId,
        optimisticMap: params.optimisticMap,
        owner
      }
    )
    resolvedProjectsByAgent.set(key, resolved)

    if (!isOpen) {
      collapsedAgentCount += 1
      continue
    }

    provisionalRowsOverhead += agentRows.length - rawAgentSessions.length

    const projectCounts = new Map<string, number>()

    for (const project of agentProjects.projects) {
      const loaded = agentSessions.filter(row => resolved.get(row.id) === project.id)
      const view = mergePortalProjectView({
        agentProjects,
        allAgentSessionsById,
        archivedIds: params.archivedIds,
        backendEntry: portalProjectSessionsEntry(
          project,
          owner,
          params.projectSessionsCache,
          params.localProjectSessions
        ),
        backendOwnerMap,
        backendSupportsProjectId,
        isPinned: (id, row) => isOwnerSessionPinned(params.pinnedKeys, owner, id, row),
        loadedProjectSessions: loaded,
        optimisticMap: params.optimisticMap,
        owner,
        project,
        removedIds: params.removedIds,
        searching: false
      })
      projectCounts.set(project.id, view.hasMore ? view.sessions.length + 1 : view.count)
    }

    projectRowsOverhead += countExpandedProjectRows(
      activePortalProjects(agentProjects.projects),
      params.expandedProjects,
      resolved,
      projectCounts
    )
    openAgents.push({
      key,
      count: countPortalTopLevelClusters(agentSessions.filter(row => !resolved.get(row.id))),
      showAll: false,
      active: agent.connectionId === params.activeConnection && agent.profile === params.activeProfile
    })
  }

  return {
    backendOwnersByAgent,
    collapsedAgentCount,
    machineCount: machineIds.size,
    openAgents,
    projectRowsOverhead,
    provisionalRowsOverhead,
    resolvedProjectsByAgent
  }
}

/** Each open agent's chat cap: the measured rows fitted into the sidebar's current height. */
function buildAgentChatLimits(
  measured: ReturnType<typeof measureAgentChats>,
  layout: {
    agentsViewportHeight: number
    compact: boolean
    groupRows: number
    pinnedRows: number
    screenChromePx: number
    sectionsHeight: number
  }
) {
  const projectPx = measured.projectRowsOverhead * (layout.compact ? 32 : 40)
  const provisionalPx = measured.provisionalRowsOverhead * (layout.compact ? 32 : 40)

  return computeAgentChatLimits({
    agentsViewportHeight: layout.agentsViewportHeight > 0 ? Math.max(0, layout.agentsViewportHeight - projectPx) : 0,
    availableHeight: Math.max(0, layout.sectionsHeight - projectPx),
    collapsedAgentCount: measured.collapsedAgentCount,
    compact: layout.compact,
    extraChromePx: layout.screenChromePx + provisionalPx,
    groupRows: layout.groupRows,
    machineCount: measured.machineCount,
    openAgents: measured.openAgents,
    pinnedRows: layout.pinnedRows
  })
}

type SidebarProps = ComponentProps<typeof ChatSidebar>

export function PortalSidebar(props: SidebarProps) {
  const [layout] = useContributions(SIDEBAR_SESSIONS_AREA)
  if (!layout) {
    return <SessionSidebar {...props} />
  }

  // A broken grouping function or renderer must never strand the user's sessions.
  return (
    <ErrorBoundary fallback={() => <SessionSidebar {...props} />} key={layout.id} label={`contrib:${layout.id}`}>
      <SessionSidebar {...props} layout={layout.data as ReadableAtom<SidebarSessionView>} />
    </ErrorBoundary>
  )
}

function renderPins(
  { ordering, pinned, shared, resumePinned, statusOrArchivedFiltering, dotStates }: ReturnType<typeof useAgentSidebar>,
  searching: boolean,
  pinnedAgentLabel: ReturnType<typeof sessionAgentLabeler>,
  detail: ComponentProps<typeof SimplifiedPinnedSessions>['detail']
) {
  return pinned.length > 0 ? (
    <SimplifiedPinnedSessions
      {...shared}
      agentLabel={pinnedAgentLabel}
      detail={detail}
      onReorder={
        ordering === 'updated' || ordering === 'manual'
          ? rows => setPinnedSessionOrder(rows.map(row => sessionPinId(row)))
          : undefined
      }
      onResumeSession={resumePinned}
      sessions={
        ordering === 'updated' || ordering === 'manual' ? pinned : sortPortalSessions(pinned, ordering, dotStates)
      }
    />
  ) : (
    !searching && !statusOrArchivedFiltering && <PortalPinnedShelf />
  )
}

function SessionSidebar({ layout, ...props }: SidebarProps & { layout?: ReadableAtom<SidebarSessionView> }) {
  const view = useStore(layout ?? defaultSessionView)
  const gatewayState = useStore($gatewayState)
  const snapshotRefreshing = useStore($sidebarSnapshotRefreshing)
  const activeConnection = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)

  // Warm registered Projects and trigger one-time repo discovery per (gateway, profile)
  // so the composer project picker, Cmd+K, and Move-to-project menu show scanned repos
  // on first click without blocking boot.
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    const timer = window.setTimeout(() => void refreshProjectTree().finally(() => void scanAndRecordRepos()), 1_200)

    return () => window.clearTimeout(timer)
  }, [activeConnection, activeProfile, gatewayState])
  const sidebar = useAgentSidebar(props, view)
  const {
    t,
    all,
    query,
    setQuery,
    search,
    rows,
    shared,
    agents,
    roster,
    partition: { listedAbove, sections: buckets },
    expanded,
    setExpanded,
    revealSession,
    loading,
    error,
    loadingMore,
    loadMore,
    ordering,
    statusFilter,
    showArchived,
    hideMessaging,
    dotStates,
    filtering,
    statusOrArchivedFiltering,
    pinned,
    agentHasMore
  } = sidebar
  useSidebarMessagingViewMetric()

  const searchBox = usePortalSidebarSearch(setQuery)
  const [sectionsEl, setSectionsEl] = useState<HTMLDivElement | null>(null)
  const [layoutMetrics, setLayoutMetrics] = useState({ agentsViewportHeight: 0, screenChromePx: 0, sectionsHeight: 0 })
  const chatOrder = useStore($portalAgentChatOrder)
  const compactDensity = useStore($portalDensity) === 'compact'
  const pinnedAgentLabel = useMemo(() => sessionAgentLabeler(agents.agents, agents.owner), [agents])
  // Session-only stepped expansion (+10 per click) so one lookup never permanently blows up the sidebar.
  const [extraChatsByAgent, setExtraChatsByAgent] = useState<Record<string, number>>({})
  const allProjects = useStore($portalAgentProjects)
  const backendSupport = useStore($portalProjectBackendSupport)
  const optimisticMap = useStore($portalOptimisticSessionProject)
  const expandedProjects = useStore($portalProjectExpanded)
  const projectSessionsCache = useStore($portalProjectSessions)
  const localProjectSessions = useStore($portalLocalProjectSessions)
  const removedSessionIds = useStore($removedSessionIds)
  const archivedSessions = useStore($archivedSessions)
  const archivedSessionIds = useMemo(() => new Set(archivedSessions.map(row => row.id)), [archivedSessions])
  const pendingProjectNewChat = useStore($pendingPortalProjectForNewChat)
  // The selection matters here only while a project's new chat waits to be claimed: every other
  // click must leave the sidebar's root (and so every agent card) alone.
  const selectedStoredSessionId = useStoreSelector($selectedStoredSessionId, id => (pendingProjectNewChat ? id : null))
  const agentChats = useMemo(
    () =>
      measureAgentChats({
        activeConnection,
        activeProfile,
        agents,
        allProjects,
        archivedIds: archivedSessionIds,
        custom: Boolean(view),
        backendSupport,
        expanded,
        expandedProjects,
        localProjectSessions,
        optimisticMap,
        pinnedKeys: listedAbove,
        projectSessionsCache,
        removedIds: removedSessionIds
      }),
    [
      activeConnection,
      activeProfile,
      agents,
      allProjects,
      archivedSessionIds,
      view,
      backendSupport,
      expanded,
      expandedProjects,
      localProjectSessions,
      optimisticMap,
      listedAbove,
      projectSessionsCache,
      removedSessionIds
    ]
  )
  const owners = useMemo(
    () =>
      roster.agents.map(agent => ({
        ...agentOwner(agent),
        label: agent.label,
        gateway: agent.gateway
      })),
    [roster.agents]
  )
  const detail = useMemo(() => {
    const Detail = view?.renderDetail
    if (!Detail) {
      return undefined
    }
    const byKey = new Map(owners.map(agent => [agentSidebarKey(agent), agent]))
    return (row: SessionInfo, section: string | null = null) => {
      const profile = row.profile || 'default'
      const owner = { profile, connectionId: row.connection_id || roster.owner }
      const key = agentSidebarKey(owner)
      const agent = byKey.get(key) ?? { ...owner, label: profile, gateway: '' }
      const id = agentChats.resolvedProjectsByAgent.get(key)?.get(row.id)
      const project = agentPortalProjectsFor(allProjects, owner).projects.find(p => p.id === id)
      return (
        <span data-slot="session-subline">
          <Detail
            agent={{ ...agent }}
            project={project ? { id: project.id, name: project.name, icon: project.icon, color: project.color } : null}
            section={section}
            sessionId={sessionPinId(row)}
          />
        </span>
      )
    }
  }, [agentChats.resolvedProjectsByAgent, allProjects, owners, roster.owner, view?.renderDetail])
  // Grouping every session by owner once per list beats rescanning `all` inside each agent card.
  const allSessionIdsByOwner = useMemo(() => {
    const byOwner = new Map<string, string[]>()

    for (const row of all) {
      const key = ownerBucketKey(row.connection_id, row.profile)
      const ids = byOwner.get(key)

      if (ids) {
        ids.push(row.id)
      } else {
        byOwner.set(key, [row.id])
      }
    }

    return byOwner
  }, [all])
  useSyncPortalBackendProjects(gatewayState, roster.agents, roster.sessionsByAgent, activeConnection, activeProfile)

  // When a user clicked "+" / "New chat" inside a project:
  // - On `project_id`-capable backends with backend projects, `session.create(project_id)` binds
  //   the initiating draft atomically on first Send (no baselineIds race across tabs). Here we
  //   only disarm if the user navigates away to an already-existing chat.
  // - On local-only projects or older backends lacking `project_id`, fall back to baselineIds.
  useEffect(() => {
    if (!pendingProjectNewChat) {
      return
    }

    const pendingUsesCreateWire =
      pendingProjectNewChat.backend !== false &&
      ownerSupportsProjectMembership(pendingProjectNewChat.owner, undefined, backendSupport)

    if (!selectedStoredSessionId) {
      markPendingPortalProjectLeftArmed()
    } else if (
      selectedStoredSessionId !== pendingProjectNewChat.armedAtSessionId ||
      pendingProjectNewChat.leftArmedSession
    ) {
      if (pendingProjectNewChat.baselineIds.has(selectedStoredSessionId)) {
        clearPendingPortalProjectNewChat()

        return
      }

      if (pendingUsesCreateWire) {
        return
      }

      const selectedOwner = knownSessionOwner(all, selectedStoredSessionId)
      const ownerMatches =
        !selectedOwner ||
        (typeof selectedOwner === 'string'
          ? selectedOwner === pendingProjectNewChat.owner.profile
          : agentSidebarKey({
              connectionId: selectedOwner.connectionId,
              profile: selectedOwner.targetProfile || selectedOwner.profile
            }) === agentSidebarKey(pendingProjectNewChat.owner))

      if (!ownerMatches) {
        clearPendingPortalProjectNewChat()

        return
      }

      if (claimPendingPortalProjectSession(pendingProjectNewChat.owner, selectedStoredSessionId)) {
        return
      }
    }

    if (pendingUsesCreateWire) {
      return
    }

    const ownerKey = agentSidebarKey(pendingProjectNewChat.owner)

    for (const agent of roster.agents) {
      if (agentSidebarKey(agentOwner(agent)) !== ownerKey) {
        continue
      }

      const list = roster.sessionsByAgent.get(agentKey(agent)) ?? []
      const fresh = pendingProjectClaimCandidate(list, pendingProjectNewChat.baselineIds)

      if (fresh) {
        claimPendingPortalProjectSession(pendingProjectNewChat.owner, fresh.id)
        break
      }
    }
  }, [all, backendSupport, pendingProjectNewChat, roster, selectedStoredSessionId])
  const botModeLoaded = useBotModeLoaded()
  useEffect(() => {
    if (!sectionsEl || typeof ResizeObserver === 'undefined') {
      return
    }

    const findAgentsScroll = () =>
      sectionsEl.querySelector<HTMLElement>('[data-slot="agent-section"] .portal-section-scroll')

    const update = () => {
      const agentsScroll = findAgentsScroll()
      let screenPx = 0

      for (const screen of sectionsEl.querySelectorAll<HTMLElement>(
        '[data-slot="agent-screen-row"], .portal-agent-screen'
      )) {
        screenPx += Math.round(screen.getBoundingClientRect().height)
      }

      const next = {
        agentsViewportHeight: agentsScroll ? Math.round(agentsScroll.clientHeight) : 0,
        screenChromePx: screenPx,
        sectionsHeight: Math.round(sectionsEl.clientHeight)
      }
      setLayoutMetrics(prev =>
        Math.abs(prev.sectionsHeight - next.sectionsHeight) >= 8 ||
        Math.abs(prev.agentsViewportHeight - next.agentsViewportHeight) >= 8 ||
        Math.abs(prev.screenChromePx - next.screenChromePx) >= 8
          ? next
          : prev
      )
    }

    update()
    const observer = new ResizeObserver(update)
    observer.observe(sectionsEl)
    const agentsScroll = findAgentsScroll()

    if (agentsScroll) {
      observer.observe(agentsScroll)
    }

    return () => observer.disconnect()
  }, [agents.agents.length, botModeLoaded, pinned.length, sectionsEl])
  const searching = Boolean(query.trim())
  // Nothing in flight: a settled list may show its empty notes.
  const quiet = !loading && !search.pending && !search.failed
  const settled = quiet && rows.length === 0
  const Layout = !searching && !showArchived && view?.group ? view.render : undefined
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const needle = query.trim().toLowerCase()

  const pins = renderPins(sidebar, searching, pinnedAgentLabel, detail)
  const sections = (groups?: GroupChatMatches) => {
    const nothingFound =
      searching &&
      settled &&
      pinned.length === 0 &&
      !agents.agents.some(agent => agent.label.toLowerCase().includes(needle)) &&
      !(groups && groups.rooms.length + groups.names.length > 0)

    // An empty Group chats leaves no section behind: New group chat moves up to the Agents header
    // so the first one is still a click away (HADESK-132).
    const noGroupChats = !searching && groups && groups.rooms.length + groups.names.length === 0

    const { backendOwnersByAgent, resolvedProjectsByAgent } = agentChats
    const dynamicLimits = buildAgentChatLimits(agentChats, {
      agentsViewportHeight: layoutMetrics.agentsViewportHeight,
      compact: compactDensity,
      groupRows: groups ? groups.rooms.length + groups.names.length : 0,
      pinnedRows: pinned.length,
      screenChromePx: layoutMetrics.screenChromePx,
      sectionsHeight: layoutMetrics.sectionsHeight
    })
    return (
      <>
        {nothingFound && (
          <p className="portal-sidebar-empty" role="status">
            {t.sidebar.noMatch(query)}
          </p>
        )}
        <div
          aria-busy={snapshotRefreshing || undefined}
          className="portal-sidebar-sections"
          data-custom-layout={Layout ? true : undefined}
          hidden={nothingFound}
          onKeyDown={moveRowFocus}
          ref={setSectionsEl}
        >
          {Layout ? (
            <Layout
              pinned={pins}
              pinnedCount={pinned.length}
              pinnedOpen={pinsOpen}
              sections={
                new Map(
                  Array.from(buckets, ([key, { items, list }]) => [
                    key,
                    {
                      items,
                      rows: (
                        <FocusedSessionList
                          {...shared}
                          detail={detail}
                          renderAction={view?.renderAction}
                          section={key}
                          sessions={sortPortalSessions(list, ordering, dotStates)}
                        />
                      )
                    }
                  ])
                )
              }
              settled={quiet && ![error, loadingMore, snapshotRefreshing, filtering].some(Boolean)}
            />
          ) : (
            pins
          )}
          {groups && <PortalGroupChats matches={groups} />}
          <SimplifiedAgentList
            agents={agents}
            allSessions={all}
            expanded={expanded}
            filtering={statusOrArchivedFiltering}
            hasMore={agentHasMore}
            headerAction={noGroupChats ? <PortalNewGroupChatAction variant="chat-plus" /> : undefined}
            hideMessaging={hideMessaging}
            onNewSessionSplit={props.onNewSessionSplit}
            onResumeSession={shared.onResumeSession}
            onToggle={(id, open) => setExpanded(current => ({ ...current, [id]: !open }))}
            pinnedKeys={listedAbove}
            query={query}
            renderSessions={(sessions, agent) => {
              const owner = agentOwner(agent)
              const key = agentSidebarKey(owner)
              const extraChats = extraChatsByAgent[key] ?? 0
              const baseLimit = dynamicLimits[key] ?? AGENT_CHAT_CAP
              const agentProjects = agentPortalProjectsFor(allProjects, owner)
              // A resting agent list leaves pinned chats to the Pinned section above it, so its
              // rows and its cap count unpinned chats only; a search still lists every match.
              const listedSessions = searching ? sessions : sessions.filter(row => !listedAbove.has(sessionRowKey(row)))
              const ordered = sortPortalSessions(listedSessions, ordering, dotStates, chatOrder[key])
              const backendSupportsProjectId = ownerSupportsProjectMembership(owner, sessions, backendSupport)
              const resolvedMap = resolvedProjectsByAgent.get(agentKey(agent))
              const backendOwnerMap = backendOwnersByAgent.get(agentKey(agent))
              const allAgentSessionsById = new Map(
                sessions.filter(row => !row.provisional).map(row => [row.id, row])
              )
              const { draftsByProject, loadedByProject, looseSessions } = showArchived
                ? { draftsByProject: new Map<string, typeof ordered>(), loadedByProject: new Map<string, typeof ordered>(), looseSessions: ordered }
                : bucketAgentSessions(ordered, {
                    agentProjects,
                    backendOwnerMap,
                    backendSupportsProjectId,
                    draftsLoose: searching || statusOrArchivedFiltering,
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
                    archivedIds: archivedSessionIds,
                    backendEntry: portalProjectSessionsEntry(
                      project,
                      owner,
                      projectSessionsCache,
                      localProjectSessions
                    ),
                    backendOwnerMap,
                    backendSupportsProjectId,
                    filtering: statusOrArchivedFiltering,
                    filterSession: filterProjectRow,
                    isPinned: (id, row) => isOwnerSessionPinned(listedAbove, owner, id, row),
                    loadedProjectSessions: loadedByProject.get(project.id) ?? [],
                    optimisticMap,
                    owner,
                    project,
                    removedIds: removedSessionIds,
                    searching
                  })
                  const sortedProjectSessions = sortPortalSessions(view.sessions, ordering, dotStates, chatOrder[key])
                  sessionsByProject.set(project.id, [...(draftsByProject.get(project.id) ?? []), ...sortedProjectSessions])
                  projectCounts.set(project.id, view.count)
                  projectHasMore.set(project.id, view.hasMore)
                  projectHydrated.set(project.id, view.hydrated)
                  projectLoading.set(project.id, view.loading)
                  projectLoadingMore.set(project.id, view.loadingMore)
                  projectFailed.set(project.id, view.failed)
                }
              }

              const allAgentSessionIds =
                allSessionIdsByOwner.get(ownerBucketKey(owner.connectionId, owner.profile)) ?? NO_SESSION_IDS
              // Provisional rows sit outside the stored-chat cap, so Show more / Load more steps
              // measure stored top-level clusters only.
              const looseClusterCount = countPortalTopLevelClusters(looseSessions.filter(row => !row.provisional))

              return (
                <div className="portal-agent-sessions">
                  {!showArchived && (
                    <PortalAgentProjects
                      agent={agent}
                      allAgentSessionIds={allAgentSessionIds}
                      gatewayOpen={gatewayState === 'open'}
                      onNewSessionSplit={props.onNewSessionSplit}
                      owner={owner}
                      projectCounts={projectCounts}
                      projectFailed={projectFailed}
                      projectHasMore={projectHasMore}
                      projectHydrated={projectHydrated}
                      projectLoading={projectLoading}
                      projectLoadingMore={projectLoadingMore}
                      projects={agentProjects.projects}
                      renderChats={(projectChats, worktreeTags) => (
                        <FocusedSessionList
                          {...shared}
                          branchTags={worktreeTags}
                          searching={searching}
                          sessions={projectChats}
                        />
                      )}
                      searching={searching || statusOrArchivedFiltering}
                      sessionsByProject={sessionsByProject}
                    />
                  )}
                  <FocusedSessionList
                    {...shared}
                    cap={{
                      extra: extraChats,
                      limit: baseLimit,
                      loadMore: agentLoadMore({
                        baseLimit,
                        hasMore: agentHasMore(agent),
                        key,
                        loaded: looseClusterCount,
                        loading: loading || loadingMore,
                        loadMore,
                        setExtraChats: setExtraChatsByAgent
                      }),
                      showAll: false,
                      onShowLess: () =>
                        setExtraChatsByAgent(current => {
                          const { [key]: _dropped, ...rest } = current

                          return rest
                        }),
                      onShowMore: () =>
                        setExtraChatsByAgent(current => {
                          const remaining = Math.max(0, looseClusterCount - (baseLimit + (current[key] ?? 0)))

                          return { ...current, [key]: (current[key] ?? 0) + computeShowMoreStep(remaining) }
                        }),
                      onToggle: () =>
                        setExtraChatsByAgent(current =>
                          (current[key] ?? 0) > 0
                            ? Object.fromEntries(Object.entries(current).filter(([k]) => k !== key))
                            : {
                                ...current,
                                [key]: Math.max(
                                  looseClusterCount - baseLimit,
                                  computeShowMoreStep(looseClusterCount - baseLimit)
                                )
                              }
                        )
                    }}
                    onReorder={
                      ordering === 'updated' || ordering === 'manual'
                        ? rows => setAgentChatOrder(owner, arrangeAgentChats(rows))
                        : undefined
                    }
                    sessions={looseSessions}
                  />
                </div>
              )
            }}
            revealSession={revealSession}
            view={view}
          />
        </div>
      </>
    )
  }

  return (
    <Sidebar className="portal-sidebar" collapsible="none" data-tour="sessions-sidebar">
      <SidebarContent className="portal-sidebar-content">
        <SessionViewContext.Provider value={{ view, agents: owners }}>
          <PortalSidebarHead search={searchBox} />
          {/* One slot under the header: New chat's row, or the search field in its place while it is
            out — never both, so the sections below keep their place when search opens (HADESK-53).
            SimplifiedNewSession stays mounted (`hidden`) so its `session.new` agent claim survives
            while search is open (HADESK-78). */}
          {searchBox.open && (
            <PortalSidebarSearchField onChange={setQuery} pending={search.pending} query={query} search={searchBox} />
          )}
          <SimplifiedNewSession
            hidden={searchBox.open}
            onFallback={() => {
              $newChatProfile.set(null)
              props.onNavigate({
                id: 'new-session',
                label: t.sidebar.nav['new-session'],
                action: 'new-session',
                icon: () => null,
                keybindActionId: 'session.new'
              })
            }}
            onSplit={props.onNewSessionSplit}
            sessions={all}
          />
          <SidebarStorageCorruptNotice />
          <PortalActiveFilterBar />
        </SessionViewContext.Provider>
        {search.failed && (
          <p className="text-[length:var(--portal-type-meta-size)] text-destructive" role="alert">
            {t.errors.genericFailure}
          </p>
        )}
        {botModeLoaded ? <BotModeGroupChats query={query}>{sections}</BotModeGroupChats> : sections()}
        <PortalSidebarListStates
          empty={!searching && settled && !Layout}
          error={Boolean(error)}
          filtering={filtering}
          onRetry={() => void props.onRetrySessions()}
          pendingSearch={searching && search.pending}
          showSkeletons={loading && rows.length === 0 && (showArchived || all.length === 0)}
        />
      </SidebarContent>
      <ProjectDialog />
      <PortalCreateProjectDialog />
      {botModeLoaded && <PortalBotAgentDialogs />}
      {/* One mount for the whole app. The header of WorktreeDialog tells why. */}
      <WorktreeDialog />
      <CreateAccountCard />
      <UsageStatsCard />
      <PortalSidebarLiveRegion sessions={all} />
      <PortalSubagentPopoverHost />
    </Sidebar>
  )
}
