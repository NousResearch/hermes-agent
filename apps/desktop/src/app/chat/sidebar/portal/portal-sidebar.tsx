import './portal-sidebar.css'
import './portal-sidebar-indicators.css'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type FocusEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { $sessionTileDragging } from '@/components/pane-shell/tree/store'
import { Sidebar, SidebarContent } from '@/components/ui/sidebar'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { useListKeeper, useMapKeeper, useObjectKeeper } from '@/lib/keep-identical'
import { forkParentId } from '@/lib/session-branch-tree'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $portalAgentChatExpansion,
  $portalAgentChatOrder,
  agentSidebarKey,
  type AgentSidebarOwner
} from '@/store/agent-sidebar-preferences'
import { $activeConnectionId } from '@/store/connections'
import { setPinnedSessionOrder } from '@/store/layout'
import { $portalDensity } from '@/store/portal-density'
import { backendProjectOwnerMapForAgent } from '@/store/portal-project-owner-map'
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
  claimPendingPortalProjectSession,
  clearPendingPortalProjectNewChat,
  markPendingPortalProjectLeftArmed,
  mergePortalProjectView,
  ownerSupportsProjectMembership,
  pendingProjectClaimCandidate,
  type PortalLocalProjectReads,
  portalOptimisticKey,
  type PortalProjectBackendSessions,
  portalProjectCacheKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'
import { $activeGatewayProfile, $newChatProfile } from '@/store/profile'
import { refreshProjectTree, scanAndRecordRepos } from '@/store/projects'
import { $gatewayState, $selectedStoredSessionId, knownSessionOwner, sessionPinId } from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import { $sidebarSnapshotRefreshing } from '@/store/sidebar-snapshot'
import { trackGlassRail } from '@/store/translucency'

import type { ChatSidebar } from '../index'
import { ProjectDialog } from '../project-dialog'
import { WorktreeDialog } from '../projects/worktree-dialog'
import { $sessionListPinDragging } from '../reorderable-list'
import { moveRowFocus } from '../row-focus'
import { SidebarLoadErrorState, SidebarSessionSkeletons, SidebarStorageCorruptNotice } from '../section-states'
import { SimplifiedAgentList } from '../simplified-agent-list'
import { useBotModeLoaded } from '../simplified-bot-chat-row'
import { SimplifiedNewSession } from '../simplified-new-session'
import { SimplifiedPinnedSessions } from '../simplified-pinned-sessions'
import { sessionRowKey } from '../simplified-session-identity'
import { useAgentSidebar } from '../use-agent-sidebar'
import { useSidebarMessagingViewMetric } from '../use-sidebar-messaging'
import { agentKey, agentOwner, sessionAgentKey, sessionAgentLabeler, type SimplifiedAgent } from '../use-simplified-agents'

import { AGENT_CHAT_CAP, computeAgentChatLimits } from './agent-chat-cap'
import type { TurnActivity, TurnRank } from './agent-chat-order'
import { CreateAccountCard } from './create-account-card'
import { AgentSessions, isOwnerSessionPinned } from './portal-agent-sessions'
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
import { sortPortalSessions } from './portal-session-filter'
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
const NO_PROJECT_PAGES = Object.freeze({})
const NO_TURNS: TurnActivity = new Map()

/** Each agent's own pages of a cache keyed by agent and project. */
function pagesByAgent<Page>(
  agents: readonly SimplifiedAgent[],
  allProjects: ReturnType<typeof $portalAgentProjects.get>,
  cache: Readonly<Record<string, Page>>
): ReadonlyMap<string, Record<string, Page>> {
  const byAgent = new Map<string, Record<string, Page>>()

  for (const agent of agents) {
    const owner = agentOwner(agent)
    const pages: Record<string, Page> = {}

    for (const { id } of agentPortalProjectsFor(allProjects, owner).projects) {
      const cacheKey = portalProjectCacheKey(owner, id)
      const page = cache[cacheKey]

      if (page !== undefined) {
        pages[cacheKey] = page
      }
    }

    byAgent.set(agentSidebarKey(owner), pages)
  }

  return byAgent
}

/** The running chats each agent ranks by their turn. */
function turnsByAgent(turns: TurnActivity | undefined, owner: null | string) {
  const byAgent = new Map<string, Map<SessionInfo, TurnRank>>()

  for (const [row, rank] of turns ?? NO_TURNS) {
    const key = sessionAgentKey(row, owner)
    byAgent.set(key, (byAgent.get(key) ?? new Map<SessionInfo, TurnRank>()).set(row, rank))
  }

  return byAgent
}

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

function resolveAgentProjectSessions(
  agentProjects: ReturnType<typeof agentPortalProjectsFor>,
  agentSessions: readonly SessionInfo[],
  backendOwnerMap?: ReadonlyMap<string, string>,
  options?: {
    backendSupportsProjectId?: boolean
    optimisticMap?: Readonly<Record<string, string | null | undefined>>
    owner?: AgentSidebarOwner
  }
): { looseCount: number; map: Map<string, string | null> } {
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

  const loose: SessionInfo[] = []

  for (const row of agentSessions) {
    let pid = map.get(row.id) ?? null

    if (!pid && row.project_id !== '') {
      const parentId = forkParentId(row)
      const inherited = parentId ? byId.get(parentId) : undefined

      if (inherited) {
        pid = inherited
        map.set(row.id, inherited)
      }
    }

    if (!pid) {
      loose.push(row)
    }
  }

  return { looseCount: countPortalTopLevelClusters(loose), map }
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
  /** Chats the Pinned section owns: an agent's resting list, and its cap, leaves them out. */
  pinnedKeys: ReadonlySet<string>
}) {
  const machineIds = new Set(params.agents.agents.map(a => a.connectionId))
  const openAgents: { connectionId: null | string; count: number; key: string; profile: string; showAll: boolean }[] = []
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
    // Pinned chats live in the Pinned section alone: they never spend an agent's rows or its cap.
    const agentSessions = rawAgentSessions.filter(row => !params.pinnedKeys.has(sessionRowKey(row)))
    const resolved = resolveAgentProjectSessions(agentProjects, agentSessions, backendOwnerMap, {
      backendSupportsProjectId,
      optimisticMap: params.optimisticMap,
      owner
    })
    resolvedProjectsByAgent.set(agentKey(agent), resolved.map)

    if (!isOpen) {
      collapsedAgentCount += 1
      continue
    }

    provisionalRowsOverhead += agentRows.length - rawAgentSessions.length

    const projectCounts = new Map<string, number>()
    // Only an expanded project's chats take rows, so only those are counted here.
    const expandedList = activePortalProjects(agentProjects.projects).filter(p => params.expandedProjects[p.id])
    const loadedByProject = new Map(expandedList.map(project => [project.id, [] as SessionInfo[]]))

    if (expandedList.length) {
      for (const row of agentSessions) {
        loadedByProject.get(resolved.map.get(row.id) ?? '')?.push(row)
      }
    }

    for (const project of expandedList) {
      const loaded = loadedByProject.get(project.id) ?? []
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
      resolved.map,
      projectCounts
    )
    openAgents.push({
      connectionId: agent.connectionId,
      count: resolved.looseCount,
      key,
      profile: agent.profile,
      showAll: false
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
    activeConnection: string | null
    activeProfile: string | null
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
    openAgents: measured.openAgents.map(({ connectionId, profile, ...agent }) => ({
      ...agent,
      active: connectionId === layout.activeConnection && profile === layout.activeProfile
    })),
    pinnedRows: layout.pinnedRows
  })
}

export function PortalSidebar(props: ComponentProps<typeof ChatSidebar>) {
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
  const {
    t,
    all,
    query,
    setQuery,
    search,
    rows,
    shared,
    agents,
    expanded,
    setExpanded,
    revealSession,
    loading,
    error,
    loadingMore,
    loadMore,
    resumePinned,
    ordering,
    turnActivity,
    statusFilter,
    showArchived,
    hideMessaging,
    dotStates,
    filtering,
    statusOrArchivedFiltering,
    pinned,
    agentHasMore
  } = useAgentSidebar(props)
  useSidebarMessagingViewMetric()

  const canOrderPins = ordering === 'updated' || ordering === 'manual'
  const searchBox = usePortalSidebarSearch(setQuery)
  const [sectionsEl, setSectionsEl] = useState<HTMLDivElement | null>(null)
  const [layoutMetrics, setLayoutMetrics] = useState({ agentsViewportHeight: 0, screenChromePx: 0, sectionsHeight: 0 })
  const chatOrder = useStore($portalAgentChatOrder)
  const compactDensity = useStore($portalDensity) === 'compact'
  const pinnedAgentLabel = useMemo(() => sessionAgentLabeler(agents.agents, agents.owner), [agents])
  const chatExpansion = useStore($portalAgentChatExpansion)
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
  const keepOwners = useMapKeeper<string, string>()
  const keepResolved = useMapKeeper<string, string | null>()
  const keepTurns = useMapKeeper<SessionInfo, TurnRank>()
  const keepPages = useObjectKeeper<Record<string, PortalProjectBackendSessions>>()
  const keepLocalPages = useObjectKeeper<Record<string, PortalLocalProjectReads>>()
  const keepIds = useListKeeper<string>()
  const projectSessionsByAgent = useMemo(
    () => keepPages(pagesByAgent(agents.agents, allProjects, projectSessionsCache)),
    [agents.agents, allProjects, keepPages, projectSessionsCache]
  )
  const localProjectSessionsByAgent = useMemo(
    () => keepLocalPages(pagesByAgent(agents.agents, allProjects, localProjectSessions)),
    [agents.agents, allProjects, keepLocalPages, localProjectSessions]
  )
  const turnActivityByAgent = useMemo(
    () => keepTurns(turnsByAgent(turnActivity, agents.owner)),
    [agents.owner, keepTurns, turnActivity]
  )
  const agentChats = useMemo(
    () =>
      measureAgentChats({
        agents,
        allProjects,
        archivedIds: archivedSessionIds,
        backendSupport,
        expanded,
        expandedProjects,
        localProjectSessions,
        optimisticMap,
        pinnedKeys: shared.pinnedIds,
        projectSessionsCache,
        removedIds: removedSessionIds
      }),
    [
      agents,
      allProjects,
      archivedSessionIds,
      backendSupport,
      expanded,
      expandedProjects,
      localProjectSessions,
      optimisticMap,
      shared.pinnedIds,
      projectSessionsCache,
      removedSessionIds
    ]
  )
  const backendOwnersByAgent = useMemo(() => keepOwners(agentChats.backendOwnersByAgent), [agentChats, keepOwners])
  const resolvedProjectsByAgent = useMemo(
    () => keepResolved(agentChats.resolvedProjectsByAgent),
    [agentChats, keepResolved]
  )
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

    return keepIds(byOwner)
  }, [all, keepIds])
  useSyncPortalBackendProjects(gatewayState, agents.agents, agents.sessionsByAgent, activeConnection, activeProfile)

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

    for (const agent of agents.agents) {
      if (agentSidebarKey(agentOwner(agent)) !== ownerKey) {
        continue
      }

      const list = agents.sessionsByAgent.get(agentKey(agent)) ?? []
      const fresh = pendingProjectClaimCandidate(list, pendingProjectNewChat.baselineIds)

      if (fresh) {
        claimPendingPortalProjectSession(pendingProjectNewChat.owner, fresh.id)
        break
      }
    }
  }, [agents, all, backendSupport, pendingProjectNewChat, selectedStoredSessionId])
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
  const needle = query.trim().toLowerCase()

  // A search answers from every section: chats (pinned or under an agent), agents by name, and
  // group chats; only when none of them holds a match does it say so.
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

    const dynamicLimits = buildAgentChatLimits(agentChats, {
      activeConnection,
      activeProfile,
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
          hidden={nothingFound}
          onKeyDown={moveRowFocus}
          ref={setSectionsEl}
        >
          {pinned.length > 0 ? (
            <SimplifiedPinnedSessions
              {...shared}
              agentLabel={pinnedAgentLabel}
              onReorder={canOrderPins ? rows => setPinnedSessionOrder(rows.map(row => sessionPinId(row))) : undefined}
              onResumeSession={resumePinned}
              sessions={canOrderPins ? pinned : sortPortalSessions(pinned, ordering, dotStates)}
              turnActivity={turnActivity}
            />
          ) : (
            !searching && !statusOrArchivedFiltering && <PortalPinnedShelf />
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
            pinnedKeys={shared.pinnedIds}
            query={query}
            renderSessions={(sessions, agent) => {
              const owner = agentOwner(agent)
              const key = agentSidebarKey(owner)

              return (
                <AgentSessions
                  agent={agent}
                  agentProjects={agentPortalProjectsFor(allProjects, owner)}
                  agentRoster={agents.agents}
                  allAgentSessionIds={
                    allSessionIdsByOwner.get(ownerBucketKey(owner.connectionId, owner.profile)) ?? NO_SESSION_IDS
                  }
                  archivedIds={archivedSessionIds}
                  backendOwnerMap={backendOwnersByAgent.get(key)}
                  backendSupportsProjectId={ownerSupportsProjectMembership(owner, sessions, backendSupport)}
                  baseLimit={dynamicLimits[key] ?? AGENT_CHAT_CAP}
                  chatOrder={chatOrder[key]}
                  dotStates={dotStates}
                  extraChats={chatExpansion[key]?.extra ?? 0}
                  filtering={statusOrArchivedFiltering}
                  gatewayOpen={gatewayState === 'open'}
                  hasMore={agentHasMore(agent)}
                  hideMessaging={hideMessaging}
                  list={shared}
                  loadingMore={loading || loadingMore}
                  loadMore={loadMore}
                  localProjectSessions={localProjectSessionsByAgent.get(key) ?? NO_PROJECT_PAGES}
                  onNewSessionSplit={props.onNewSessionSplit}
                  optimisticMap={optimisticMap}
                  ordering={ordering}
                  projectSessions={projectSessionsByAgent.get(key) ?? NO_PROJECT_PAGES}
                  removedIds={removedSessionIds}
                  resolvedMap={resolvedProjectsByAgent.get(key)}
                  sessions={sessions}
                  showArchived={showArchived}
                  statusFilter={statusFilter}
                  turnActivity={turnActivity && (turnActivityByAgent.get(key) ?? NO_TURNS)}
                />
              )
            }}
            revealSession={revealSession}
          />
        </div>
      </>
    )
  }

  const focusedItemRef = useRef<HTMLElement | null>(null)
  const focusedRowRef = useRef<HTMLElement | null>(null)

  const clearSidebarFocusAttrs = useCallback(() => {
    focusedItemRef.current?.removeAttribute('data-focus-visible-within')
    focusedItemRef.current = null
    focusedRowRef.current?.removeAttribute('data-open-focus-visible')
    focusedRowRef.current = null
  }, [])

  const handleSidebarFocus = useCallback(
    (event: FocusEvent<HTMLDivElement>) => {
      clearSidebarFocusAttrs()

      const target = event.target

      if (!(target instanceof Element)) {
        return
      }

      let isFocusVisible = false

      try {
        isFocusVisible = target.matches(':focus-visible')
      } catch {
        isFocusVisible = false
      }

      if (!isFocusVisible) {
        return
      }

      const item = target.closest<HTMLElement>('.portal-session-item')

      if (item) {
        item.setAttribute('data-focus-visible-within', '')
        focusedItemRef.current = item
      }

      if (target.matches('.portal-session-open')) {
        const row = target.closest<HTMLElement>('.portal-session-row')

        if (row) {
          row.setAttribute('data-open-focus-visible', '')
          focusedRowRef.current = row
        }
      }
    },
    [clearSidebarFocusAttrs]
  )

  const handleSidebarBlur = useCallback(
    (event: FocusEvent<HTMLDivElement>) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
        clearSidebarFocusAttrs()
      }
    },
    [clearSidebarFocusAttrs]
  )

  useEffect(() => clearSidebarFocusAttrs, [clearSidebarFocusAttrs])

  return (
    <Sidebar
      className="portal-sidebar"
      collapsible="none"
      data-tour="sessions-sidebar"
      onBlur={handleSidebarBlur}
      onFocus={handleSidebarFocus}
      ref={trackGlassRail}
    >
      <SidebarContent className="portal-sidebar-content">
        <PortalSidebarHead
          onMarkedRead={read => read.forEach(row => search.saveUnread(row, false))}
          search={searchBox}
        />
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
        {search.failed && (
          <p className="text-[length:var(--portal-type-meta-size)] text-destructive" role="alert">
            {t.errors.genericFailure}
          </p>
        )}
        {botModeLoaded ? <BotModeGroupChats query={query}>{sections}</BotModeGroupChats> : sections()}
        <PortalSidebarListStates
          empty={!searching && settled}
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
