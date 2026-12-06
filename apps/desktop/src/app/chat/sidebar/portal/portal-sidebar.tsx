import './portal-sidebar.css'
import './portal-sidebar-indicators.css'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type Dispatch,
  type KeyboardEvent,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useState
} from 'react'

import { $sessionTileDragging } from '@/components/pane-shell/tree/store'
import { Sidebar, SidebarContent } from '@/components/ui/sidebar'
import { useI18n } from '@/i18n'
import {
  $portalAgentChatOrder,
  agentSidebarKey,
  type AgentSidebarOwner,
  setAgentChatOrder
} from '@/store/agent-sidebar-preferences'
import { $activeConnectionId } from '@/store/connections'
import { setPinnedSessionOrder } from '@/store/layout'
import { $projectsChangeTick, $sessionsChangeTick } from '@/store/live-sync'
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
  observePortalBackendSessionsSupport,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'
import { syncPortalAgentProjects } from '@/store/portal-projects-sync'
import { $activeGatewayProfile, $newChatProfile } from '@/store/profile'
import { $projects, $projectTree, refreshProjectTree } from '@/store/projects'
import { $gatewayState, $selectedStoredSessionId, knownSessionOwner, sessionPinId } from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'
import { $sidebarSnapshotRefreshing } from '@/store/sidebar-snapshot'

import type { ChatSidebar } from '../index'
import { ProjectDialog } from '../project-dialog'
import { WorktreeDialog } from '../projects/worktree-dialog'
import { $sessionListPinDragging } from '../reorderable-list'
import { RowSelectionBatchBar, type SelectionRow, useRowSelectionBatchActions } from '../row-batch-actions'
import { SidebarLoadErrorState, SidebarSessionSkeletons, SidebarStorageCorruptNotice } from '../section-states'
import { RowSelectionBatchActionsContext } from '../session-actions-menu'
import { SimplifiedAgentList } from '../simplified-agent-list'
import { useBotModeLoaded } from '../simplified-bot-chat-row'
import { SimplifiedNewSession } from '../simplified-new-session'
import { SimplifiedPinnedSessions } from '../simplified-pinned-sessions'
import { sessionRowKey } from '../simplified-session-identity'
import { type SessionListCap, SimplifiedSessionList } from '../simplified-session-list'
import { useAgentSidebar } from '../use-agent-sidebar'
import { agentKey, agentOwner, sessionAgentLabeler } from '../use-simplified-agents'

import { AGENT_CHAT_CAP, AGENT_CHAT_STEP, computeAgentChatLimits, computeShowMoreStep } from './agent-chat-cap'
import { arrangeAgentChats } from './agent-chat-order'
import { CreateAccountCard } from './create-account-card'
import { PortalAgentProjects } from './portal-agent-projects'
import { PortalBotAgentDialogs } from './portal-bot-agent-items'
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

/** The owner pair an agent card filters its machine's sessions by: connection and served profile. */
function ownerBucketKey(connectionId: string | null | undefined, profile: string | null | undefined): string {
  return JSON.stringify([connectionId ?? null, profile || 'default'])
}

/** Shared empty list: a machine with no chats keeps one reference across renders. */
const NO_SESSION_IDS: readonly string[] = []

const ROW_STEP: Record<string, (index: number, count: number) => number> = {
  ArrowDown: (index, count) => Math.min(index + 1, count - 1),
  ArrowUp: index => Math.max(index - 1, 0),
  Home: () => 0,
  End: (_, count) => count - 1
}

/** Arrow keys walk the visible rows (sections, machines, agents, chats); Tab still reaches row actions. */
export function moveRowFocus(event: KeyboardEvent<HTMLElement>) {
  const step = ROW_STEP[event.key]
  const target = event.target as HTMLElement

  if (!step || target.dataset.slot !== 'row-button') {
    return
  }

  const rows = [...event.currentTarget.querySelectorAll<HTMLElement>('[data-slot="row-button"]')].filter(
    row => !row.closest('[hidden], [inert]')
  )

  const next = rows[step(rows.indexOf(target), rows.length)]

  if (next && next !== target) {
    event.preventDefault()
    next.focus()
  }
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

function resolveAgentProjectSessions(
  agentProjects: ReturnType<typeof agentPortalProjectsFor>,
  agentSessions: readonly { id: string; cwd?: string | null; project_id?: string | null }[],
  backendOwnerMap?: ReadonlyMap<string, string>,
  options?: {
    backendSupportsProjectId?: boolean
    optimisticMap?: Readonly<Record<string, string | null | undefined>>
    owner?: AgentSidebarOwner
  }
): { looseCount: number; map: Map<string, string | null> } {
  const map = new Map<string, string | null>()
  let looseCount = 0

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

    if (!pid) {
      looseCount += 1
    }
  }

  return { looseCount, map }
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

function buildAgentChatLimits(params: {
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
  sectionsHeight: number
  agentsViewportHeight: number
  screenChromePx: number
  compact: boolean
  groupRows: number
  pinnedRows: number
  /** Chats the Pinned section owns: an agent's resting list, and its cap, leaves them out. */
  pinnedKeys: ReadonlySet<string>
}) {
  const machineIds = new Set(params.agents.agents.map(a => a.connectionId))
  const openAgents: { key: string; count: number; showAll: boolean; active: boolean }[] = []
  const resolvedProjectsByAgent = new Map<string, Map<string, string | null>>()
  const backendOwnersByAgent = new Map<string, Map<string, string>>()
  let collapsedAgentCount = 0
  let projectRowsOverhead = 0

  for (const agent of params.agents.agents) {
    const isOpen = params.expanded[agentKey(agent)] ?? true
    const owner = agentOwner(agent)
    const key = agentSidebarKey(owner)
    const agentProjects = agentPortalProjectsFor(params.allProjects, owner)
    const validProjectIds = new Set(agentProjects.projects.filter(p => !p.archived).map(project => project.id))
    const backendOwnerMap = backendProjectOwnerMapForAgent(params.projectSessionsCache, owner, validProjectIds)
    backendOwnersByAgent.set(agentKey(agent), backendOwnerMap)
    const rawAgentSessions = params.agents.sessionsByAgent.get(agentKey(agent)) ?? []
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

    const projectCounts = new Map<string, number>()

    for (const project of agentProjects.projects) {
      const loaded = agentSessions.filter(row => resolved.map.get(row.id) === project.id)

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
      key,
      count: resolved.looseCount,
      showAll: false,
      active: agent.connectionId === params.activeConnection && agent.profile === params.activeProfile
    })
  }

  const projectPx = projectRowsOverhead * (params.compact ? 32 : 40)

  const dynamicLimits = computeAgentChatLimits({
    agentsViewportHeight: params.agentsViewportHeight > 0 ? Math.max(0, params.agentsViewportHeight - projectPx) : 0,
    availableHeight: Math.max(0, params.sectionsHeight - projectPx),
    collapsedAgentCount,
    compact: params.compact,
    extraChromePx: params.screenChromePx,
    groupRows: params.groupRows,
    machineCount: machineIds.size,
    openAgents,
    pinnedRows: params.pinnedRows
  })

  return { backendOwnersByAgent, dynamicLimits, resolvedProjectsByAgent }
}

const LIVE_TICK_COALESCE_MS = 800

/** Sync backend `projects.db` records into `$portalAgentProjects` for every visible agent and
 *  re-sync on coalesced live `sessions.changed` / `projects.changed` ticks so secondary devices
 *  pick up cross-device project filings without storming `build_tree` during streaming. */
function useSyncPortalBackendProjects(
  gatewayState: string,
  agents: readonly { connectionId: null | string; profile: string; targetProfile?: string }[],
  sessionsByAgent: ReadonlyMap<string, readonly { project_id?: null | string }[]>,
  activeConnection: null | string,
  activeProfile: string
) {
  const activeBackendProjects = useStore($projects)
  const sessionsTick = useStore($sessionsChangeTick)
  const projectsTick = useStore($projectsChangeTick)
  const agentSyncKeys = agents.map(agent => agentSidebarKey(agentOwner(agent))).join('|')

  useEffect(() => {
    for (const agent of agents) {
      const owner = agentOwner(agent)
      const rows = sessionsByAgent.get(agentKey(agent as Parameters<typeof agentKey>[0]))

      if (rows && rows.length > 0) {
        observePortalBackendSessionsSupport(owner, rows)
      }
    }
  }, [agents, sessionsByAgent])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    const seen = new Set<string>()

    for (const agent of agents) {
      const owner = agentOwner(agent)
      const key = agentSidebarKey(owner)

      if (!seen.has(key)) {
        seen.add(key)
        void syncPortalAgentProjects(owner)
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `agentSyncKeys` tracks the exact agent identity set.
  }, [agentSyncKeys, gatewayState])

  useEffect(() => {
    if (gatewayState !== 'open' || (sessionsTick === 0 && projectsTick === 0)) {
      return
    }

    const timer = window.setTimeout(() => {
      const seen = new Set<string>()

      for (const agent of agents) {
        const owner = agentOwner(agent)
        const key = agentSidebarKey(owner)

        if (!seen.has(key)) {
          seen.add(key)
          void syncPortalAgentProjects(owner)
        }
      }
    }, LIVE_TICK_COALESCE_MS)

    return () => window.clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `agentSyncKeys` scopes tick refreshes to visible agents.
  }, [agentSyncKeys, gatewayState, projectsTick, sessionsTick])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    void syncPortalAgentProjects({ connectionId: activeConnection ?? null, profile: activeProfile || 'default' })
  }, [activeBackendProjects, activeConnection, activeProfile, gatewayState])
}

export function PortalSidebar(props: ComponentProps<typeof ChatSidebar>) {
  const gatewayState = useStore($gatewayState)
  const snapshotRefreshing = useStore($sidebarSnapshotRefreshing)

  // Warm registered Projects once connected so the composer project picker, Cmd+K,
  // and Move-to-project menu show real projects on first click without blocking boot.
  useEffect(() => {
    if (gatewayState !== 'open' || $projectTree.get().length > 0) {
      return
    }

    const timer = window.setTimeout(() => void refreshProjectTree(), 1_200)

    return () => window.clearTimeout(timer)
  }, [gatewayState])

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
    statusFilter,
    showArchived,
    dotStates,
    filtering,
    pinned,
    agentHasMore
  } = useAgentSidebar(props)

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
  const archivedSessionIds = new Set(archivedSessions.map(row => row.id))
  const pendingProjectNewChat = useStore($pendingPortalProjectForNewChat)
  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const activeConnection = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)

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
      const fresh = list.find(row => row.id && !pendingProjectNewChat.baselineIds.has(row.id))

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
  // Multi-selection (⇧/⌘ clicks on rows — shared atom with the classic
  // sidebar). The rows own the mutations; the shared shell wiring
  // (row-batch-actions.tsx) tracks the count, answers Escape, and builds the
  // bulk verbs; the row menus get them through context so a right-click on a
  // selected row acts on the WHOLE selection (session-actions-menu.tsx).
  const rowsForSelection = useMemo(
    () => (keys: ReadonlySet<string>) =>
      [...keys].flatMap(key => {
        const row = all.find(candidate => sessionRowKey(candidate) === key)

        return row ? [{ id: row.id, session: row }] : []
      }),
    [all]
  )

  const { onArchiveSession: archivePortalRow, onDeleteSession: deletePortalRow } = shared
  const archiveSelectionRow = useCallback(
    (row: SelectionRow) => archivePortalRow(row.id, row.session),
    [archivePortalRow]
  )
  const deleteSelectionRow = useCallback((row: SelectionRow) => deletePortalRow(row.id, row.session), [deletePortalRow])

  const { actions: rowBatchActions } = useRowSelectionBatchActions({
    archiveRow: archiveSelectionRow,
    deleteRow: deleteSelectionRow,
    rowsFor: rowsForSelection
  })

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

    const { backendOwnersByAgent, dynamicLimits, resolvedProjectsByAgent } = buildAgentChatLimits({
      activeConnection,
      activeProfile,
      agents,
      agentsViewportHeight: layoutMetrics.agentsViewportHeight,
      allProjects,
      archivedIds: archivedSessionIds,
      backendSupport,
      compact: compactDensity,
      expanded,
      expandedProjects,
      groupRows: groups ? groups.rooms.length + groups.names.length : 0,
      optimisticMap,
      pinnedKeys: shared.pinnedIds,
      pinnedRows: pinned.length,
      localProjectSessions,
      projectSessionsCache,
      removedIds: removedSessionIds,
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
          // One shift-click range scope: ranges extend over the rows actually
          // rendered here, in DOM order (selection.ts `visibleSidebarRowKeys`).
          data-sidebar-selection-scope=""
          hidden={nothingFound}
          onKeyDown={moveRowFocus}
          ref={setSectionsEl}
        >
          <RowSelectionBatchBar className="px-2 py-1 text-ds-meta" />
          {pinned.length > 0 ? (
            <SimplifiedPinnedSessions
              {...shared}
              agentLabel={pinnedAgentLabel}
              onReorder={
                ordering === 'updated' || ordering === 'manual'
                  ? rows => setPinnedSessionOrder(rows.map(row => sessionPinId(row)))
                  : undefined
              }
              onResumeSession={resumePinned}
              sessions={
                ordering === 'updated' || ordering === 'manual'
                  ? pinned
                  : sortPortalSessions(pinned, ordering, dotStates)
              }
            />
          ) : (
            !searching && !filtering && <PortalPinnedShelf />
          )}
          {groups && <PortalGroupChats matches={groups} />}
          <SimplifiedAgentList
            agents={agents}
            allSessions={all}
            expanded={expanded}
            filtering={filtering}
            hasMore={agentHasMore}
            headerAction={noGroupChats ? <PortalNewGroupChatAction variant="chat-plus" /> : undefined}
            onResumeSession={shared.onResumeSession}
            onToggle={(id, open) => setExpanded(current => ({ ...current, [id]: !open }))}
            pinnedKeys={shared.pinnedIds}
            query={query}
            renderSessions={(sessions, agent) => {
              const owner = agentOwner(agent)
              const key = agentSidebarKey(owner)
              const extraChats = extraChatsByAgent[key] ?? 0
              const baseLimit = dynamicLimits[key] ?? AGENT_CHAT_CAP
              const agentProjects = agentPortalProjectsFor(allProjects, owner)

              // A resting agent list leaves pinned chats to the Pinned section above it, so its
              // rows and its cap count unpinned chats only; a search still lists every match.
              const listedSessions = searching
                ? sessions
                : sessions.filter(row => !shared.pinnedIds.has(sessionRowKey(row)))

              const ordered = sortPortalSessions(listedSessions, ordering, dotStates, chatOrder[key])
              const backendSupportsProjectId = ownerSupportsProjectMembership(owner, sessions, backendSupport)
              const resolvedMap = resolvedProjectsByAgent.get(agentKey(agent))
              const backendOwnerMap = backendOwnersByAgent.get(agentKey(agent))
              const allAgentSessionsById = new Map(sessions.map(row => [row.id, row]))
              const loadedByProject = new Map<string, typeof ordered>()
              const looseSessions: typeof ordered = []

              if (showArchived) {
                looseSessions.push(...ordered)
              } else {
                for (const row of ordered) {
                  const projectId = resolvedMap?.has(row.id)
                    ? (resolvedMap.get(row.id) ?? null)
                    : resolvePortalProjectForSession(agentProjects, row, backendOwnerMap, {
                        backendSupportsProjectId,
                        optimistic: optimisticMap[portalOptimisticKey(owner, row.id)]
                      })

                  if (projectId) {
                    const list = loadedByProject.get(projectId) ?? []
                    list.push(row)
                    loadedByProject.set(projectId, list)
                  } else {
                    looseSessions.push(row)
                  }
                }
              }

              const sessionsByProject = new Map<string, typeof ordered>()
              const projectCounts = new Map<string, number>()
              const projectHasMore = new Map<string, boolean>()
              const projectHydrated = new Map<string, boolean>()
              const projectLoading = new Map<string, boolean>()
              const projectLoadingMore = new Map<string, boolean>()
              const projectFailed = new Map<string, boolean>()

              const filterProjectRow =
                statusFilter.length > 0
                  ? (row: (typeof ordered)[number]) => filterPortalSessions([row], statusFilter, dotStates).length > 0
                  : undefined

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
                    filtering,
                    filterSession: filterProjectRow,
                    isPinned: (id, row) => isOwnerSessionPinned(shared.pinnedIds, owner, id, row),
                    loadedProjectSessions: loadedByProject.get(project.id) ?? [],
                    optimisticMap,
                    owner,
                    project,
                    removedIds: removedSessionIds,
                    searching
                  })

                  const sortedProjectSessions = sortPortalSessions(view.sessions, ordering, dotStates, chatOrder[key])
                  sessionsByProject.set(project.id, sortedProjectSessions)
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

              return (
                <div className="portal-agent-sessions">
                  {!showArchived && (
                    <PortalAgentProjects
                      agent={agent}
                      allAgentSessionIds={allAgentSessionIds}
                      gatewayOpen={gatewayState === 'open'}
                      owner={owner}
                      projectCounts={projectCounts}
                      projectFailed={projectFailed}
                      projectHasMore={projectHasMore}
                      projectHydrated={projectHydrated}
                      projectLoading={projectLoading}
                      projectLoadingMore={projectLoadingMore}
                      projects={agentProjects.projects}
                      renderChats={projectChats => (
                        <SimplifiedSessionList {...shared} searching={searching} sessions={projectChats} />
                      )}
                      searching={searching || filtering}
                      sessionsByProject={sessionsByProject}
                    />
                  )}
                  <SimplifiedSessionList
                    {...shared}
                    cap={{
                      extra: extraChats,
                      limit: baseLimit,
                      loadMore: agentLoadMore({
                        baseLimit,
                        hasMore: agentHasMore(agent),
                        key,
                        loaded: looseSessions.length,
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
                          const remaining = Math.max(0, looseSessions.length - (baseLimit + (current[key] ?? 0)))

                          return { ...current, [key]: (current[key] ?? 0) + computeShowMoreStep(remaining) }
                        }),
                      onToggle: () =>
                        setExtraChatsByAgent(current =>
                          (current[key] ?? 0) > 0
                            ? Object.fromEntries(Object.entries(current).filter(([k]) => k !== key))
                            : {
                                ...current,
                                [key]: Math.max(
                                  looseSessions.length - baseLimit,
                                  computeShowMoreStep(looseSessions.length - baseLimit)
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
          />
        </div>
      </>
    )
  }

  return (
    <RowSelectionBatchActionsContext.Provider value={rowBatchActions}>
    <Sidebar className="portal-sidebar" collapsible="none" data-tour="sessions-sidebar">
      <SidebarContent className="portal-sidebar-content">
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
          showSkeletons={loading && rows.length === 0}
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
    </RowSelectionBatchActionsContext.Provider>
  )
}
