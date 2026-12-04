import { useStore } from '@nanostores/react'
import {
  type Dispatch,
  type DragEvent,
  type ReactNode,
  type RefObject,
  type SetStateAction,
  useEffect,
  useState
} from 'react'

import type { AgentSettingsOwner } from '@/app/agent-settings/data'
import { SIDEBAR_PROFILE_GROUP_HEADER_AREA } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { Tip } from '@/components/ui/tooltip'
import { useContributions } from '@/contrib'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { ChevronDown, Plus } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $hiddenSidebarAgents, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $activeConnectionId } from '@/store/connections'
import { recordAction } from '@/store/desktop-metrics'
import { $hydratingSecondaryConnections } from '@/store/gateway-kept-routes'
import { recordIaAction } from '@/store/ia-metrics'
import {
  machineOrderKey,
  moveAgentOrder,
  moveMachineOrder,
  persistAgentOrder,
  persistMachineOrder,
  reorderAgentList,
  reorderMachineList
} from '@/store/portal-agent-order'
import {
  $portalAgentProjects,
  activePortalProjects,
  agentPortalProjectsFor,
  clearPendingPortalProjectNewChat
} from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessionProfilesTruncated, $sessionProfilesUsage, knownSessionOwner } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'

import { type NewSessionSplitHandler, startNewSessionDrag } from '../../new-session-drag'
import { tileOwnerRoute } from '../../session-tile-owner'
import { ProfileGroupHeaderSlot } from '../gateway-groups'
import { useHiddenAgentCopy } from '../hidden-agent-copy'
import { SimplifiedBotChatRow, useBotModeLoaded } from '../simplified-bot-chat-row'
import { SimplifiedGatewayHeader } from '../simplified-gateway-header'
import { newSessionSplitTarget, startSimplifiedAgentSession } from '../simplified-new-session-model'
import { sessionRowKey } from '../simplified-session-identity'
import { agentKey, agentOwner, type SimplifiedAgent, type useSimplifiedAgents } from '../use-simplified-agents'

import { type AgentChatCount, agentChatCount } from './agent-chat-cap'
import type { NewAgentOffer } from './new-agent-offers'
import { PortalAgentContextMenu, PortalAgentMenu, PortalMachineContextMenu } from './portal-agent-menu'
import { AgentScreenRow } from './portal-agent-screen'
import { formatCollapsedRollupSpoken, PortalCollapsedRollup } from './portal-collapsed-rollup'
import { PortalHiddenAgents } from './portal-hidden-agents'
import { useCollapsedLiveSummary } from './portal-live-mark'

interface PortalAgentGroupsProps {
  agents: ReturnType<typeof useSimplifiedAgents>
  allSessions: SessionInfo[]
  expanded: Record<string, boolean>
  filtering?: boolean
  pinnedKeys?: ReadonlySet<string>
  onToggle: (id: string, open: boolean) => void
  renderSessions: (sessions: SessionInfo[], agent: SimplifiedAgent) => ReactNode
  query: string
  pending: string | null
  onOpenAgent: (agent: SimplifiedAgent) => void
  /** New agent for each machine listed, and what starts one. */
  newAgent: NewAgentOffer[]
  onNewAgent: (owner: AgentSettingsOwner) => void
  onResumeSession: (id: string, row?: SessionInfo) => void
  onSplit?: NewSessionSplitHandler
  scrollRef: RefObject<HTMLDivElement | null>
}

interface AgentCardProps extends Pick<PortalAgentGroupsProps, 'onToggle' | 'onOpenAgent' | 'onSplit' | 'pending'> {
  agent: SimplifiedAgent
  selected: boolean
  open: boolean
  /** A search holds the card open: its disclosure stands down and records nothing. */
  forcedOpen: boolean
  hidden: boolean
  /** How many chats the agent has, as far as the list knows: the card's second line when no description. */
  chats: AgentChatCount
  /** Number of projects scoped to this agent (0 omits the projects prefix per Figma 1701:9935). */
  projectCount?: number
  /** Whether any of them is in the list under the card: only then is there something to fold. */
  listed: boolean
  collapsedSessions: readonly SessionInfo[]
  /** Reorder state/handlers for this card within its machine (HADESK-226). */
  order: AgentCardOrder
  /** Called only while the card is open: a collapsed card must not build its chats for React to drop. */
  children?: (() => ReactNode) | ReactNode
}

interface AgentCardOrder {
  dragOver: boolean
  dragging: boolean
  moveDownDisabled: boolean
  moveUpDisabled: boolean
  onDragEnd: () => void
  onDragLeave: (event: DragEvent<HTMLDivElement>) => void
  onDragOver: (event: DragEvent<HTMLDivElement>) => void
  onDragStart: (event: DragEvent<HTMLDivElement>) => void
  onDrop: (event: DragEvent<HTMLDivElement>) => void
  /** Absent when this machine holds a single agent. */
  onMove?: (delta: -1 | 1) => void
}

/** Custom MIME types keep our reorders from claiming a chat row's drag-to-pin. */
const AGENT_DRAG_TYPE = 'application/x-hermes-portal-agent'
const MACHINE_DRAG_TYPE = 'application/x-hermes-portal-machine'

/** The drop affordance, painted with the sidebar's own focus ring token. */
const DROP_TARGET = [
  'data-[drop-hover=true]:outline-2',
  'data-[drop-hover=true]:-outline-offset-2',
  'data-[drop-hover=true]:outline-sidebar-ring'
].join(' ')

/** A card body is either rendered already or deferred until the card is open. */
function cardBody(children: AgentCardProps['children']): ReactNode {
  return typeof children === 'function' ? children() : children
}

/** The dragged element's dimmed state, so the source card/group reads as lifted. */
const DRAGGING = 'opacity-60'
/** An agent block inside its machine (1250:37611): colour tile, name over a second line, then the
 *  menu and a new chat (hover/focus affordances) and the disclosure, with its chats underneath. */
function AgentCard({
  agent,
  selected,
  open,
  forcedOpen,
  hidden,
  chats,
  projectCount = 0,
  listed,
  collapsedSessions,
  onToggle,
  onOpenAgent,
  onSplit,
  pending,
  order,
  children
}: AgentCardProps) {
  const { t } = useI18n()
  const c = useHiddenAgentCopy()
  const [newChatPressed, setNewChatPressed] = useState(false)
  useEffect(() => {
    if (!newChatPressed) {
      return
    }
    const reset = () => setNewChatPressed(false)
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        reset()
      }
    }
    window.addEventListener('pointerup', reset, true)
    window.addEventListener('pointercancel', reset, true)
    window.addEventListener('keydown', onKey, true)
    return () => {
      window.removeEventListener('pointerup', reset, true)
      window.removeEventListener('pointercancel', reset, true)
      window.removeEventListener('keydown', onKey, true)
    }
  }, [newChatPressed])
  const hydratingConnections = useStore($hydratingSecondaryConnections)
  const toggleLabel = `${open ? t.common.collapse : t.common.expand}: ${agent.label}`
  const hydrating =
    chats.value === 0 && !chats.more && Boolean(agent.connectionId && hydratingConnections.has(agent.connectionId))
  const collapsedLive = useCollapsedLiveSummary(open, collapsedSessions)
  const rollupSpoken = formatCollapsedRollupSpoken(collapsedLive.summary, t.sidebar.row)
  const collapsedRollup = collapsedLive.summary.dominant ? (
    <PortalCollapsedRollup
      align="start"
      className="portal-collapsed-rollup--agent"
      slotKey={`agent:${agentKey(agent)}`}
      summary={collapsedLive.summary}
    />
  ) : undefined

  const chatSummary = chats.more
    ? t.simplifiedAgents.chatCountAtLeast(chats.value)
    : chats.value
      ? t.simplifiedAgents.chatCount(chats.value)
      : hydrating
        ? t.common.loading
        : t.simplifiedAgents.noChats
  const summary =
    projectCount > 0 ? `${projectCount === 1 ? '1 project' : `${projectCount} projects`} · ${chatSummary}` : chatSummary
  const headerItems = useContributions(SIDEBAR_PROFILE_GROUP_HEADER_AREA)
  // The disclosure is offered only when folding would hide something: chats or plugin chrome.
  const foldable = listed || headerItems.length > 0

  return (
    <div
      aria-current={selected ? 'true' : undefined}
      aria-label={`${agent.label} · ${agent.gateway}`}
      data-slot="agent-group"
      role="group"
    >
      <PortalAgentContextMenu
        agent={agent}
        hidden={hidden}
        moveDownDisabled={order.moveDownDisabled}
        moveUpDisabled={order.moveUpDisabled}
        onMove={order.onMove}
        onOpen={() => onOpenAgent(agent)}
        pending={pending !== null}
      >
        <div
          className={cn(DROP_TARGET, order.dragging && DRAGGING)}
          data-active-agent={selected ? '' : undefined}
          data-drop-hover={order.dragOver ? 'true' : undefined}
          data-slot="agent-heading"
          data-working={collapsedLive.workingAttr}
          draggable={!newChatPressed}
          onContextMenu={event => event.stopPropagation()}
          onDragEnd={order.onDragEnd}
          onDragLeave={order.onDragLeave}
          onDragOver={order.onDragOver}
          onDragStart={order.onDragStart}
          onDrop={order.onDrop}
        >
          <SimplifiedBotChatRow
            agent={agent}
            ariaLabel={rollupSpoken ? `${agent.label}, ${rollupSpoken}` : undefined}
            fallbackSummary={summary}
            summary={collapsedRollup}
          />
          <PortalAgentMenu
            agent={agent}
            hidden={hidden}
            moveDownDisabled={order.moveDownDisabled}
            moveUpDisabled={order.moveUpDisabled}
            onMove={order.onMove}
            onOpen={() => onOpenAgent(agent)}
            pending={pending !== null}
          />
          <Tip label={c.newChat}>
            <Button
              aria-label={`${c.newChat}: ${agent.label}`}
              className="portal-agent-new"
              onClick={() => {
                clearPendingPortalProjectNewChat()
                recordAction('session.new', 'click')
                recordIaAction('ia.new_session.agent_row')
                startSimplifiedAgentSession(agent)
              }}
              onPointerDown={event => {
                if (!onSplit) {
                  return
                }
                if (event.button !== 0) {
                  return
                }
                event.stopPropagation()
                setNewChatPressed(true)
                const target = newSessionSplitTarget(agent)
                startNewSessionDrag(
                  placement => {
                    clearPendingPortalProjectNewChat()
                    onSplit(placement.dir, { anchor: placement.anchor, before: placement.before, ...target })
                  },
                  event,
                  { label: agent.label, ...target }
                )
              }}
              size="icon-xs"
              variant="ghost"
            >
              <Plus aria-hidden />
            </Button>
          </Tip>
          {foldable && (
            <Tip label={toggleLabel}>
              <Button
                aria-expanded={open}
                aria-label={toggleLabel}
                className="portal-agent-collapse"
                disabled={forcedOpen}
                onClick={() => {
                  recordIaAction(open ? 'ia.section.agent_collapsed' : 'ia.section.agent_expanded')
                  onToggle(agentKey(agent), open)
                }}
                size="icon-xs"
                variant="ghost"
              >
                <ChevronDown aria-hidden />
              </Button>
            </Tip>
          )}
        </div>
      </PortalAgentContextMenu>
      {open && (
        <ProfileGroupHeaderSlot
          className="portal-agent-header-slot"
          connectionId={agent.connectionId}
          profile={agent.profile}
        />
      )}
      {open && cardBody(children)}
    </div>
  )
}

/** Whether a search keeps an agent listed: by its name, or by a chat of its that matched. */
export const agentMatches = (list: PortalAgentGroupsProps['agents'], agent: SimplifiedAgent, query: string) =>
  (list.sessionsByAgent.get(agentKey(agent))?.length ?? 0) > 0 ||
  agent.label.toLowerCase().includes(query.trim().toLowerCase())

interface AgentDragState {
  dragging: null | { key: string; machineKey: string }
  dropTarget: null | string
  setDragging: Dispatch<SetStateAction<null | { key: string; machineKey: string }>>
  setDropTarget: Dispatch<SetStateAction<null | string>>
}

function moveAgentInMachine(machineKey: string, visibleKeys: string[], agent: SimplifiedAgent, delta: -1 | 1) {
  const next = moveAgentOrder(machineKey, visibleKeys, agentKey(agent), delta)

  if (next !== visibleKeys) {
    persistAgentOrder(machineKey, visibleKeys, next)
  }
}

/** Drop/move wiring for one agent card; only the visible siblings of its own
 *  machine are reordered, and a chat row's own drag type never matches. */
function agentOrderFor(
  state: AgentDragState,
  machineKey: string,
  group: SimplifiedAgent[],
  agent: SimplifiedAgent
): AgentCardOrder {
  const keys = group.map(agentKey)
  const key = agentKey(agent)
  const index = keys.indexOf(key)
  const sameMachine = state.dragging?.machineKey === machineKey
  const dragging = state.dragging?.key === key

  return {
    dragOver: sameMachine && state.dropTarget === key && !dragging,
    dragging,
    moveDownDisabled: index >= keys.length - 1,
    moveUpDisabled: index <= 0,
    onDragEnd: () => {
      state.setDragging(null)
      state.setDropTarget(null)
    },
    onDragLeave: event => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
        state.setDropTarget(current => (current === key ? null : current))
      }
    },
    onDragOver: event => {
      if (!event.dataTransfer.types.includes(AGENT_DRAG_TYPE) || !sameMachine || dragging) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      state.setDropTarget(key)
    },
    onDragStart: event => {
      const target = event.target as HTMLElement

      // The card's own verbs are not a drag handle.
      if (target.closest('.portal-agent-menu-trigger, .portal-agent-new, .portal-agent-collapse')) {
        event.preventDefault()

        return
      }

      event.stopPropagation()
      event.dataTransfer.effectAllowed = 'move'
      event.dataTransfer.setData(AGENT_DRAG_TYPE, key)
      state.setDragging({ key, machineKey })
    },
    onDrop: event => {
      if (!event.dataTransfer.types.includes(AGENT_DRAG_TYPE) || !sameMachine || !state.dragging) {
        return
      }

      event.preventDefault()
      event.stopPropagation()

      const next = reorderAgentList(machineKey, keys, state.dragging.key, key)

      if (next !== keys) {
        persistAgentOrder(machineKey, keys, next)
      }

      state.setDragging(null)
      state.setDropTarget(null)
    },
    onMove: group.length > 1 ? delta => moveAgentInMachine(machineKey, keys, agent, delta) : undefined
  }
}

export function PortalAgentGroups(props: PortalAgentGroupsProps) {
  const botMode = useBotModeLoaded()
  const botMeta = useStore($botMeta)
  const hidden = new Set(useStore($hiddenSidebarAgents))
  const allProjects = useStore($portalAgentProjects)
  const activeConnection = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const focused = useStore($focusedStoredSessionId)
  const { agents, sessionsByAgent, owner } = props.agents
  const tiles = useStore($sessionTiles)
  const truncated = useStore($sessionProfilesTruncated)
  const usage = useStore($sessionProfilesUsage)
  const query = props.query.trim().toLowerCase()
  const chatsOf = (agent: SimplifiedAgent) => sessionsByAgent.get(agentKey(agent)) ?? []
  const [armedMachine, setArmedMachine] = useState<null | string>(null)
  const [dragMachine, setDragMachine] = useState<null | string>(null)
  const [dragOverMachine, setDragOverMachine] = useState<null | string>(null)
  const [dragAgent, setDragAgent] = useState<null | { key: string; machineKey: string }>(null)
  const [dragOverAgent, setDragOverAgent] = useState<null | string>(null)

  // The page flags and counts are keyed by profile alone and come from the machine the list was read
  // from: they say nothing about a same-named profile on another machine.
  const chatCountOf = (agent: SimplifiedAgent) => {
    if (props.filtering) {
      return { more: false, value: chatsOf(agent).length }
    }

    const profile = agent.targetProfile || agent.profile
    const listed = agent.connectionId === owner

    return agentChatCount(
      chatsOf(agent).length,
      listed && Boolean(truncated[profile]),
      listed ? usage[profile]?.sessions : undefined
    )
  }

  const viewedOwner = focused
    ? (tileOwnerRoute(tiles, props.allSessions, focused) ?? knownSessionOwner(props.allSessions, focused))
    : undefined

  const viewedProfile =
    typeof viewedOwner === 'string' ? viewedOwner : viewedOwner?.targetProfile || viewedOwner?.profile || activeProfile

  const viewedConnection =
    viewedOwner && typeof viewedOwner === 'object' ? viewedOwner.connectionId : (activeConnection ?? owner)

  const activeAgentKey = agentSidebarKey({ connectionId: viewedConnection, profile: viewedProfile })

  const isHidden = (agent: SimplifiedAgent) => hidden.has(agentKey(agent))

  const hiddenAgents = agents.filter(isHidden)
  const isPinnedAgent = (agent: SimplifiedAgent) => {
    if (!botMode) {
      return false
    }

    const profile = agent.targetProfile || agent.profile
    const scopedKey = agent.connectionId ? `${agent.connectionId}:${profile}` : profile

    return Boolean(botMeta[scopedKey]?.pinned || botMeta[profile]?.pinned)
  }

  const groups = new Map<string | null, SimplifiedAgent[]>()

  for (const agent of agents) {
    const group = groups.get(agent.connectionId) ?? []
    const keep = query
      ? agentMatches(props.agents, agent, query)
      : props.filtering
        ? !isHidden(agent) && chatsOf(agent).length > 0
        : !isHidden(agent)

    if (keep) {
      group.push(agent)
    }

    groups.set(agent.connectionId, group)
  }

  if (botMode) {
    for (const group of groups.values()) {
      group.sort((a, b) => Number(isPinnedAgent(b)) - Number(isPinnedAgent(a)))
    }
  }

  // The machine order as rendered: the hook already applied the persisted
  // custom order, so inserting at an on-screen index keeps moves predictable.
  const machineKeys = [
    ...new Set(
      [...groups.keys()]
        .filter(connectionId => !query || (groups.get(connectionId)?.length ?? 0) > 0)
        .map(machineOrderKey)
    )
  ]

  const moveMachine = (machineKey: string, delta: -1 | 1) => {
    const next = moveMachineOrder(machineKeys, machineKey, delta)

    if (next !== machineKeys) {
      persistMachineOrder(machineKeys, next)
    }
  }

  const agentDragState: AgentDragState = {
    dragging: dragAgent,
    dropTarget: dragOverAgent,
    setDragging: setDragAgent,
    setDropTarget: setDragOverAgent
  }

  return (
    <>
      <FadeScroll className="portal-section-scroll" maxHeight="none" ref={props.scrollRef}>
        {[...groups].map(([connectionId, group]) => {
          if ((query || props.filtering) && !group.length) {
            return null
          }

          const gatewayId = JSON.stringify(['gateway', connectionId])
          const open = Boolean(query) || Boolean(props.filtering) || (props.expanded[gatewayId] ?? true)
          const machine = props.newAgent.find(machine => machine.connectionId === connectionId)!
          const machineKey = machineOrderKey(connectionId)
          const machineIndex = machineKeys.indexOf(machineKey)
          const machineDragging = dragMachine === machineKey
          const machineDropHover = dragOverMachine === machineKey && !machineDragging

          return (
            <PortalMachineContextMenu
              key={gatewayId}
              moveDownDisabled={machineIndex >= machineKeys.length - 1}
              moveUpDisabled={machineIndex <= 0}
              onMove={machineKeys.length > 1 ? delta => moveMachine(machineKey, delta) : undefined}
            >
              <div
                className={cn(DROP_TARGET, machineDragging && DRAGGING)}
                data-drop-hover={machineDropHover ? 'true' : undefined}
                data-open={open && group.length > 0}
                data-slot="gateway-group"
                draggable={armedMachine === machineKey}
                onDragEnd={() => {
                  setArmedMachine(null)
                  setDragMachine(null)
                  setDragOverMachine(null)
                }}
                onDragLeave={event => {
                  if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                    setDragOverMachine(current => (current === machineKey ? null : current))
                  }
                }}
                onDragOver={event => {
                  if (!event.dataTransfer.types.includes(MACHINE_DRAG_TYPE) || machineDragging) {
                    return
                  }

                  event.preventDefault()
                  setDragOverMachine(machineKey)
                }}
                onDragStart={event => {
                  if (armedMachine !== machineKey) {
                    return
                  }

                  event.stopPropagation()
                  event.dataTransfer.effectAllowed = 'move'
                  event.dataTransfer.setData(MACHINE_DRAG_TYPE, machineKey)
                  setDragMachine(machineKey)
                }}
                onDrop={event => {
                  if (!event.dataTransfer.types.includes(MACHINE_DRAG_TYPE) || !dragMachine) {
                    return
                  }

                  event.preventDefault()
                  event.stopPropagation()

                  const next = reorderMachineList(machineKeys, dragMachine, machineKey)

                  if (next !== machineKeys) {
                    persistMachineOrder(machineKeys, next)
                  }

                  setDragMachine(null)
                  setDragOverMachine(null)
                }}
                // Native drag starts only from the machine's own name row: a
                // press anywhere else (an agent card, its chats) stays theirs.
                onPointerDown={event => {
                  setArmedMachine((event.target as HTMLElement).closest('.portal-machine-row') ? machineKey : null)
                }}
                onPointerUp={() => setArmedMachine(current => (current === machineKey ? null : current))}
              >
                <SimplifiedGatewayHeader
                  machine={machine}
                  onNewAgent={props.onNewAgent}
                  onToggle={query ? undefined : () => props.onToggle(gatewayId, open)}
                  open={open}
                />
                {open && group.length > 0 && (
                  <div className="portal-machine-agents">
                    {group.map(agent => {
                      const collapsedSessions = query
                        ? chatsOf(agent)
                        : chatsOf(agent).filter(row => !props.pinnedKeys?.has(sessionRowKey(row)))

                      return (
                        <AgentCard
                          agent={agent}
                          chats={chatCountOf(agent)}
                          children={() => (
                            <>
                              {/* Each row reads its agent's screen once: only for the machine the list was read from. */}
                              {botMode && agent.connectionId === owner && <AgentScreenRow agent={agent} />}
                              {props.renderSessions(chatsOf(agent), agent)}
                            </>
                          )}
                          collapsedSessions={collapsedSessions}
                          forcedOpen={Boolean(query) || Boolean(props.filtering)}
                          hidden={isHidden(agent)}
                          key={agent.id}
                          listed={
                            collapsedSessions.length > 0 ||
                            (!props.filtering &&
                              activePortalProjects(agentPortalProjectsFor(allProjects, agentOwner(agent)).projects)
                                .length > 0)
                          }
                          onOpenAgent={props.onOpenAgent}
                          onSplit={props.onSplit}
                          onToggle={props.onToggle}
                          open={Boolean(query) || Boolean(props.filtering) || (props.expanded[agentKey(agent)] ?? true)}
                          order={agentOrderFor(agentDragState, machineKey, group, agent)}
                          pending={props.pending}
                          projectCount={
                            props.filtering
                              ? 0
                              : activePortalProjects(agentPortalProjectsFor(allProjects, agentOwner(agent)).projects)
                                  .length
                          }
                          selected={agentKey(agent) === activeAgentKey}
                        />
                      )
                    })}
                  </div>
                )}
              </div>
            </PortalMachineContextMenu>
          )
        })}
      </FadeScroll>
      {/* Attention is read only here, and only while some agent is hidden. */}
      {!query && hiddenAgents.length > 0 && (
        <PortalHiddenAgents
          agents={hiddenAgents}
          allAgents={agents}
          allSessions={props.allSessions}
          onResumeSession={props.onResumeSession}
        />
      )}
    </>
  )
}
