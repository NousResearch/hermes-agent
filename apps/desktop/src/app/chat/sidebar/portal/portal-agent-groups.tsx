import { useStore } from '@nanostores/react'
import { type Dispatch, type DragEvent, type ReactNode, type RefObject, type SetStateAction, useState } from 'react'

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
import { $botMeta, $lastRoster, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { isBotPinned } from '@/plugins/hermes-bots/hidden-bots'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { screenBotOwnFirst } from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'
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

import type { NewSessionSplitHandler } from '../../new-session-drag'
import { tileOwnerRoute } from '../../session-tile-owner'
import { AgentSectionMenu } from '../agent-section-menu'
import { useAgentSections } from '../agent-sections'
import { ProfileGroupHeaderSlot } from '../gateway-groups'
import { useHiddenAgentCopy } from '../hidden-agent-copy'
import { SimplifiedBotChatRow, useBotModeLoaded } from '../simplified-bot-chat-row'
import { SimplifiedGatewayHeader } from '../simplified-gateway-header'
import {
  newChatOpensNewTab,
  newSessionSplitTarget,
  startSimplifiedAgentSession
} from '../simplified-new-session-model'
import { sessionRowKey } from '../simplified-session-identity'
import {
  agentKey,
  agentOwner,
  agentRowKey,
  type SimplifiedAgent,
  type useSimplifiedAgents
} from '../use-simplified-agents'

import { type AgentChatCount, agentChatCount } from './agent-chat-cap'
import type { NewAgentOffer } from './new-agent-offers'
import { PortalAgentContextMenu, PortalAgentMenu } from './portal-agent-menu'
import { AgentScreenRow } from './portal-agent-screen'
import { formatCollapsedRollupSpoken, PortalCollapsedRollup } from './portal-collapsed-rollup'
import { PortalDisclosure } from './portal-disclosure'
import { PortalHiddenAgents } from './portal-hidden-agents'
import { useCollapsedLiveSummary } from './portal-live-mark'
import { useRevealWhenSelected } from './portal-reveal'
import { PortalSectionHeader } from './portal-section-header'
import { useAgentOutline, useCaretFlip } from './portal-sidebar-motion'

interface PortalAgentGroupsProps {
  agents: ReturnType<typeof useSimplifiedAgents>
  allSessions: SessionInfo[]
  expanded: Record<string, boolean>
  filtering?: boolean
  pinnedKeys?: ReadonlySet<string>
  onToggle: (id: string, open: boolean) => void
  renderSessions: (sessions: SessionInfo[], agent: SimplifiedAgent) => ReactNode
  /** Whether the backend holds older chats of the agent's that its list pages in: content to fold
   *  even while none of its chats is loaded unpinned (HADESK-268). */
  hasMore?: (agent: SimplifiedAgent) => boolean
  query: string
  pending: string | null
  onOpenAgent: (agent: SimplifiedAgent) => void
  /** New agent for each machine listed, and what starts one. */
  newAgent: NewAgentOffer[]
  onNewAgent: (owner: AgentSettingsOwner) => void
  onResumeSession: (id: string, row?: SessionInfo) => void
  /** Create a new chat as its own tab (classic's occupied-"+" rule; ⌘/⌃-click always). */
  onNewSessionSplit?: NewSessionSplitHandler
  scrollRef: RefObject<HTMLDivElement | null>
}

interface AgentCardProps extends Pick<PortalAgentGroupsProps, 'onNewSessionSplit' | 'onToggle' | 'onOpenAgent' | 'pending'> {
  agent: SimplifiedAgent
  selected: boolean
  open: boolean
  /** Whether the machine around this agent is open: its outline only shows while the device shows. */
  deviceOpen: boolean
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
  deviceOpen,
  forcedOpen,
  hidden,
  chats,
  projectCount = 0,
  listed,
  collapsedSessions,
  onToggle,
  onOpenAgent,
  onNewSessionSplit,
  pending,
  order,
  children
}: AgentCardProps) {
  const { t } = useI18n()
  const c = useHiddenAgentCopy()
  const caretRef = useCaretFlip(open)
  const outlineRef = useAgentOutline(open, deviceOpen)
  const headingRef = useRevealWhenSelected<HTMLDivElement>(selected)
  const hydratingConnections = useStore($hydratingSecondaryConnections)
  const toggleLabel = `${open ? t.common.collapse : t.common.expand}: ${agent.label}`
  const hydrating = chats.value === 0 && !chats.more && Boolean(agent.connectionId && hydratingConnections.has(agent.connectionId))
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
          draggable
          onContextMenu={event => event.stopPropagation()}
          onDragEnd={order.onDragEnd}
          onDragLeave={order.onDragLeave}
          onDragOver={order.onDragOver}
          onDragStart={order.onDragStart}
          onDrop={order.onDrop}
          ref={headingRef}
        >
          <svg aria-hidden="true" className="portal-agent-outline">
            <rect pathLength={1} ref={outlineRef} rx={9} ry={9} />
          </svg>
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
              onClick={event => {
                clearPendingPortalProjectNewChat()
                recordAction('session.new', 'click')
                recordIaAction('ia.new_session.agent_row')

                // Classic's rule: once main holds a chat, the card's "+" stacks a fresh tab
                // instead of replacing it; ⌘/⌃-click always stacks (HADESK-437).
                if (newChatOpensNewTab(event) && onNewSessionSplit) {
                  onNewSessionSplit('center', newSessionSplitTarget(agent))

                  return
                }

                startSimplifiedAgentSession(agent)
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
                <span className="portal-caret-flip" ref={caretRef}>
                  <ChevronDown aria-hidden />
                </span>
              </Button>
            </Tip>
          )}
        </div>
      </PortalAgentContextMenu>
      <PortalDisclosure
        className="portal-agent-body-clip"
        open={open}
        ownerSelector=".portal-agent-collapse"
      >
        {() => (
          <>
            <ProfileGroupHeaderSlot
              className="portal-agent-header-slot"
              connectionId={agent.connectionId}
              profile={agent.profile}
            />
            {cardBody(children)}
          </>
        )}
      </PortalDisclosure>
    </div>
  )
}

/** Listed agents per machine: hidden agents are not listed, so they do not count (HADESK-435). */
function countListedAgents(agents: SimplifiedAgent[], hidden: ReadonlySet<string>) {
  const counts = new Map<string, number>()

  for (const agent of agents) {
    if (!hidden.has(agentKey(agent))) {
      const machineKey = machineOrderKey(agent.connectionId)
      counts.set(machineKey, (counts.get(machineKey) ?? 0) + 1)
    }
  }

  return counts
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

interface MachineGroup {
  agents: SimplifiedAgent[]
  connectionId: null | string
}

/** Sort each machine's agents pinned-first and return the pinned agent keys. */
function sortPinnedGroups(
  groups: Map<string, MachineGroup>,
  roster: RosterRow[],
  botMeta: BotMetaSnapshot
): Set<string> {
  const pinned = new Set<string>()

  for (const { agents: group } of groups.values()) {
    if (group.length > 1) {
      // Resolve the same owner (including aliases) as the menu that writes the pin.
      for (const agent of group) {
        if (isBotPinned(screenBotOwnFirst(agentOwner(agent), roster), botMeta)) {
          pinned.add(agentKey(agent))
        }
      }

      group.sort((a, b) => Number(pinned.has(agentKey(b))) - Number(pinned.has(agentKey(a))))
    }
  }

  return pinned
}

/** Drop/move wiring for one agent card; only the visible siblings of its own
 *  machine (and Bot Mode section / pinned run, `scope`) are reordered, and a chat row's own drag type never matches. */
function agentOrderFor(
  state: AgentDragState,
  machineKey: string,
  siblings: SimplifiedAgent[],
  agent: SimplifiedAgent,
  scope: string,
  pinnedAgents: ReadonlySet<string>
): AgentCardOrder {
  const key = agentKey(agent)
  const isPinned = pinnedAgents.has(key)
  const group = siblings.filter(sibling => pinnedAgents.has(agentKey(sibling)) === isPinned)
  const runScope = `${scope}:${isPinned ? 'pinned' : 'unpinned'}`
  const keys = group.map(agentKey)
  const index = keys.indexOf(key)
  const sameMachine = state.dragging?.machineKey === runScope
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
      state.setDragging({ key, machineKey: runScope })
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
  const b = useBots()
  const sectionsOf = useAgentSections()
  const botMeta = useStore($botMeta)
  const roster = useStore($lastRoster)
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
  // A card states its chats, never its open unsent drafts: those are views of a
  // draft tab, so counting one would make an agent with no history read "1 chat".
  const storedChatsOf = (agent: SimplifiedAgent) => chatsOf(agent).filter(row => !row.provisional)
  const [armedMachine, setArmedMachine] = useState<null | string>(null)
  const [dragMachine, setDragMachine] = useState<null | string>(null)
  const [dragOverMachine, setDragOverMachine] = useState<null | string>(null)
  const [dragAgent, setDragAgent] = useState<null | { key: string; machineKey: string }>(null)
  const [dragOverAgent, setDragOverAgent] = useState<null | string>(null)

  // The page flags and counts are keyed by profile alone and come from the machine the list was read
  // from: they say nothing about a same-named profile on another machine.
  const chatCountOf = (agent: SimplifiedAgent) => {
    // While a search or filter narrows the list, the card states what matched — never the backend's
    // total for the profile, which would promise chats the list is not showing.
    if (query || props.filtering) {
      return { more: false, value: storedChatsOf(agent).length }
    }

    const profile = agent.targetProfile || agent.profile
    const listed = machineOrderKey(agent.connectionId) === machineOrderKey(owner)

    return agentChatCount(
      storedChatsOf(agent).length,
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

  // The collapsed row counts the machine's listed agents, never their chats.
  const listedAgentCounts = countListedAgents(agents, hidden)

  // Group by canonical machine key so `null` and `'local'` never split "This device" into two
  // headings or remount the card tree when the local owner settles.
  const groups = new Map<string, MachineGroup>()

  for (const agent of agents) {
    const key = machineOrderKey(agent.connectionId)
    const entry = groups.get(key) ?? { agents: [], connectionId: agent.connectionId }

    if (entry.connectionId === null && agent.connectionId !== null) {
      entry.connectionId = agent.connectionId
    }

    const keep = query
      ? agentMatches(props.agents, agent, query)
      : props.filtering
        ? !isHidden(agent) && chatsOf(agent).length > 0
        : !isHidden(agent)

    if (keep) {
      entry.agents.push(agent)
    }

    groups.set(key, entry)
  }

  const pinnedAgents = botMode ? sortPinnedGroups(groups, roster, botMeta) : new Set<string>()

  // The machine order as rendered: the hook already applied the persisted
  // custom order, so inserting at an on-screen index keeps moves predictable. A machine whose agents
  // are all hidden renders no row, so it never takes a slot Move up / Move down can swap against.
  const machineKeys = [...groups.entries()]
    .filter(([, entry]) => entry.agents.length > 0)
    .map(([key]) => key)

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

  const renderCard = (
    agent: SimplifiedAgent,
    machineKey: string,
    siblings: SimplifiedAgent[],
    scope: string,
    deviceOpen: boolean
  ) => {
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
            {botMode && machineOrderKey(agent.connectionId) === machineOrderKey(owner) && (
              <AgentScreenRow agent={agent} />
            )}
            {props.renderSessions(chatsOf(agent), agent)}
          </>
        )}
        collapsedSessions={collapsedSessions}
        deviceOpen={deviceOpen}
        forcedOpen={Boolean(query) || Boolean(props.filtering)}
        hidden={isHidden(agent)}
        key={agentRowKey(agent)}
        listed={
          collapsedSessions.length > 0 ||
          Boolean(props.hasMore?.(agent)) ||
          (!props.filtering &&
            activePortalProjects(agentPortalProjectsFor(allProjects, agentOwner(agent)).projects).length > 0)
        }
        onNewSessionSplit={props.onNewSessionSplit}
        onOpenAgent={props.onOpenAgent}
        onToggle={props.onToggle}
        open={Boolean(query) || Boolean(props.filtering) || (props.expanded[agentKey(agent)] ?? true)}
        order={agentOrderFor(agentDragState, machineKey, siblings, agent, scope, pinnedAgents)}
        pending={props.pending}
        projectCount={
          props.filtering
            ? 0
            : activePortalProjects(agentPortalProjectsFor(allProjects, agentOwner(agent)).projects).length
        }
        selected={agentKey(agent) === activeAgentKey}
      />
    )
  }

  // Bot Mode sections group the cards INSIDE each machine, as the classic Bots pane nests them under
  // its gateway headings. A machine none of whose agents is filed stays a plain list: one lone
  // "Unassigned" heading there would say nothing.
  const renderMachineAgents = (
    connectionId: null | string,
    machineKey: string,
    group: SimplifiedAgent[],
    deviceOpen: boolean
  ) => {
    const blocks = sectionsOf?.(group).filter(block => block.rows.length > 0)

    if (!blocks?.some(block => block.id)) {
      return group.map(agent => renderCard(agent, machineKey, group, machineKey, deviceOpen))
    }

    return blocks.map(block => {
      const id = JSON.stringify(['section', connectionId, block.id])
      const open = Boolean(query) || Boolean(props.filtering) || (props.expanded[id] ?? true)

      return (
        <div
          aria-label={block.name || b.sections.unassigned}
          className="portal-agent-section"
          data-open={open}
          key={block.key}
          role="group"
        >
          <AgentSectionMenu agents={agents} id={block.id} name={block.name}>
            {action => (
              <PortalSectionHeader
                action={action}
                count={block.rows.length}
                label={block.name || b.sections.unassigned}
                onToggle={query || props.filtering ? undefined : () => props.onToggle(id, open)}
                open={open}
              />
            )}
          </AgentSectionMenu>
          {open &&
            block.rows.map(agent =>
              renderCard(agent, machineKey, block.rows, `${machineKey}:${block.key}`, deviceOpen)
            )}
        </div>
      )
    })
  }

  return (
    <>
      <FadeScroll className="portal-section-scroll" maxHeight="none" ref={props.scrollRef}>
        {[...groups].map(([machineKey, { connectionId, agents: group }]) => {
          // A machine with nothing to show keeps no orphan heading: every agent on it is hidden (or
          // the search/filter matched none), and Hidden agents below the list is the way back.
          if (!group.length) {
            return null
          }

          const gatewayId = JSON.stringify(['gateway', machineKey])
          const legacyLocalId = machineKey === 'local' ? JSON.stringify(['gateway', null]) : null
          const expandedOpen = props.expanded[gatewayId] ?? (legacyLocalId ? props.expanded[legacyLocalId] : undefined)
          const open = Boolean(query) || Boolean(props.filtering) || (expandedOpen ?? true)
          const machine = props.newAgent.find(offer => machineOrderKey(offer.connectionId) === machineKey)!
          const machineIndex = machineKeys.indexOf(machineKey)
          const machineDragging = dragMachine === machineKey
          const machineDropHover = dragOverMachine === machineKey && !machineDragging

          return (
            <div
              className={cn(DROP_TARGET, machineDragging && DRAGGING)}
              data-drop-hover={machineDropHover ? 'true' : undefined}
              data-open={open && group.length > 0}
              data-slot="gateway-group"
              draggable={armedMachine === machineKey}
              key={JSON.stringify(['gateway', machineKey])}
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
                agentCount={listedAgentCounts.get(machineKey) ?? 0}
                machine={machine}
                moveDownDisabled={machineIndex >= machineKeys.length - 1}
                moveUpDisabled={machineIndex <= 0}
                onMove={machineKeys.length > 1 ? delta => moveMachine(machineKey, delta) : undefined}
                onNewAgent={props.onNewAgent}
                onToggle={query ? undefined : () => props.onToggle(gatewayId, open)}
                open={open}
              />
              <PortalDisclosure
                className="portal-machine-agents-clip"
                open={open && group.length > 0}
                ownerSelector=".portal-machine-row"
              >
                {() => (
                  <div className="portal-machine-agents">
                    {renderMachineAgents(connectionId, machineKey, group, open)}
                  </div>
                )}
              </PortalDisclosure>
            </div>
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
