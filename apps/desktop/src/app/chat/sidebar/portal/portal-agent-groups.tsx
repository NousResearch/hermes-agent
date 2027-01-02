import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type DragEvent,
  memo,
  type PointerEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useMemo,
  useRef,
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
import { ChevronDown, Loader2, Plus } from '@/lib/icons'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { sameList, sameNode, samePropsBy, sameShallow } from '@/lib/same-props'
import { useRowHandlers } from '@/lib/use-row-handlers'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $botMeta, $lastRoster, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { isBotPinned } from '@/plugins/hermes-bots/hidden-bots'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { screenBotOwnFirst } from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections } from '@/plugins/hermes-bots/user-sections'
import { $agentChatPages, agentChatPage } from '@/store/agent-chat-pages'
import { $hiddenSidebarAgents, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $activeConnectionId } from '@/store/connections'
import { recordAction } from '@/store/desktop-metrics'
import { $hydratingSecondaryConnections } from '@/store/gateway-kept-routes'
import { recordIaAction } from '@/store/ia-metrics'
import {
  $portalMachineOrder,
  compareMachineOrder,
  machineOrderKey,
  moveAgentOrder,
  moveMachineOrder,
  persistAgentOrder,
  persistMachineOrder,
  reorderAgentList,
  reorderDropEdge,
  reorderMachineList
} from '@/store/portal-agent-order'
import {
  $portalAgentProjects,
  activePortalProjects,
  agentPortalProjectsFor,
  clearPendingPortalProjectNewChat
} from '@/store/portal-projects'
import { $portalSidebarStyle, isCondensedSidebarStyle } from '@/store/portal-sidebar-style'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $sessionOwnerHintsVersion,
  $sessionProfilesTruncated,
  $sessionProfilesUsage,
  knownSessionOwner
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { $sessionTiles } from '@/store/session-states'
import { $groupChatInFront } from '@/store/workspace-focus'

import { type NewSessionSplitHandler, startNewSessionDrag } from '../../new-session-drag'
import { $pendingNewSessionTabs, newSessionTabKey } from '../../new-session-tab'
import { tileOwnerRoute } from '../../session-tile-owner'
import { useAgentSections } from '../agent-sections'
import { ProfileGroupHeaderSlot } from '../gateway-groups'
import { useHiddenAgentCopy } from '../hidden-agent-copy'
import { mainChatOwner, mainChatOwnerStores } from '../provisional-chats'
import { SimplifiedBotChatRow, useAgentBotChat, useBotModeLoaded } from '../simplified-bot-chat-row'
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
import { SearchHeldTip } from './portal-agent-collapse-tip'
import { PortalAgentContextMenu, PortalAgentMenu } from './portal-agent-menu'
import { AgentScreenRow } from './portal-agent-screen'
import { PortalAgentSection, type SectionDragState } from './portal-agent-section'
import { formatCollapsedRollupSpoken, PortalCollapsedRollup, RollupLine } from './portal-collapsed-rollup'
import { PortalDisclosure } from './portal-disclosure'
import { resetPortalSidebarFilters } from './portal-filter-menu'
import { PortalHiddenAgents } from './portal-hidden-agents'
import { useCollapsedLiveSummary } from './portal-live-mark'
import { useRevealWhenSelected } from './portal-reveal'
import { useAgentOutline, useCaretFlip } from './portal-sidebar-motion'

interface PortalAgentGroupsProps {
  agents: ReturnType<typeof useSimplifiedAgents>
  allSessions: SessionInfo[]
  expanded: Record<string, boolean>
  filtering?: boolean
  hideMessaging?: boolean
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

/** The card's New chat "+". The tab it stacks waits on session.create, so while that is pending it
 *  shows a spinner: a slow gateway must not read as a dead click (a repeat click joins the pending
 *  tab, never a twin). */
function AgentNewChatButton({ agent, ...props }: ComponentProps<typeof Button> & { agent: SimplifiedAgent }) {
  const creating = useStoreSelector($pendingNewSessionTabs, tabs => tabs.has(newSessionTabKey(newSessionSplitTarget(agent))))

  // `props` carries the Tip trigger's handlers and ref (asChild).
  return (
    <Button
      {...props}
      aria-busy={creating || undefined}
      className="portal-agent-new"
      data-creating={creating ? '' : undefined}
      size="icon-xs"
      variant="ghost"
    >
      {creating ? <Loader2 aria-hidden className="animate-spin" /> : <Plus aria-hidden />}
    </Button>
  )
}

/** The cards one can be moved among: its machine's, split by Bot Mode section and by pinned. */
interface AgentRun {
  keys: readonly string[]
  machineKey: string
  scope: string
}

function sameRun(a: AgentRun, b: AgentRun): boolean {
  return a.scope === b.scope && a.machineKey === b.machineKey && sameList(a.keys, b.keys)
}

/** What the list does for a card. One set for the whole list, the same object on every render. */
interface AgentListVerbs {
  onDragEnd: () => void
  onDragLeave: (key: string, event: DragEvent<HTMLDivElement>) => void
  onDragOver: (key: string, run: AgentRun, event: DragEvent<HTMLDivElement>) => void
  onDragStart: (key: string, run: AgentRun, event: DragEvent<HTMLDivElement>) => void
  onDrop: (key: string, run: AgentRun, event: DragEvent<HTMLDivElement>) => void
  onNewSessionSplit: NewSessionSplitHandler
  onOpenAgent: (agent: SimplifiedAgent) => void
  onToggle: (id: string, open: boolean) => void
}

interface AgentCardProps {
  agent: SimplifiedAgent
  open: boolean
  /** Whether the machine around this agent is open: its outline only shows while the device shows. */
  deviceOpen: boolean
  /** A search holds the card open: its disclosure stands down and records nothing. */
  forcedOpen: boolean
  hidden: boolean
  /** How many chats the agent has, as far as the list knows: the card's second line when no description. */
  chats: AgentChatCount
  /** Number of projects scoped to this agent (0 omits the projects prefix per Figma 1701:9935). */
  projectCount: number
  /** Whether any of them is in the list under the card: only then is there something to fold. */
  listed: boolean
  collapsedSessions: readonly SessionInfo[]
  /** Reorder state for this card within its run (HADESK-226). */
  dragging: boolean
  dragOver: boolean
  /** The card's edge the dragged card would land on, while one hovers it (the insertion line). */
  dropEdge?: 'after' | 'before'
  run: AgentRun
  /** An agent is opening: every card's Open waits. */
  pending: boolean
  /** The focused chat is this agent's. */
  selected: boolean
  /** This agent's card was the last one selected: the list scrolls to it when that changes. */
  reveal: boolean
  /** The agent has its own Screen row above its chats. */
  screen: boolean
  /** New chat can stack a tab, and be dragged out to a chat zone. */
  splittable: boolean
  verbs: AgentListVerbs
  /** The agent's projects and chats; mounted only while the card is open. */
  children?: ReactNode
}

// Chromium fires dragstart on the draggable heading, not on the control the press began on, so the
// card remembers where each press landed to keep its own verbs from starting a drag.
const pressOrigins = new WeakMap<Element, Element>()

/** Custom MIME types keep our reorders from claiming a chat row's drag-to-pin. */
const AGENT_DRAG_TYPE = 'application/x-hermes-portal-agent'
const MACHINE_DRAG_TYPE = 'application/x-hermes-portal-machine'

/** Blink starts a native drag at 3–4px, so a press may become one before the pointer leaves the
 *  button. A drag that never travels further is still the click that folds the machine. */
const MACHINE_CLICK_SLOP = 4

interface MachineDragOrigin {
  dragging: boolean
  machineKey: string
  travelled: number
  x: number
  y: number
}

/** The dragged element's dimmed state, so the source card/group reads as lifted. */
const DRAGGING = 'opacity-60'
/** Slim and rows (store/portal-sidebar-style.ts) show an agent's bare chat count ('' for none);
 *  cards keep the sentence, so this is undefined there. */
function useCondensedChatCount(chats: AgentChatCount): string | undefined {
  if (!isCondensedSidebarStyle(useStore($portalSidebarStyle))) {
    return undefined
  }

  return chats.more ? `${chats.value}+` : chats.value ? String(chats.value) : ''
}

/** What a card's heading can do. One set per card, the same object on every render. */
interface AgentHeadingVerbs {
  onDragEnd: () => void
  onDragLeave: (event: DragEvent<HTMLDivElement>) => void
  onDragOver: (event: DragEvent<HTMLDivElement>) => void
  onDragStart: (event: DragEvent<HTMLDivElement>) => void
  onDrop: (event: DragEvent<HTMLDivElement>) => void
  onPointerDownCapture: (event: PointerEvent<HTMLDivElement>) => void
  onMove: (delta: -1 | 1) => void
  onNewChat: (event?: { ctrlKey?: boolean; metaKey?: boolean }) => void
  onNewChatDrag: (event: PointerEvent<HTMLButtonElement>) => void
  onOpen: () => void
  onToggle: () => void
}

interface AgentCardHeadingProps extends Pick<
  AgentCardProps,
  'agent' | 'chats' | 'collapsedSessions' | 'deviceOpen' | 'forcedOpen' | 'hidden' | 'listed' | 'open'
> {
  dragging: boolean
  dragOver: boolean
  /** The machine holds another agent to move past. */
  movable: boolean
  moveDownDisabled: boolean
  moveUpDisabled: boolean
  pending: boolean
  projectCount: number
  reveal: boolean
  selected: boolean
  /** New chat can also be dragged out to a chat zone. */
  splittable: boolean
  verbs: AgentHeadingVerbs
}

/** What a card says instead of its chat count: the live work it speaks for, else that its Bot Chat holds
 *  a reply nobody read. */
function useAgentCardRollup(agent: SimplifiedAgent, open: boolean, collapsedSessions: readonly SessionInfo[]) {
  const { t } = useI18n()
  const c = useHiddenAgentCopy()
  const botChat = useAgentBotChat(agent)
  const { summary, workingAttr } = useCollapsedLiveSummary(open, collapsedSessions, botChat)
  const look = { align: 'start', className: 'portal-collapsed-rollup--agent', slotKey: `agent:${agentKey(agent)}` } as const

  if (!summary.dominant && botChat.state === 'unread') {
    const line = <RollupLine {...look} segments={[{ text: c.unread, tone: 'muted' }]} state="unread" />

    return { line, spoken: c.unread, workingAttr }
  }

  return {
    line: summary.dominant ? <PortalCollapsedRollup {...look} summary={summary} /> : undefined,
    spoken: formatCollapsedRollupSpoken(summary, t.sidebar.row),
    workingAttr
  }
}

/** The agent's own row: tile, name, menus, New chat and disclosure. The list above it renders for
 *  every chat that starts, moves or ends; this draws again only when its own agent changes. */
const AgentCardHeading = memo(function AgentCardHeading({
  agent,
  chats,
  collapsedSessions,
  deviceOpen,
  dragging,
  dragOver,
  forcedOpen,
  hidden,
  listed,
  movable,
  moveDownDisabled,
  moveUpDisabled,
  open,
  pending,
  projectCount,
  reveal,
  selected,
  splittable,
  verbs
}: AgentCardHeadingProps) {
  const { t } = useI18n()
  const c = useHiddenAgentCopy()
  const caretRef = useCaretFlip(open)
  const outlineRef = useAgentOutline(selected, deviceOpen)
  const headingRef = useRevealWhenSelected<HTMLDivElement>(reveal)
  const connectionHydrating = useStoreSelector($hydratingSecondaryConnections, connections =>
    Boolean(agent.connectionId && connections.has(agent.connectionId))
  )
  const toggleLabel = `${open ? t.common.collapse : t.common.expand}: ${agent.label}`
  const hydrating = chats.value === 0 && !chats.more && connectionHydrating
  const rollup = useAgentCardRollup(agent, open, collapsedSessions)

  const chatSummary = chats.more
    ? t.simplifiedAgents.chatCountAtLeast(chats.value)
    : chats.value
      ? t.simplifiedAgents.chatCount(chats.value)
      : hydrating
        ? t.common.loading
        : t.simplifiedAgents.noChats
  const summary =
    projectCount > 0 ? `${projectCount === 1 ? '1 project' : `${projectCount} projects`} · ${chatSummary}` : chatSummary
  const bareCount = useCondensedChatCount(chats)
  const headerItems = useContributions(SIDEBAR_PROFILE_GROUP_HEADER_AREA)
  // The disclosure is offered only when folding would hide something: chats or plugin chrome.
  const foldable = listed || headerItems.length > 0

  return (
    <PortalAgentContextMenu
      agent={agent}
      hidden={hidden}
      moveDownDisabled={moveDownDisabled}
      moveUpDisabled={moveUpDisabled}
      onMove={movable ? verbs.onMove : undefined}
      onNewChat={() => verbs.onNewChat()}
      onOpen={verbs.onOpen}
      pending={pending}
    >
      <div
        className={cn('portal-agent-heading', dragging && DRAGGING)}
        data-active-agent={selected ? '' : undefined}
        data-drop-hover={dragOver ? 'true' : undefined}
        data-slot="agent-heading"
        data-working={rollup.workingAttr}
        draggable
        onContextMenu={event => event.stopPropagation()}
        onDragEnd={verbs.onDragEnd}
        onDragLeave={verbs.onDragLeave}
        onDragOver={verbs.onDragOver}
        onDragStart={verbs.onDragStart}
        onDrop={verbs.onDrop}
        onPointerDownCapture={verbs.onPointerDownCapture}
        ref={headingRef}
      >
        <svg aria-hidden="true" className="portal-agent-outline">
          <rect pathLength={1} ref={outlineRef} rx={9} ry={9} />
        </svg>
        <SimplifiedBotChatRow
          agent={agent}
          ariaLabel={rollup.spoken ? `${agent.label}, ${rollup.spoken}` : undefined}
          count={bareCount}
          fallbackSummary={summary}
          summary={rollup.line}
        />
        <PortalAgentMenu
          agent={agent}
          hidden={hidden}
          moveDownDisabled={moveDownDisabled}
          moveUpDisabled={moveUpDisabled}
          onMove={movable ? verbs.onMove : undefined}
          onNewChat={() => verbs.onNewChat()}
          onOpen={verbs.onOpen}
          pending={pending}
        />
        <Tip label={c.newChat}>
          <AgentNewChatButton
            agent={agent}
            aria-label={`${c.newChat}: ${agent.label}`}
            onClick={verbs.onNewChat}
            onPointerDown={splittable ? verbs.onNewChatDrag : undefined}
          />
        </Tip>
        {foldable && (
          <SearchHeldTip held={forcedOpen} label={toggleLabel} reason={t.simplifiedAgents.clearSearchToCollapse}>
            {reasonId => (
              <Button
                aria-describedby={reasonId}
                aria-expanded={open}
                aria-label={toggleLabel}
                className="portal-agent-collapse"
                disabled={forcedOpen}
                onClick={() => {
                  recordIaAction(open ? 'ia.section.agent_collapsed' : 'ia.section.agent_expanded')
                  verbs.onToggle()
                }}
                size="icon-xs"
                variant="ghost"
              >
                <span className="portal-caret-flip" ref={caretRef}>
                  <ChevronDown aria-hidden />
                </span>
              </Button>
            )}
          </SearchHeldTip>
        )}
      </div>
    </PortalAgentContextMenu>
  )
}, samePropsBy<AgentCardHeadingProps>({ agent: sameShallow, chats: sameShallow, collapsedSessions: sameList }))

/** An agent block inside its machine (1250:37611): colour tile, name over a second line, then the
 *  menu and a new chat (hover/focus affordances) and the disclosure, with its chats underneath.
 *  The list above it renders for every answer of every agent (projects, counts, chats); a card whose
 *  own values are the same must not draw again, or N agents answering cost N x N cards. */
const AgentCard = memo(function AgentCard({
  agent,
  open,
  deviceOpen,
  forcedOpen,
  hidden,
  chats,
  projectCount,
  listed,
  collapsedSessions,
  dragging,
  dragOver,
  dropEdge,
  run,
  pending,
  reveal,
  selected,
  screen,
  splittable,
  verbs: list,
  children
}: AgentCardProps) {
  const key = agentKey(agent)
  const index = run.keys.indexOf(key)
  const startNewChat = (event?: { ctrlKey?: boolean; metaKey?: boolean }) => {
    clearPendingPortalProjectNewChat()
    recordAction('session.new', 'click')
    recordIaAction('ia.new_session.agent_row')

    // Classic's rule: once main holds a chat, the card's "+" stacks a fresh tab
    // instead of replacing it; ⌘/⌃-click always stacks (HADESK-437).
    if (newChatOpensNewTab(event) && splittable) {
      list.onNewSessionSplit('center', newSessionSplitTarget(agent))

      return
    }

    startSimplifiedAgentSession(agent)
  }

  const verbs = useRowHandlers<AgentHeadingVerbs>({
    onDragEnd: list.onDragEnd,
    onDragLeave: event => list.onDragLeave(key, event),
    onDragOver: event => list.onDragOver(key, run, event),
    onDragStart: event => list.onDragStart(key, run, event),
    onDrop: event => list.onDrop(key, run, event),
    onMove: delta => {
      const keys = [...run.keys]
      const next = moveAgentOrder(run.machineKey, keys, key, delta)

      if (next !== keys) {
        persistAgentOrder(run.machineKey, keys, next)
      }
    },
    onNewChat: startNewChat,
    // Agent's New chat is a drag source too (HADESK-418): drop it on a chat zone's
    // strip/edge/center to create that agent's chat exactly there. The drag session owns the
    // gesture — a sub-threshold release stays the click above, and an engaged drag suppresses that
    // click so it never double-creates. The create callback clears the armed project itself (the
    // suppressed click can't).
    onNewChatDrag: event => {
      const target = newSessionSplitTarget(agent)

      startNewSessionDrag(
        placement => {
          clearPendingPortalProjectNewChat()
          list.onNewSessionSplit(placement.dir, {
            anchor: placement.anchor,
            before: placement.before,
            ...target
          })
        },
        event,
        { label: agent.label, ...target }
      )
    },
    onOpen: () => list.onOpenAgent(agent),
    onPointerDownCapture: event => {
      pressOrigins.set(event.currentTarget, event.target as Element)
    },
    onToggle: () => list.onToggle(key, open)
  })

  return (
    <div
      aria-current={selected ? 'true' : undefined}
      aria-label={qualifiedAgentLabel(agent.label, agent.gateway)}
      data-drop-edge={dropEdge}
      data-slot="agent-group"
      role="group"
    >
      <AgentCardHeading
        agent={agent}
        chats={chats}
        collapsedSessions={collapsedSessions}
        deviceOpen={deviceOpen}
        dragging={dragging}
        dragOver={dragOver}
        forcedOpen={forcedOpen}
        hidden={hidden}
        listed={listed}
        movable={run.keys.length > 1}
        moveDownDisabled={index >= run.keys.length - 1}
        moveUpDisabled={index <= 0}
        open={open}
        pending={pending}
        projectCount={projectCount}
        reveal={reveal}
        selected={selected}
        splittable={splittable}
        verbs={verbs}
      />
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
            {/* Each row reads its agent's screen once: only for the machine the list was read from. */}
            {screen && <AgentScreenRow agent={agent} />}
            {children}
          </>
        )}
      </PortalDisclosure>
    </div>
  )
}, samePropsBy<AgentCardProps>({ agent: sameShallow, chats: sameShallow, children: sameNode, collapsedSessions: sameList, run: sameRun }))

/** The one listed agent the chat on screen belongs to. Two rows can stand for the same backend agent; the one the chat was opened under is lit. */
function viewedAgentRow(input: {
  activeConnection: ReturnType<typeof $activeConnectionId.get>
  agents: readonly SimplifiedAgent[]
  owner: null | string
  viewedOwner: NonNullable<SessionOwnerScope>
}): string {
  const { viewedOwner } = input
  const viewedProfile =
    typeof viewedOwner === 'string' ? viewedOwner : viewedOwner.targetProfile || viewedOwner.profile

  const viewedConnection =
    typeof viewedOwner === 'object' ? viewedOwner.connectionId : (input.activeConnection ?? input.owner)

  const key = agentSidebarKey({ connectionId: viewedConnection, profile: viewedProfile })
  const rows = input.agents.filter(agent => agentKey(agent) === key)
  const openedAs = typeof viewedOwner === 'object' ? viewedOwner.profile : viewedProfile

  const row =
    rows.find(agent => agent.profile === openedAs) ?? rows.find(agent => agent.profile === viewedProfile) ?? rows[0]

  return row ? agentRowKey(row) : ''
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

interface MachineGroup {
  agents: SimplifiedAgent[]
  connectionId: null | string
  /** Every agent the roster puts on the machine, before search/filter narrowing. */
  total: number
  /** The machine's agents the user has not hidden. */
  visible: number
}

/** Group the roster on its machines, narrowed by the active search or status/archive filter, and
 *  keep a row for every saved machine the roster lists no agent for (`profiles: null`). */
function buildMachineGroups(
  agentList: PortalAgentGroupsProps['agents'],
  {
    filtering,
    hidden,
    offers,
    query
  }: { filtering: boolean; hidden: ReadonlySet<string>; offers: NewAgentOffer[]; query: string }
): Map<string, MachineGroup> {
  const groups = new Map<string, MachineGroup>()

  for (const agent of agentList.agents) {
    const key = machineOrderKey(agent.connectionId)
    const entry = groups.get(key) ?? { agents: [], connectionId: agent.connectionId, total: 0, visible: 0 }

    if (entry.connectionId === null && agent.connectionId !== null) {
      entry.connectionId = agent.connectionId
    }

    entry.total += 1

    const hiddenAgent = hidden.has(agentKey(agent))

    if (!hiddenAgent) {
      entry.visible += 1
    }

    const keep = query
      ? agentMatches(agentList, agent, query)
      : filtering
        ? !hiddenAgent && (agentList.sessionsByAgent.get(agentKey(agent))?.length ?? 0) > 0
        : !hiddenAgent

    if (keep) {
      entry.agents.push(agent)
    }

    groups.set(key, entry)
  }

  for (const offer of offers) {
    const key = machineOrderKey(offer.connectionId)

    if (!groups.has(key)) {
      groups.set(key, { agents: [], connectionId: offer.connectionId, total: 0, visible: 0 })
    }
  }

  return groups
}

/** The agents pinned in Bot Mode. Resolves the same owner (including aliases) as the menu that
 *  writes the pin. */
function pinnedAgentKeys(agents: SimplifiedAgent[], roster: RosterRow[], botMeta: BotMetaSnapshot): Set<string> {
  return new Set(
    agents.filter(agent => isBotPinned(screenBotOwnFirst(agentOwner(agent), roster), botMeta)).map(agentKey)
  )
}

const NO_PINNED: ReadonlySet<string> = new Set()
/** One empty list for every agent without chats: a new one each time would redraw its card. */
const NO_CHATS: SessionInfo[] = []

/** Split the visible siblings of one machine (and Bot Mode section) into the runs a card is moved
 *  within: pinned cards never trade places with the rest. */
function agentRuns(machineKey: string, siblings: SimplifiedAgent[], section: string, pinned: ReadonlySet<string>) {
  const keys = siblings.map(agentKey)
  const run = (scope: string, isPinned: boolean): AgentRun => ({
    keys: keys.filter(key => pinned.has(key) === isPinned),
    machineKey,
    scope: `${section}:${scope}`
  })
  const runs = { pinned: run('pinned', true), unpinned: run('unpinned', false) }

  return (agent: SimplifiedAgent) => (pinned.has(agentKey(agent)) ? runs.pinned : runs.unpinned)
}

export function PortalAgentGroups(props: PortalAgentGroupsProps) {
  const { t } = useI18n()
  const botMode = useBotModeLoaded()
  const b = useBots()
  const sectionsOf = useAgentSections()
  const botMeta = useStore($botMeta)
  const roster = useStore($lastRoster)
  const hidden = new Set(useStore($hiddenSidebarAgents))
  const allProjects = useStore($portalAgentProjects)
  const activeConnection = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const { agents, sessionsByAgent, owner } = props.agents
  const truncated = useStore($sessionProfilesTruncated)
  const usage = useStore($sessionProfilesUsage)
  const pages = useStore($agentChatPages)
  const machineOrder = useStore($portalMachineOrder)
  const query = props.query.trim().toLowerCase()
  const chatsOf = (agent: SimplifiedAgent) => sessionsByAgent.get(agentKey(agent)) ?? NO_CHATS
  // A card states its chats, never its open unsent drafts: those are views of a
  // draft tab, so counting one would make an agent with no history read "1 chat".
  const storedChatsOf = (agent: SimplifiedAgent) => chatsOf(agent).filter(row => !row.provisional)
  const [armedMachine, setArmedMachine] = useState<null | string>(null)
  const machineDragOrigin = useRef<MachineDragOrigin | null>(null)
  const [dragMachine, setDragMachine] = useState<null | string>(null)
  const [dragOverMachine, setDragOverMachine] = useState<null | string>(null)
  const [dragAgent, setDragAgent] = useState<null | { key: string; machineKey: string }>(null)
  const [dragOverAgent, setDragOverAgent] = useState<null | string>(null)
  // Bot Mode section reorder: the section ids in their one stored order (shared by every machine
  // and by the classic Bots pane), the heading in flight, and the section it would land on.
  const sectionOrder = useStore($botSections).map(section => section.id)
  const [dragSection, setDragSection] = useState<null | string>(null)
  const [dragOverSection, setDragOverSection] = useState<null | string>(null)

  // A release or cancel outside the row must still disarm it, or the next press would start a drag.
  useEffect(() => {
    if (!armedMachine) {
      return
    }

    const disarmed = () => {
      // A native drag owns the gesture until dragend; only a press that stayed a press winds down.
      if (!machineDragOrigin.current?.dragging) {
        setArmedMachine(null)
      }
    }

    window.addEventListener('pointercancel', disarmed)
    window.addEventListener('pointerup', disarmed)

    return () => {
      window.removeEventListener('pointercancel', disarmed)
      window.removeEventListener('pointerup', disarmed)
    }
  }, [armedMachine])

  // The page flags and usage counts are keyed by profile alone and come from the machine the list was read
  // from: they say nothing about a same-named profile on another machine.
  const chatCountOf = (agent: SimplifiedAgent) => {
    // While a search or filter narrows the list, the card states what matched — never the backend's
    // total for the profile, which would promise chats the list is not showing.
    if (query || props.filtering || props.hideMessaging) {
      return { more: false, value: storedChatsOf(agent).length }
    }

    const profile = agent.targetProfile || agent.profile
    const listed = machineOrderKey(agent.connectionId) === machineOrderKey(owner)

    return agentChatCount(
      storedChatsOf(agent).length,
      listed && Boolean(truncated[profile]),
      agentChatPage(pages, agentOwner(agent), owner)?.total ?? (listed ? usage[profile]?.sessions : undefined)
    )
  }

  // Read once for the list, as the one key it comes to: a click inside the same agent draws nothing
  // here, and one that changes agents draws the card it leaves and the card it lands on.
  // As the chat's own row: an unsent chat lights the agent it will be sent to, until its row goes (behind a page).
  // A group chat in front is nobody's own, so no card is lit.
  const viewedRow = useStoresSelector(
    [$focusedStoredSessionId, $groupChatInFront, $sessionOwnerHintsVersion, $sessionTiles, ...mainChatOwnerStores],
    () => {
      const focused = $focusedStoredSessionId.get()
      const viewedOwner = focused
        ? (tileOwnerRoute($sessionTiles.get(), props.allSessions, focused) ??
          knownSessionOwner(props.allSessions, focused) ??
          activeProfile)
        : mainChatOwner()

      return !viewedOwner || $groupChatInFront.get()
        ? ''
        : viewedAgentRow({
            activeConnection,
            agents,
            owner,
            viewedOwner
          })
    }
  )

  // Back from a group chat or a page the same card is lit again: the list stays where the user scrolled it.
  const [lastViewedRow, setLastViewedRow] = useState(viewedRow)

  if (viewedRow && viewedRow !== lastViewedRow) {
    setLastViewedRow(viewedRow)
  }

  const isHidden = (agent: SimplifiedAgent) => hidden.has(agentKey(agent))

  const hiddenAgents = agents.filter(isHidden)

  // The collapsed row counts the machine's listed agents, never their chats.
  const listedAgentCounts = countListedAgents(agents, hidden)

  // Group by canonical machine key so `null` and `'local'` never split "This device" into two
  // headings or remount the card tree when the local owner settles.
  const groups = buildMachineGroups(props.agents, {
    hidden,
    filtering: Boolean(props.filtering),
    offers: props.newAgent,
    query
  })

  const pinnedAgents = useMemo(
    () => (botMode ? pinnedAgentKeys(agents, roster, botMeta) : NO_PINNED),
    [agents, botMeta, botMode, roster]
  )

  for (const { agents: group } of groups.values()) {
    group.sort((a, b) => Number(pinnedAgents.has(agentKey(b))) - Number(pinnedAgents.has(agentKey(a))))
  }

  // The hook already ordered agent machines; sorting here places a saved machine with no agent in
  // its persisted slot too, so drag reorder and Move up / Move down agree with the rendered list.
  const machineLabels = new Map(props.newAgent.map(offer => [machineOrderKey(offer.connectionId), offer.label]))
  const orderedGroups = [...groups].sort(([aKey, a], [bKey, b]) =>
    compareMachineOrder(machineOrder, aKey, bKey, machineLabels.get(aKey) ?? aKey, machineLabels.get(bKey) ?? bKey)
  )

  // A machine keeps its row when it has agents to show, is a saved machine with none (an
  // unreachable remote), or a status/archive filter narrowed it to no chats — never when the user
  // hid its every agent (Hidden agents below the list is the way back), and never for a search,
  // which draws only the machines that matched.
  const machineKeys = orderedGroups
    .filter(
      ([, entry]) =>
        entry.agents.length > 0 ||
        (!query && (entry.total === 0 || (Boolean(props.filtering) && entry.visible > 0)))
    )
    .map(([key]) => key)
  const shownMachines = new Set(machineKeys)

  const moveMachine = (machineKey: string, delta: -1 | 1) => {
    const next = moveMachineOrder(machineKeys, machineKey, delta)

    if (next !== machineKeys) {
      persistMachineOrder(machineKeys, next)
    }
  }

  const sectionDragState: SectionDragState = {
    dragging: dragSection,
    dropTarget: dragOverSection,
    setDragging: setDragSection,
    setDropTarget: setDragOverSection
  }

  const verbs = useRowHandlers<AgentListVerbs>({
    onDragEnd: () => {
      setDragAgent(null)
      setDragOverAgent(null)
    },
    onDragLeave: (key, event) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
        setDragOverAgent(current => (current === key ? null : current))
      }
    },
    onDragOver: (key, run, event) => {
      if (
        !event.dataTransfer.types.includes(AGENT_DRAG_TYPE) ||
        dragAgent?.machineKey !== run.scope ||
        dragAgent.key === key
      ) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      setDragOverAgent(key)
    },
    onDragStart: (key, run, event) => {
      const target = pressOrigins.get(event.currentTarget) ?? (event.target as HTMLElement)

      // The card's own verbs are not a drag handle (nor the arrow's slot, which takes the press while a
      // search holds the arrow disabled).
      if (target.closest('.portal-agent-menu-trigger, .portal-agent-new, .portal-agent-collapse, .portal-agent-collapse-hold')) {
        event.preventDefault()

        return
      }

      event.stopPropagation()
      event.dataTransfer.effectAllowed = 'move'
      event.dataTransfer.setData(AGENT_DRAG_TYPE, key)
      setDragAgent({ key, machineKey: run.scope })
    },
    onDrop: (key, run, event) => {
      if (!event.dataTransfer.types.includes(AGENT_DRAG_TYPE) || dragAgent?.machineKey !== run.scope) {
        return
      }

      event.preventDefault()
      event.stopPropagation()

      const keys = [...run.keys]
      const next = reorderAgentList(run.machineKey, keys, dragAgent.key, key)

      if (next !== keys) {
        persistAgentOrder(run.machineKey, keys, next)
      }

      setDragAgent(null)
      setDragOverAgent(null)
    },
    onNewSessionSplit: (...args) => props.onNewSessionSplit?.(...args),
    onOpenAgent: props.onOpenAgent,
    onToggle: props.onToggle
  })

  const renderCard = (agent: SimplifiedAgent, run: AgentRun, deviceOpen: boolean) => {
    const key = agentKey(agent)
    const collapsedSessions = query
      ? chatsOf(agent)
      : chatsOf(agent).filter(row => !props.pinnedKeys?.has(sessionRowKey(row)))
    const projectCount = props.filtering
      ? 0
      : activePortalProjects(agentPortalProjectsFor(allProjects, agentOwner(agent)).projects).length
    const dragging = dragAgent?.key === key
    const dragOver = dragAgent?.machineKey === run.scope && dragOverAgent === key && !dragging

    return (
      <AgentCard
        agent={agent}
        chats={chatCountOf(agent)}
        collapsedSessions={collapsedSessions}
        deviceOpen={deviceOpen}
        dragging={dragging}
        dragOver={dragOver}
        dropEdge={dragOver && dragAgent ? reorderDropEdge(run.keys, dragAgent.key, key) : undefined}
        forcedOpen={Boolean(query)}
        hidden={isHidden(agent)}
        key={agentRowKey(agent)}
        listed={collapsedSessions.length > 0 || Boolean(props.hasMore?.(agent)) || projectCount > 0}
        open={Boolean(query) || (props.expanded[key] ?? true)}
        pending={props.pending !== null}
        projectCount={projectCount}
        reveal={(viewedRow || lastViewedRow) === agentRowKey(agent)}
        run={run}
        screen={botMode && machineOrderKey(agent.connectionId) === machineOrderKey(owner)}
        selected={viewedRow === agentRowKey(agent)}
        splittable={Boolean(props.onNewSessionSplit)}
        verbs={verbs}
      >
        {props.renderSessions(chatsOf(agent), agent)}
      </AgentCard>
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
      const runOf = agentRuns(machineKey, group, machineKey, pinnedAgents)

      return group.map(agent => renderCard(agent, runOf(agent), deviceOpen))
    }

    return blocks.map(block => {
      const id = JSON.stringify(['section', connectionId, block.id])
      const open = Boolean(query) || (props.expanded[id] ?? true)
      const runOf = agentRuns(machineKey, block.rows, `${machineKey}:${block.key}`, pinnedAgents)

      return (
        <PortalAgentSection
          count={block.rows.length}
          draggingClassName={DRAGGING}
          key={block.key}
          label={block.name || b.sections.unassigned}
          onToggle={query ? undefined : () => props.onToggle(id, open)}
          open={open}
          order={sectionOrder}
          reorderable={!query}
          sectionId={block.id}
          state={sectionDragState}
        >
          {open &&
            block.rows.map(agent => renderCard(agent, runOf(agent), deviceOpen))}
        </PortalAgentSection>
      )
    })
  }

  return (
    <>
      <FadeScroll className="portal-section-scroll" maxHeight="none" ref={props.scrollRef}>
        {orderedGroups.map(([machineKey, { connectionId, agents: group, total }]) => {
          // All-hidden machines, and machines a search matched nothing on, keep no orphan heading:
          // Hidden agents below the list (or clearing search) is the way back.
          if (!shownMachines.has(machineKey)) {
            return null
          }

          const gatewayId = JSON.stringify(['gateway', machineKey])
          const legacyLocalId = machineKey === 'local' ? JSON.stringify(['gateway', null]) : null
          const expandedOpen = props.expanded[gatewayId] ?? (legacyLocalId ? props.expanded[legacyLocalId] : undefined)
          const open = Boolean(query) || (expandedOpen ?? true)
          const machine = props.newAgent.find(offer => machineOrderKey(offer.connectionId) === machineKey)!
          const machineIndex = machineKeys.indexOf(machineKey)
          const machineDragging = dragMachine === machineKey
          const machineDropHover = dragOverMachine === machineKey && !machineDragging

          return (
            <div
              className={cn(machineDragging && DRAGGING)}
              data-drop-edge={
                machineDropHover && dragMachine ? reorderDropEdge(machineKeys, dragMachine, machineKey) : undefined
              }
              data-drop-hover={machineDropHover ? 'true' : undefined}
              data-open={open}
              data-slot="gateway-group"
              draggable={armedMachine === machineKey}
              key={JSON.stringify(['gateway', machineKey])}
              onDragEnd={() => {
                const origin = machineDragOrigin.current
                const foldsRow = !query && Boolean(origin?.dragging && origin.travelled <= MACHINE_CLICK_SLOP)

                machineDragOrigin.current = null
                setArmedMachine(null)
                setDragMachine(null)
                setDragOverMachine(null)

                // Blink may turn a click's jitter into a drag; that drag ending in place is the click.
                if (foldsRow) {
                  props.onToggle(gatewayId, open)
                }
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
                const origin = machineDragOrigin.current

                if (armedMachine !== machineKey || !origin || origin.machineKey !== machineKey) {
                  return
                }

                origin.dragging = true

                if (Number.isFinite(event.clientX) && Number.isFinite(event.clientY)) {
                  origin.travelled = Math.max(
                    origin.travelled,
                    Math.hypot(event.clientX - origin.x, event.clientY - origin.y)
                  )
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

                // A completed drop is a reorder, never the row's fold.
                machineDragOrigin.current = null
                setDragMachine(null)
                setDragOverMachine(null)
              }}
              // Native drag starts only from the machine's own name row: a press anywhere else (an
              // agent card, its chats) stays theirs, and a plain click on the row still folds it.
              onPointerDown={(event: PointerEvent<HTMLDivElement>) => {
                if (event.button !== 0 || !(event.target as HTMLElement).closest('.portal-machine-row')) {
                  machineDragOrigin.current = null
                  setArmedMachine(null)

                  return
                }

                machineDragOrigin.current = {
                  dragging: false,
                  machineKey,
                  travelled: 0,
                  x: event.clientX,
                  y: event.clientY
                }
                setArmedMachine(machineKey)
              }}
              onPointerMove={(event: PointerEvent<HTMLDivElement>) => {
                const origin = machineDragOrigin.current

                if (origin?.machineKey === machineKey && !origin.dragging) {
                  origin.travelled = Math.max(
                    origin.travelled,
                    Math.hypot(event.clientX - origin.x, event.clientY - origin.y)
                  )
                }
              }}
              onPointerUp={() => {
                if (machineDragOrigin.current?.dragging) {
                  return
                }

                machineDragOrigin.current = null
                setArmedMachine(current => (current === machineKey ? null : current))
              }}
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
                open={open}
                ownerSelector=".portal-machine-row"
              >
                {() => (
                  <div className="portal-machine-agents">
                    {group.length > 0 ? (
                      renderMachineAgents(connectionId, machineKey, group, open)
                    ) : machine.selected && machine.state !== 'open' ? null : (
                      <div className="portal-machine-empty" data-slot="gateway-empty">
                        <p className="portal-sidebar-empty">
                          {props.filtering && total > 0 ? t.sidebar.noFilterMatches : t.profiles.noProfiles}
                        </p>
                        {props.filtering && total > 0 && (
                          <Button
                            onClick={() => resetPortalSidebarFilters('click')}
                            size="xs"
                            type="button"
                            variant="ghost"
                          >
                            {t.sidebar.filter.resetToDefaults}
                          </Button>
                        )}
                      </div>
                    )}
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
