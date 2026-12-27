import { useStore } from '@nanostores/react'
import { Select as SelectPrimitive } from 'radix-ui'
import { type ReactElement, useCallback, useEffect, useEffectEvent, useRef, useState } from 'react'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ContextMenu, ContextMenuContent, ContextMenuTrigger } from '@/components/ui/context-menu'
import { KbdCombo } from '@/components/ui/kbd'
import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectSeparator } from '@/components/ui/select'
import { Tip } from '@/components/ui/tooltip'
import { useContributions } from '@/contrib/react/use-contributions'
import type { SessionInfo } from '@/hermes'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { ChevronDown, Message as IconMessage } from '@/lib/icons'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $defaultProfileRoute } from '@/store/default-profile'
import { recordAction } from '@/store/desktop-metrics'
import { $fleetRoster } from '@/store/fleet-roster'
import { recordIaAction } from '@/store/ia-metrics'
import { $bindings, bindingsFor } from '@/store/keybinds'
import { machineReachable, useMachineRowFactsOf } from '@/store/machine-status'
import { $portalProjectOrderByAgent, sortPortalProjects } from '@/store/portal-agent-order'
import {
  $portalAgentProjects,
  activePortalProjects,
  agentPortalProjectsFor,
  clearPendingPortalProjectNewChat,
  type PortalProject
} from '@/store/portal-projects'
import { $activeGatewayProfile, $newChatRoute, $profiles } from '@/store/profile'
import { $gatewayState, knownSessionOwner } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'
import { claimSimplifiedNewSession } from '@/store/simplified-new-session'

import { agentMachine } from '../../agent-settings/landing'
import { type NewSessionSplitHandler, startNewSessionDrag } from '../new-session-drag'
import { tileOwnerRoute } from '../session-tile-owner'

import { SIDEBAR_NEW_CHAT_AREA, type SidebarNewChatContribution } from './sidebar-actions'
import { useNewSessionCopy } from './simplified-new-session-copy'
import {
  newSessionSplitTarget,
  rankNewSessionAgents,
  sidebarNewChatOpensNewTab,
  startProjectSession,
  startSimplifiedAgentSession
} from './simplified-new-session-model'
import { CONTEXT_SPLIT_KIT, SplitSubmenu } from './split-submenu'
import {
  agentKey,
  agentOwner,
  agentRowKey,
  sessionAgentKey,
  type SimplifiedAgent,
  useSimplifiedAgents
} from './use-simplified-agents'

interface ChatDestination {
  agent: SimplifiedAgent
  disabled: boolean
  value: string
  project?: PortalProject
  hint?: string
}

export function useChatDestinations(ranked: SimplifiedAgent[], owner: string | null, open: boolean) {
  const { t } = useI18n()
  const roster = useStoreSelector($fleetRoster, value => (open ? value : null))
  const gateway = useStoreSelector($gatewayState, value => (open ? value : undefined))
  const facts = useMachineRowFactsOf()
  const order = useStoreSelector($portalProjectOrderByAgent, value => (open ? value : null))
  const all = useStoreSelector($portalAgentProjects, projects => (open ? projects : null))
  if (!all || !order) {
    return ranked.map<ChatDestination>(agent => ({ agent, disabled: false, value: agent.id }))
  }

  const unserved = new Set(roster?.agents.filter(agent => agent.reachable === false).map(agentRowKey))

  return ranked.flatMap<ChatDestination>(agent => {
    const id = agent.connectionId
    const ownState = agentMachine(id) === agentMachine(owner) ? gateway : undefined
    const disabled = unserved.has(agentRowKey(agent)) || !machineReachable(id, roster, facts(id), ownState)
    const active = activePortalProjects(agentPortalProjectsFor(all, agentOwner(agent)).projects)
    const projects = sortPortalProjects(active, order[agentKey(agent)])

    return [
      { agent, disabled, value: agent.id, hint: projects.length ? t.rightSidebar.noProjectTitle : undefined },
      ...projects.map(project => ({
        agent,
        disabled,
        project,
        value: `project:${JSON.stringify([agent.id, project.id])}`,
        hint: qualifiedAgentLabel(agent.label, agent.gateway)
      }))
    ]
  })
}

/** Classic's New session split affordances on the row: right-click "Open in split ▸", and a drag onto
 *  a chat zone's strip or edge that creates the chat there. A sub-threshold release stays the row's
 *  click, and an engaged drag suppresses it. */
function NewSessionSplitSource({
  children,
  label,
  onSplit,
  target
}: {
  children: ReactElement
  label: string
  onSplit?: NewSessionSplitHandler
  /** The owner the split chat gets: the agent the row's click would start. */
  target: ReturnType<typeof newSessionSplitTarget>
}) {
  const { t } = useI18n()

  if (!onSplit) {
    return children
  }

  const split: NewSessionSplitHandler = (dir, placement) => onSplit(dir, { ...placement, ...target })

  return (
    <ContextMenu>
      <ContextMenuTrigger
        asChild
        onPointerDown={event =>
          startNewSessionDrag(
            placement => split(placement.dir, { anchor: placement.anchor, before: placement.before }),
            event
          )
        }
      >
        {children}
      </ContextMenuTrigger>
      <ContextMenuContent aria-label={label}>
        <SplitSubmenu kit={CONTEXT_SPLIT_KIT} label={t.sidebar.row.openInSplit} onSplit={dir => split(dir)} />
      </ContextMenuContent>
    </ContextMenu>
  )
}

/** The modifier keys a click carries; the shortcut path has none. */
interface ClickModifiers {
  ctrlKey?: boolean
  metaKey?: boolean
}

export function SimplifiedNewSession({
  hidden = false,
  sessions,
  onFallback,
  onSplit
}: {
  /** Render nothing while keeping the shortcut claim mounted (e.g. while sidebar search owns the slot). */
  hidden?: boolean
  sessions: SessionInfo[]
  /** The host's own fresh-draft action, run when this row has no agent to start. A host that mounts
   *  the row purely as a picker omits it — the row then declines the shortcut rather than swallowing
   *  it (see `request`). */
  onFallback?: () => void
  /** Create the new chat as a tile instead (the classic row's "Open in split" and drag-to-edge). */
  onSplit?: NewSessionSplitHandler
}) {
  const { t } = useI18n()
  const c = useNewSessionCopy()
  const { agents, owner } = useSimplifiedAgents([])
  const profile = useStore($activeGatewayProfile)
  const profiles = useStore($profiles)
  const defaultRoute = useStore($defaultProfileRoute)

  // The viewed agent, not the viewed chat: switching between two chats of one agent leaves the
  // button (and its picker's every agent item) alone.
  const viewedAgent = useStoresSelector([$focusedStoredSessionId, $sessionTiles, $newChatRoute], () => {
    const focusedSessionId = $focusedStoredSessionId.get()
    // A draft on screen is owned by the agent pinned for it, not by the ambient profile.
    const viewedOwner = focusedSessionId
      ? (tileOwnerRoute($sessionTiles.get(), sessions, focusedSessionId) ??
        knownSessionOwner(sessions, focusedSessionId))
      : ($newChatRoute.get() ?? undefined)

    const viewedRoute: null | undefined | { connectionId: null | string; profile: string; targetProfile?: string } =
      typeof viewedOwner === 'string' ? { connectionId: owner, profile: viewedOwner } : viewedOwner

    return agentSidebarKey({
      connectionId: viewedRoute?.connectionId ?? owner,
      profile: viewedRoute?.targetProfile || (viewedRoute?.profile ?? profile)
    })
  })
  const bindings = useStore($bindings)
  const shortcut = bindingsFor('session.new', bindings)[0]
  const [open, setOpen] = useState(false)
  const splitButton = useRef<HTMLDivElement>(null)
  const [pickerWidth, setPickerWidth] = useState<number>()

  const measure = useCallback((entries: readonly ResizeObserverEntry[]) => {
    if (entries[0]) {
      setPickerWidth(entries[0].contentRect.width)
    }
  }, [])

  useResizeObserver(measure, splitButton)
  const picked = useRef(false)

  const ranked = rankNewSessionAgents(agents, sessions, owner, viewedAgent)
  const projects = useContributions(SIDEBAR_NEW_CHAT_AREA).some(
    ({ data }) => (data as SidebarNewChatContribution)?.projects === true
  )
  const destinations = useChatDestinations(ranked, owner, projects && open)
  const showPicker = useStoreSelector(
    $portalAgentProjects,
    all =>
      agents.length > 1 ||
      (projects && agents.length === 1 && !!all[agentKey(agents[0])]?.projects.some(p => !p.archived))
  )

  const savedLocalDefault =
    defaultRoute &&
    agentMachine(defaultRoute.connectionId) === agentMachine(owner) &&
    profiles.some(item => item.name === defaultRoute.profile)
      ? defaultRoute.profile
      : null

  const defaultProfile = savedLocalDefault ?? profiles.find(item => item.is_default)?.name ?? 'default'

  // The button's own target: the agent of the chat being viewed (so, after a pick, the agent just
  // used), else the most recently used one.
  const selected = agents.find(agent => agentKey(agent) === viewedAgent) ?? ranked[0]

  const targetLabel = selected ? qualifiedAgentLabel(selected.label, selected.gateway) : c.newSessionIn

  function changeOpen(next: boolean) {
    if (next && !open) {
      picked.current = false

      recordIaAction('ia.new_session.sidebar')

      recordIaAction('ia.new_session.picker_opened')

      if (!$focusedStoredSessionId.get()) {
        recordIaAction('ia.new_session.picker_on_new')
      }
    } else if (!next && open && !picked.current) {
      recordIaAction('ia.new_session.dismissed')
    }

    setOpen(next)
  }

  /** Classic's workspace "+" rule for a click (HADESK-437, #166424): once main holds a chat the new
   *  chat stacks as a tab instead of replacing it, and a ⌘/⌃-click always stacks. A Webapp tab's
   *  plain click stays navigation (its URL names main). The keyboard shortcut passes no click and
   *  keeps its own behaviour (⌘T is the new-tab chord). */
  function stackedAsTab(click: ClickModifiers | undefined, target: Parameters<NewSessionSplitHandler>[1]): boolean {
    if (!click || !onSplit || !sidebarNewChatOpensNewTab(click)) {
      return false
    }

    onSplit('center', target)

    return true
  }

  /** The row's command. Answers whether it opened a chat, so the keyboard shortcut falls back to the
   *  shell's own fresh draft when this row has nothing to start (see the claim below). */
  function request(click?: ClickModifiers): boolean {
    picked.current = true
    changeOpen(false)

    if (selected) {
      recordIaAction('ia.new_session.specific')
      clearPendingPortalProjectNewChat()

      if (!stackedAsTab(click, newSessionSplitTarget(selected))) {
        startSimplifiedAgentSession(selected)
      }

      return true
    }

    if (!onFallback) {
      return false
    }

    clearPendingPortalProjectNewChat()

    if (!stackedAsTab(click, {})) {
      onFallback()
    }

    return true
  }

  // A pick IS the action: it opens a new chat with that agent (or a blank one) at once, and never
  // re-targets the button behind the user's back. A pick is a click, so it follows the same tab rule.
  function pick(id: string) {
    picked.current = true
    const target = destinations.find(item => item.value === id)
    if (id !== 'blank' && (!target || target.disabled)) {
      return
    }

    recordIaAction(target ? 'ia.new_session.specific' : 'ia.new_session.default')
    if (target?.project) {
      const key = agentKey(target.agent)
      const ids = sessions.filter(row => sessionAgentKey(row, owner) === key).map(row => row.id)
      startProjectSession(target.agent, target.project, ids, onSplit, sidebarNewChatOpensNewTab({}))
      return
    }

    const agent = target?.agent ?? { connectionId: owner, profile: defaultProfile }
    clearPendingPortalProjectNewChat()
    if (!stackedAsTab({}, newSessionSplitTarget(agent))) {
      startSimplifiedAgentSession(agent)
    }
  }

  const onCommand = useEffectEvent(() => {
    recordIaAction('ia.new_session.command')

    return request()
  })

  // The claim answers the shortcut: a row with no agent to start and no fresh-draft action of its own
  // (a picker-only mount) returns false, so `session.new` runs the shell's own draft instead of
  // swallowing the chord on a row the user cannot reach.
  useEffect(() => claimSimplifiedNewSession(() => onCommand()), [])

  if (hidden) {
    return null
  }

  const button = (
    <Button
      aria-label={t.sidebar.nav['new-session']}
      className="portal-new-session-main"
      onClick={event => {
        recordAction('session.new', 'click')
        recordIaAction('ia.new_session.sidebar')
        request(event)
      }}
      variant="ghost"
    >
      <IconMessage aria-hidden className="portal-new-session-icon" />
      <span className="portal-new-session-label">{t.sidebar.nav['new-session']}</span>
      {shortcut && <KbdCombo aria-hidden className="portal-kbd" combo={shortcut} data-slot="new-session-shortcut" />}
    </Button>
  )

  return (
    <div className="portal-new-session" data-slot="new-session-split" ref={splitButton}>
      <NewSessionSplitSource
        label={t.sidebar.nav['new-session']}
        onSplit={onSplit}
        target={newSessionSplitTarget(selected)}
      >
        {button}
      </NewSessionSplitSource>
      {showPicker && (
        <Select
          onOpenChange={changeOpen}
          onValueChange={pick}
          open={open}
          // Never a held selection: picking the button's current agent must fire too.
          value=""
        >
          <Tip className={open ? 'hidden' : undefined} label={`${c.newSessionIn}: ${targetLabel}`}>
            <SelectPrimitive.Trigger asChild>
              <Button
                aria-label={`${c.newSessionIn}: ${targetLabel}`}
                className="portal-new-session-picker"
                variant="ghost"
              >
                {selected && <AgentOrb connectionId={selected.connectionId} profile={selected.profile} size={20} />}
                <ChevronDown aria-hidden className="portal-section-chevron" />
              </Button>
            </SelectPrimitive.Trigger>
          </Tip>
          <SelectContent align="end" className="new-session-picker" style={{ width: pickerWidth }}>
            <SelectGroup>
              <SelectLabel className="new-session-picker-label">{c.newSessionIn}</SelectLabel>
              {destinations.map(({ agent, disabled, hint, project, value }) => (
                <SelectItem
                  aria-label={[project?.name, qualifiedAgentLabel(agent.label, agent.gateway), !project && hint].filter(Boolean).join(' · ')}
                  aria-labelledby={undefined}
                  className="new-session-option"
                  disabled={disabled}
                  key={value}
                  textValue={project?.name ?? agent.label}
                  value={value}
                >
                  {project ? (
                    <span aria-hidden className="new-session-option-tile ms-4">
                      <Codicon name={project.icon || 'folder'} style={{ color: project.color ?? undefined }} />
                    </span>
                  ) : (
                    <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={22} />
                  )}
                  <span className="new-session-option-name">
                    <span className="truncate">{project?.name ?? agent.label}</span>
                    {hint && <span className="new-session-option-hint">{hint}</span>}
                  </span>
                  {!project && agent.label !== agent.gateway && <span className="new-session-option-meta">{agent.gateway}</span>}
                </SelectItem>
              ))}
              <SelectSeparator />
              <SelectItem className="new-session-option" textValue={c.blank} value="blank">
                <span aria-hidden className="new-session-option-tile">
                  <Codicon name="circle-outline" />
                </span>
                <span className="new-session-option-name">
                  {c.blank}
                  <span className="new-session-option-hint">{c.blankHint}</span>
                </span>
              </SelectItem>
            </SelectGroup>
          </SelectContent>
        </Select>
      )}
    </div>
  )
}
