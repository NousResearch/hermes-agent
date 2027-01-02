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
import type { SessionInfo } from '@/hermes'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { ChevronDown, Message as IconMessage } from '@/lib/icons'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { botRosterKey } from '@/plugins/hermes-bots/data'
import { bumpBotOpenGeneration } from '@/plugins/hermes-bots/shared'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $hermesStarting } from '@/store/boot'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $defaultProfileRoute } from '@/store/default-profile'
import { recordAction } from '@/store/desktop-metrics'
import { recordIaAction } from '@/store/ia-metrics'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $bindings, bindingsFor } from '@/store/keybinds'
import { clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import { $activeGatewayProfile, $newChatRoute, $profiles, defaultAgentDisplayName } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, knownSessionOwner } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { supersedeSessionOpens } from '@/store/session-open-turn'
import { $sessionTiles } from '@/store/session-states'
import { $newSessionAgent, claimSimplifiedNewSession } from '@/store/simplified-new-session'

import { agentMachine } from '../../agent-settings/landing'
import { type NewSessionSplitHandler, startNewSessionDrag } from '../new-session-drag'
import { tileOwnerRoute } from '../session-tile-owner'

import { gatewayLabel, localMachineTitle } from './gateway-group-model'
import { useNewSessionCopy } from './simplified-new-session-copy'
import {
  $frontWorkspaceAgent,
  $openingAgentKey,
  newSessionSplitTarget,
  rankNewSessionAgents,
  sidebarNewChatOpensNewTab,
  startSimplifiedAgentSession
} from './simplified-new-session-model'
import { CONTEXT_SPLIT_KIT, SplitSubmenu } from './split-submenu'
import { agentKey, useSimplifiedAgents } from './use-simplified-agents'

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
  const registry = useStore($connectionsRegistry)

  // The viewed agent, not the viewed chat: switching between two chats of one agent leaves the
  // button (and its picker's every agent item) alone.
  const chatAgent = useStoresSelector([$focusedStoredSessionId, $sessionTiles, $newChatRoute], () => {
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
  const workspaceAgent = useStore($frontWorkspaceAgent)
  const openingKey = useStore($openingAgentKey)

  const opening = openingKey
    ? agents.find(
        agent => botRosterKey({ connectionId: agent.connectionId ?? undefined, name: agent.profile }) === openingKey
      )
    : undefined

  const frontAgent = opening ?? workspaceAgent
  const viewedAgent = frontAgent ? agentKey(frontAgent) : chatAgent
  const bindings = useStore($bindings)
  // session.new always takes main. Advertise it only when the plain click does too.
  const stacks = useStoresSelector(
    [$showsAdvancedChrome, $hermesStarting, $activeSessionId, $selectedStoredSessionId],
    () => sidebarNewChatOpensNewTab({})
  )
  const shortcut = onSplit && stacks ? undefined : bindingsFor('session.new', bindings)[0]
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

  const savedLocalDefault =
    defaultRoute &&
    agentMachine(defaultRoute.connectionId) === agentMachine(owner) &&
    profiles.some(item => item.name === defaultRoute.profile)
      ? defaultRoute.profile
      : null

  const defaultProfile = savedLocalDefault ?? profiles.find(item => item.is_default)?.name ?? 'default'

  // The button's own target: the agent of the chat being viewed (so, after a pick, the agent just
  // used), else the most recently used one.
  const viewed = agents.find(agent => agentKey(agent) === viewedAgent)

  const followed = viewed ?? ranked[0]

  // A group chat in front names the agent exactly. The roster only labels it: a machine it does not
  // list must not turn into another agent.
  const selected = !opening && workspaceAgent
    ? {
        label: viewed?.label ?? defaultAgentDisplayName(workspaceAgent.profile),
        gateway: viewed?.gateway ?? gatewayLabel(workspaceAgent.connectionId, registry, localMachineTitle(t)),
        ...workspaceAgent
      }
    : followed

  useEffect(() => {
    $newSessionAgent.set(followed ?? null)

    return () => $newSessionAgent.set(null)
  }, [followed])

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

  /** The new chat is the later request, so an agent's chat still on its way must not cover it. */
  function supersedePendingOpen() {
    if ($pendingBotOpen.get()) {
      bumpBotOpenGeneration()
      supersedeSessionOpens()
    }
  }

  /** The row's command. Answers whether it opened a chat, so the keyboard shortcut falls back to the
   *  shell's own fresh draft when this row has nothing to start (see the claim below). */
  function request(click?: ClickModifiers): boolean {
    picked.current = true
    changeOpen(false)

    if (selected) {
      supersedePendingOpen()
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
    const agent = agents.find(item => item.id === id)

    if (agent) {
      recordIaAction('ia.new_session.specific')
    } else {
      recordIaAction('ia.new_session.default')
    }

    supersedePendingOpen()
    const target = agent ?? { connectionId: owner, profile: defaultProfile }
    clearPendingPortalProjectNewChat()

    if (!stackedAsTab({}, newSessionSplitTarget(target))) {
      startSimplifiedAgentSession(target)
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
      {agents.length > 1 && (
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
              {ranked.map(agent => (
                <SelectItem
                  aria-label={qualifiedAgentLabel(agent.label, agent.gateway)}
                  aria-labelledby={undefined}
                  className="new-session-option"
                  key={agent.id}
                  textValue={agent.label}
                  value={agent.id}
                >
                  <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={22} />
                  <span className="new-session-option-name">{agent.label}</span>
                  {agent.label === agent.gateway ? null : <span className="new-session-option-meta">{agent.gateway}</span>}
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
