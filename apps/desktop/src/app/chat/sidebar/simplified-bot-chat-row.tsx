import { type ReactNode, useId, useMemo } from 'react'

import { type SessionStatusDotProps, useSessionDotState } from '@/app/chat/session-status-dot'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { OverflowTip, Tip } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $lastRoster, botRosterKey, botSourceStatus } from '@/plugins/hermes-bots/data'
import { $confirmedBotTurns, $lostBotFeeds, botUnreadKey } from '@/plugins/hermes-bots/remote-roster'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { botWorkspaceOwnerKey } from '@/plugins/hermes-bots/routing'
import { botChatPresentation, hydrateRosterBot, listedRosterBot } from '@/plugins/hermes-bots/row-helpers'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { recordIaAction } from '@/store/ia-metrics'
import type { SessionDotState } from '@/store/session-dot-state'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'
import { $unseenBotReplies, ownerUnreadId } from '@/store/session-unread'
import { $groupChatInFront } from '@/store/workspace-focus'

import { startSimplifiedAgentSession } from './simplified-new-session-model'
import type { SimplifiedAgent } from './use-simplified-agents'

/** Whether Bot Mode's code is running in this window: enabled and loaded. An enabled plugin that failed
 *  (or has not finished) loading has nothing to route into, so the sidebar treats it as off. */
export function useBotModeLoaded(): boolean {
  return useStoreSelector($pluginRecords, records => records[BOT_MODE_ID]?.status === 'loaded')
}

/** The agent as the roster keys it, before what the roster knows of it is filled in. */
function rosterRowOf(agent: SimplifiedAgent): RosterRow {
  return {
    name: agent.profile,
    connectionId: agent.connectionId ?? undefined,
    connectionKind: agent.connectionKind,
    connectionLabel: agent.gateway,
    targetProfile: agent.targetProfile || agent.profile,
    sourceScoped: Boolean(agent.connectionId)
  }
}

/** Open an agent's own Bot Chat from outside its card. False when Bot Mode is not running here to open it. */
export function openAgentBotChat(agent: SimplifiedAgent): boolean {
  if ($pluginRecords.get()[BOT_MODE_ID]?.status !== 'loaded') {
    return false
  }

  void openRosterBot(hydrateRosterBot(rosterRowOf(agent), $lastRoster.get()), { label: agent.label })

  return true
}

interface BotChatSource extends Pick<
  SessionStatusDotProps,
  'logicalSessionId' | 'ownerMarker' | 'remoteStatus' | 'storedSessionId'
> {
  key: string
}

/** What the agent's own Bot Chat is doing. No list shows that chat, so its card has to: the same state
 *  the Bots pane's row marks, but unread only for a reply known to be there. Idle while Bot Mode is off, when the card opens no Bot Chat. */
export function useAgentBotChat(agent: SimplifiedAgent): {
  id: null | string
  marker: string | undefined
  state: SessionDotState
} {
  const botMode = useBotModeLoaded()

  // Read as one key: the roster changes with every message, the chat it names hardly ever.
  const source = useStoreSelector($lastRoster, roster => {
    const bot = hydrateRosterBot(rosterRowOf(agent), roster)
    const chat = botChatPresentation(bot, botSourceStatus(bot).available)

    return JSON.stringify({
      key: botUnreadKey(bot),
      logicalSessionId: bot.canonical_session?.id,
      ownerMarker: chat.ownerMarker,
      remoteStatus: chat.remoteStatus,
      storedSessionId: chat.canonicalSessionId
    } satisfies BotChatSource)
  })

  const chat = useMemo(() => JSON.parse(source) as BotChatSource, [source])
  const confirmedTurn = useStoreSelector($confirmedBotTurns, turns => turns[chat.key])
  const feedLost = useStoreSelector($lostBotFeeds, lost => lost[chat.key])
  const state = useSessionDotState({ ...chat, confirmedTurn, feedLost })
  const { ownerMarker } = chat
  const marker = ownerMarker && ownerUnreadId(ownerMarker.id, ownerMarker.profile, ownerMarker.connectionId)
  const replied = useStoreSelector($unseenBotReplies, replies => Boolean(marker && replies[marker]))
  const known = botMode && (state !== 'unread' || replied)

  return { id: chat.storedSessionId, marker: botMode ? marker : undefined, state: known ? state : 'idle' }
}

function botChatAriaProps(ariaLabel: string | undefined, nameId: string, subtitleId: string, hasSubtitle: boolean) {
  if (ariaLabel) {
    return { 'aria-label': ariaLabel }
  }

  return {
    'aria-describedby': hasSubtitle ? subtitleId : undefined,
    'aria-labelledby': nameId
  }
}

/** The card's second line at rest: the bare count where slim and rows ask for it (the whole line
 *  stays what a screen reader hears), else the roster's description or the fallback on a card. */
function restingSubtitle(
  appearance: 'card' | 'hidden',
  count: string | undefined,
  description: string | undefined,
  fallbackSummary: ReactNode
): ReactNode {
  if (count !== undefined) {
    return (
      <>
        <span aria-hidden>{count}</span>
        {fallbackSummary && <span className="sr-only">{fallbackSummary}</span>}
      </>
    )
  }

  return appearance === 'card' ? description || fallbackSummary : undefined
}

interface SimplifiedBotChatRowProps {
  agent: SimplifiedAgent
  appearance?: 'card' | 'hidden'
  ariaLabel?: string
  summary?: ReactNode
  /** The card's second line when the roster has no description for the agent. */
  fallbackSummary?: ReactNode
  /** Slim and rows (store/portal-sidebar-style.ts): the bare chat count shown in place of the second
   *  line ('' when there are none); `fallbackSummary` stays what a screen reader hears. */
  count?: string
  onOpen?: () => void
}

export function SimplifiedBotChatRow({
  agent,
  appearance = 'card',
  ariaLabel,
  summary,
  fallbackSummary,
  count,
  onOpen
}: SimplifiedBotChatRowProps) {
  // An agent's own ongoing chat is Bot Mode's. With the plugin off the agent is still a profile:
  // its name starts a new chat with it, as New chat does.
  const botMode = useBotModeLoaded()
  const nameId = useId()
  const subtitleId = useId()
  const own = rosterRowOf(agent)
  // This agent's own roster row: one agent's news must not redraw every agent's row.
  const listed = useStoreSelector($lastRoster, roster => listedRosterBot(own, roster))
  const bot = hydrateRosterBot(own, listed ? [listed] : [])
  const key = botRosterKey(bot)
  const subtitle = summary || restingSubtitle(appearance, count, bot.description, fallbackSummary)
  const loading = useStoreSelector($pendingBotOpen, pending => pending?.key === key)

  // This row's own flag, not the focused id: opening any chat re-renders only the rows it lights.
  const selected = useStoresSelector([$focusedStoredSessionId, $groupChatInFront, $sessionTiles, $openBotChat], () => {
    const focused = $focusedStoredSessionId.get()
    const opened = $openBotChat.get()
    const tile = $sessionTiles.get().find(item => item.storedSessionId === focused)

    return (
      Boolean(focused) &&
      !$groupChatInFront.get() &&
      ((tile?.workspaceMode === 'bots' &&
        tile.workspaceOwnerKey === botWorkspaceOwnerKey(bot) &&
        tile.workspaceTabTitle === CANONICAL_CHAT_TITLE) ||
        (opened?.key === key && (opened.openedSessionId === focused || opened.openedRegistryId === focused)))
    )
  })

  return (
    <Tip label={appearance === 'hidden' ? qualifiedAgentLabel(agent.label, agent.gateway) : undefined}>
      <RowButton
        {...botChatAriaProps(ariaLabel, nameId, subtitleId, Boolean(subtitle))}
        aria-busy={loading || undefined}
        aria-current={selected ? 'page' : undefined}
        className="portal-agent-chat"
        data-appearance={appearance}
        disabled={loading}
        onClick={() => {
          recordIaAction('ia.session.opened_agent')

          if (onOpen) {
            onOpen()
          } else if (botMode) {
            // The toast names the agent as this row does, never by another name the roster holds.
            void openRosterBot(bot, { label: agent.label })
          } else {
            startSimplifiedAgentSession(agent)
          }
        }}
      >
        {appearance !== 'hidden' &&
          (loading ? (
            <span className="portal-agent-avatar grid place-items-center">
              <Codicon className="animate-spin" name="loading" />
            </span>
          ) : (
            <AgentOrb className="portal-agent-avatar" connectionId={agent.connectionId} profile={agent.profile} />
          ))}
        <span className="portal-agent-text">
          <OverflowTip
            label={appearance === 'hidden' ? undefined : agent.label}
            rowSelector="[data-slot='agent-heading']"
          >
            <span className="portal-agent-name" id={nameId}>
              {agent.label}
            </span>
          </OverflowTip>
          {subtitle && (
            <span className="portal-agent-subtitle" id={subtitleId}>
              {subtitle}
            </span>
          )}
        </span>
      </RowButton>
    </Tip>
  )
}
