import { useStore } from '@nanostores/react'
import { type ReactNode, useId } from 'react'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { OverflowTip, Tip } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $lastRoster, botRosterKey } from '@/plugins/hermes-bots/data'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { botWorkspaceOwnerKey } from '@/plugins/hermes-bots/routing'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { recordIaAction } from '@/store/ia-metrics'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'

import { startSimplifiedAgentSession } from './simplified-new-session-model'
import type { SimplifiedAgent } from './use-simplified-agents'

/** Whether Bot Mode's code is running in this window: enabled and loaded. An enabled plugin that failed
 *  (or has not finished) loading has nothing to route into, so the sidebar treats it as off. */
export function useBotModeLoaded(): boolean {
  return useStoreSelector($pluginRecords, records => records[BOT_MODE_ID]?.status === 'loaded')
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

function resolveAgentRosterBot(
  agent: SimplifiedAgent,
  roster: readonly RosterRow[]
): { bot: RosterRow; description: string | undefined; key: string } {
  const fallbackBot: RosterRow = {
    name: agent.profile,
    connectionId: agent.connectionId ?? undefined,
    connectionKind: agent.connectionKind,
    connectionLabel: agent.gateway,
    targetProfile: agent.targetProfile || agent.profile,
    sourceScoped: Boolean(agent.connectionId)
  }

  const key = botRosterKey(fallbackBot)
  const isLocal = !agent.connectionId || agent.connectionId === 'local'

  const matched =
    roster.find(row => botRosterKey(row) === key) ??
    (isLocal
      ? roster.find(
          row => (!row.connectionId || row.connectionId === 'local') && !row.remoteSource && row.name === agent.profile
        )
      : undefined)

  const bot: RosterRow = matched
    ? {
        ...matched,
        ...fallbackBot,
        canonical_session: matched.canonical_session,
        last_session: matched.last_session
      }
    : fallbackBot

  return { bot, description: matched?.description, key }
}

interface SimplifiedBotChatRowProps {
  agent: SimplifiedAgent
  appearance?: 'card' | 'hidden'
  ariaLabel?: string
  summary?: ReactNode
  /** The card's second line when the roster has no description for the agent. */
  fallbackSummary?: ReactNode
  onOpen?: () => void
}

export function SimplifiedBotChatRow({
  agent,
  appearance = 'card',
  ariaLabel,
  summary,
  fallbackSummary,
  onOpen
}: SimplifiedBotChatRowProps) {
  const opened = useStore($openBotChat)
  const pending = useStore($pendingBotOpen)
  const focused = useStore($focusedStoredSessionId)
  const tiles = useStore($sessionTiles)
  const roster = useStore($lastRoster)
  // An agent's own ongoing chat is Bot Mode's. With the plugin off the agent is still a profile:
  // its name starts a new chat with it, as New chat does.
  const botMode = useBotModeLoaded()
  const nameId = useId()
  const subtitleId = useId()

  const { bot, description, key } = resolveAgentRosterBot(agent, roster)
  const subtitle = summary || (appearance === 'card' ? description || fallbackSummary : undefined)
  const loading = pending?.key === key

  const tile = tiles.find(item => item.storedSessionId === focused)

  const selected =
    Boolean(focused) &&
    ((tile?.workspaceMode === 'bots' &&
      tile.workspaceOwnerKey === botWorkspaceOwnerKey(bot) &&
      tile.workspaceTabTitle === CANONICAL_CHAT_TITLE) ||
      (opened?.key === key && (opened.openedSessionId === focused || opened.openedRegistryId === focused)))

  return (
    <Tip label={appearance === 'hidden' ? `${agent.label} · ${agent.gateway}` : undefined}>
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
            <span className="portal-agent-avatar">
              <Codicon className="animate-spin" name="loading" />
            </span>
          ) : (
            <AgentOrb className="portal-agent-avatar" connectionId={agent.connectionId} profile={agent.profile} />
          ))}
        <span className="portal-agent-text">
          <OverflowTip label={appearance === 'hidden' ? undefined : agent.label}>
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
