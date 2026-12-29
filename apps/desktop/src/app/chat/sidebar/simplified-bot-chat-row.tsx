import { type ReactNode, useId } from 'react'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { OverflowTip, Tip } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { $openBotChat, $pendingBotOpen } from '@/plugins/hermes-bots/bot-state'
import { CANONICAL_CHAT_TITLE } from '@/plugins/hermes-bots/canonical-chat'
import { $lastRoster, botRosterKey } from '@/plugins/hermes-bots/data'
import { openRosterBot } from '@/plugins/hermes-bots/roster-actions'
import { botWorkspaceOwnerKey } from '@/plugins/hermes-bots/routing'
import { hydrateRosterBot, listedRosterBot } from '@/plugins/hermes-bots/row-helpers'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { recordIaAction } from '@/store/ia-metrics'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { noteUserSessionOpen } from '@/store/session-open-intent'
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

  const own: RosterRow = {
    name: agent.profile,
    connectionId: agent.connectionId ?? undefined,
    connectionKind: agent.connectionKind,
    connectionLabel: agent.gateway,
    targetProfile: agent.targetProfile || agent.profile,
    sourceScoped: Boolean(agent.connectionId)
  }
  // This agent's own roster row: one agent's news must not redraw every agent's row.
  const listed = useStoreSelector($lastRoster, roster => listedRosterBot(own, roster))
  const bot = hydrateRosterBot(own, listed ? [listed] : [])

  const key = botRosterKey(bot)
  const subtitle = summary || restingSubtitle(appearance, count, bot.description, fallbackSummary)
  const loading = useStoreSelector($pendingBotOpen, pending => pending?.key === key)

  // This row's own flag, not the focused id: opening any chat re-renders only the rows it lights.
  const selected = useStoresSelector([$focusedStoredSessionId, $sessionTiles, $openBotChat], () => {
    const focused = $focusedStoredSessionId.get()
    const opened = $openBotChat.get()
    const tile = $sessionTiles.get().find(item => item.storedSessionId === focused)

    return (
      Boolean(focused) &&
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
            // A bot row opens its chat the way a session row does, but through
            // Bot Mode's own door. Record the explicit open so the narrow Chats
            // drawer dismisses even when that chat is already on screen.
            noteUserSessionOpen()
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
