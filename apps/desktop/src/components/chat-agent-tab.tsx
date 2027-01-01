import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useNavigate } from 'react-router'

import { agentPageHref } from '@/app/agent-settings/landing'
import { useChatHeaderIdentity } from '@/components/chat-header-identity-slot'
import { compactChatTabsNow } from '@/components/pane-shell/tree/renderer/compact-chat-tabs'
import {
  $workspaceOwnerChats,
  $workspaceOwnerLabels,
  workspaceOwnerChatName
} from '@/components/pane-shell/workspace-scope'
import { type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Tip } from '@/components/ui/tooltip'
import { translateNow } from '@/i18n'
import type { ChatHeaderIdentity } from '@/lib/chat-header-identity'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $chatAgentChipCompact } from '@/store/chat-agent-chip'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $botChatScopes, $sessionTiles, type SessionTile, type SessionTileWorkspaceScope } from '@/store/session-states'
import { $portalShell } from '@/store/shell-variant'

type ChatTabScope = {
  workspaceMode?: SessionTileWorkspaceScope['workspaceMode']
  workspaceOwnerKey?: string
  workspaceTabTitle?: string
}

/** A bot-mode agent chat is a bot-scoped tab that owns a caption. Side threads
 *  opened from Sessions have no workspace title; the tab keeps its plain name.
 *  Mirrors `workspaceSessionRenameable` so core never imports a plugin. */
export function isCanonicalBotChatScope(scope: ChatTabScope | undefined): boolean {
  return scope?.workspaceMode === 'bots' && Boolean(scope.workspaceTabTitle)
}

/** The scope a session tab was opened under — the tile's own record, or the
 *  main tab's remembered Bot Mode scope. Legacy tiles carry no mode, so they
 *  fall back to the remembered scope instead of shadowing it. */
export function sessionTabScope(
  sessionId: string,
  tiles: readonly SessionTile[] = $sessionTiles.get(),
  scopes: Readonly<Record<string, SessionTileWorkspaceScope>> = $botChatScopes.get()
): ChatTabScope | undefined {
  const tile = tiles.find(candidate => candidate.storedSessionId === sessionId)
  const remembered = scopes[sessionId]

  return tile?.workspaceMode
    ? {
        workspaceMode: tile.workspaceMode,
        workspaceOwnerKey: tile.workspaceOwnerKey,
        workspaceTabTitle: tile.workspaceTabTitle
      }
    : remembered
}

/** Whether this stored session's tab is its bot's canonical agent chat. The scope only says how the
 *  chat was last opened, and the session switcher or the Inbox opens it without one, so the roster's
 *  own record of the bot's chat answers too. */
export function isCanonicalBotChatSession(sessionId: string): boolean {
  const scope = sessionTabScope(sessionId)

  return isCanonicalBotChatScope(scope) || workspaceOwnerChatName(sessionId, scope) !== null
}

/** Reactive form for surfaces rendered beside a live tab strip. */
export function useCanonicalBotChatSession(sessionId: string): boolean {
  return useStoresSelector([$sessionTiles, $botChatScopes, $workspaceOwnerChats, $workspaceOwnerLabels], () =>
    isCanonicalBotChatSession(sessionId)
  )
}

/** The pill's Hide/Show agent name row, offered by the agent chat's tab menu
 *  now that the floating chip no longer renders in Advanced mode. Other tabs
 *  get no row (and no separator). */
export function botChatTabMenuItems(kit: MenuKit, sessionId: string): ReactNode {
  if (
    !$portalShell.get() ||
    !$showsAdvancedChrome.get() ||
    compactChatTabsNow() ||
    !isCanonicalBotChatSession(sessionId)
  ) {
    return null
  }

  const compact = $chatAgentChipCompact.get()

  return (
    <>
      <kit.Separator />
      {renderActionItem(kit, {
        icon: compact ? 'eye' : 'eye-closed',
        key: 'chat-agent-chip-compact',
        label: compact
          ? translateNow('chatAgentChip.showAgentName')
          : translateNow('chatAgentChip.hideAgentName'),
        onSelect: () => {
          $chatAgentChipCompact.set(!compact)
        }
      })}
    </>
  )
}

/**
 * The agent chat tab's lead: the same face the floating chip used to draw,
 * merged into the tab so Advanced mode names the agent once. Clicking opens the
 * agent page like the pill did; the press stops at the face so it can never
 * start the tab's drag or activation.
 *
 * Non-bot tabs resolve no contributed identity and render nothing, so regular
 * session tabs keep their plain title and width.
 */
export function BotChatTabLead({ sessionId, title }: { sessionId: string; title: string }) {
  const canonical = useCanonicalBotChatSession(sessionId)
  const identity = useChatHeaderIdentity({ sessionId, title })

  return canonical && identity ? <BotChatTabLeadButton identity={identity} /> : null
}

function BotChatTabLeadButton({ identity }: { identity: ChatHeaderIdentity }) {
  const navigate = useNavigate()
  const compact = useStore($chatAgentChipCompact)

  return (
    <Tip label={identity.title}>
      <button
        aria-label={identity.title}
        className="chat-agent-tab-avatar [-webkit-app-region:no-drag]"
        data-compact={compact || undefined}
        data-slot="chat-agent-tab-avatar"
        onClick={event => {
          event.stopPropagation()

          if (identity.profile) {
            void navigate(
              agentPageHref({ connectionId: identity.connectionId ?? null, profile: identity.profile })
            )
          }
        }}
        onPointerDown={event => event.stopPropagation()}
        type="button"
      >
        {identity.badge ?? <AgentOrb connectionId={identity.connectionId} profile={identity.profile} size={18} />}
      </button>
    </Tip>
  )
}
