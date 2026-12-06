import './chat-identity-chip.css'

import { useStore } from '@nanostores/react'
import { useMemo, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { useNavigate } from 'react-router'

import { agentPageHref } from '@/app/agent-settings/landing'
import { useSessionView } from '@/app/chat/session-view'
import { useChatHeaderIdentity } from '@/components/chat-header-identity-slot'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { chatAgentCount, resolveChatAgent } from '@/lib/chat-agent-identity'
import type { ChatHeaderIdentity } from '@/lib/chat-header-identity'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { $chatAgentChipCompact } from '@/store/chat-agent-chip'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import { $botChatScopes } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

/** A listed chat core can introduce on its own, once the user has more than one agent. */
function useCoreAgentIdentity(sessionId: string): ChatHeaderIdentity | null {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const sessions = useStore($sessions)
  const agentCount = chatAgentCount(profiles, roster)

  return useMemo(() => {
    if (agentCount < 2) {
      return null
    }

    const agent = resolveChatAgent({ profiles, roster, sessionId, sessions })

    return agent ? { connectionId: agent.connectionId ?? undefined, profile: agent.profile, title: agent.title } : null
  }, [agentCount, profiles, roster, sessionId, sessions])
}

/**
 * Whose chat this is, floating at the top-left of the conversation stage.
 *
 * Absolute, so it costs the transcript no vertical height (messages scroll
 * underneath) and sits in the centred conversation column when there is room.
 * Canonical Bot Chats resolve through the plugin's `chat.header.identity`
 * contribution; every other populated chat resolves core's owning profile once
 * the user has more than one agent. Empty chats stay quiet — the empty-state
 * artwork already introduces the agent.
 */
export function ChatIdentityChip({
  enabled,
  sessionId,
  title
}: { enabled?: boolean; sessionId?: string; title?: string } = {}) {
  const portal = usePortalShell()
  const navigate = useNavigate()
  const { t } = useI18n()
  const view = useSessionView()
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const messagesEmpty = useStore(view.$messagesEmpty)
  const sessions = useStore($sessions)
  const botChatScopes = useStore($botChatScopes)
  const resolvedSessionId = sessionId || storedId || runtimeId || ''
  const row = resolvedSessionId ? sessions.find(session => sessionMatchesStoredId(session, resolvedSessionId)) : undefined
  const scopedTitle = botChatScopes[resolvedSessionId]?.workspaceTabTitle
  const resolvedTitle = title || (row ? sessionTitle(row) : scopedTitle || NEW_SESSION_TITLE)
  const contributed = useChatHeaderIdentity({ sessionId: resolvedSessionId, title: resolvedTitle })
  const coreIdentity = useCoreAgentIdentity(resolvedSessionId)
  const identity = contributed ?? coreIdentity
  const compact = useStore($chatAgentChipCompact)
  const [menuOpen, setMenuOpen] = useState(false)

  if (!portal || (enabled ?? !messagesEmpty) === false || !identity) {
    return null
  }

  const openAgent = () => {
    if (!identity.profile) {
      return
    }

    void navigate(agentPageHref({ connectionId: identity.connectionId ?? null, profile: identity.profile }))
  }

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    // Shift+F10 is the keyboard's context-menu key: same one menu.
    if (event.key === 'F10' && event.shiftKey) {
      event.preventDefault()
      setMenuOpen(true)
    }
  }

  return (
    <Popover onOpenChange={setMenuOpen} open={menuOpen}>
      <PopoverAnchor className="chat-agent-chip-anchor" data-slot="chat-agent-chip-anchor">
        <Tip label={compact ? identity.title : undefined}>
          <button
            aria-expanded={menuOpen}
            aria-haspopup="menu"
            aria-label={compact ? identity.title : undefined}
            className="chat-agent-chip"
            data-compact={compact || undefined}
            data-slot="chat-agent-chip"
            data-testid="chat-agent-chip"
            onClick={openAgent}
            onContextMenu={event => {
              event.preventDefault()
              setMenuOpen(true)
            }}
            onKeyDown={onKeyDown}
            type="button"
          >
            <span className="chat-agent-chip-avatar" data-slot="chat-agent-chip-avatar">
              {identity.badge ?? (
                <AgentOrb connectionId={identity.connectionId} profile={identity.profile} size={16} />
              )}
            </span>
            {!compact && (
              <span className="chat-agent-chip-name" data-slot="chat-agent-chip-name">
                {identity.title}
              </span>
            )}
          </button>
        </Tip>
      </PopoverAnchor>
      <PopoverContent align="start" className="chat-agent-chip-menu" side="bottom" sideOffset={6} variant="menu">
        <button
          className="chat-agent-chip-menu-item"
          onClick={() => {
            $chatAgentChipCompact.set(!compact)
            setMenuOpen(false)
          }}
          role="menuitem"
          type="button"
        >
          {compact ? t.chatAgentChip.showAgentName : t.chatAgentChip.hideAgentName}
        </button>
      </PopoverContent>
    </Popover>
  )
}
