import './chat-identity-chip.css'

import { useStore } from '@nanostores/react'
import { useMemo, useState } from 'react'
import type { KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { useNavigate } from 'react-router'

import { agentPageHref } from '@/app/agent-settings/landing'
import { useSessionView } from '@/app/chat/session-view'
import { isCanonicalBotChatScope, sessionTabScope } from '@/components/chat-agent-tab'
import { useChatHeaderIdentity } from '@/components/chat-header-identity-slot'
import { usePaneGroup, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useCompactChatTabs } from '@/components/pane-shell/tree/renderer/compact-chat-tabs'
import { AgentOrb } from '@/components/ui/agent-orb'
import { HERMES_CONTEXT_MENU_TRIGGER_ATTR } from '@/components/ui/context-menu'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { chatAgentCount, resolveChatAgent } from '@/lib/chat-agent-identity'
import type { ChatHeaderIdentity } from '@/lib/chat-header-identity'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $simpleChatChipHosts, simpleChatChipHostId } from '@/lib/simple-chat-chip-host'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $chatAgentChipCompact } from '@/store/chat-agent-chip'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $profiles, $profilesSource } from '@/store/profile'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import { $botChatScopes, $sessionTiles } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

/** A listed chat core can introduce on its own, once the user has more than one agent. */
function useCoreAgentIdentity(sessionId: string): ChatHeaderIdentity | null {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const sessions = useStore($sessions)
  const profilesConnectionId = useStore($profilesSource)
  const meta = useStore($botMeta)
  const registry = useStore($connectionsRegistry)
  const agentCount = chatAgentCount(profiles, roster)

  return useMemo(() => {
    if (agentCount < 2) {
      return null
    }

    const agent = resolveChatAgent({
      browserHost: isBrowserHostedDesktop() ? window.location.host : '',
      meta,
      profiles,
      profilesConnectionId,
      registry,
      roster,
      sessionId,
      sessions
    })

    return agent ? { connectionId: agent.connectionId ?? undefined, profile: agent.profile, title: agent.title } : null
  }, [agentCount, meta, profiles, profilesConnectionId, registry, roster, sessionId, sessions])
}

/** The chat's own id/title and the identity that owns it, contributed or core. */
function useChatIdentityChipInput({
  enabled,
  sessionId,
  title
}: { enabled?: boolean; sessionId?: string; title?: string }) {
  const view = useSessionView()
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const messagesEmpty = useStore(view.$messagesEmpty)
  const sessions = useStore($sessions)
  const sessionTiles = useStore($sessionTiles)
  const botChatScopes = useStore($botChatScopes)
  const resolvedSessionId = sessionId || storedId || runtimeId || ''
  const row = resolvedSessionId ? sessions.find(session => sessionMatchesStoredId(session, resolvedSessionId)) : undefined
  const scopedTitle = botChatScopes[resolvedSessionId]?.workspaceTabTitle
  const resolvedTitle = title || (row ? sessionTitle(row) : scopedTitle || NEW_SESSION_TITLE)
  const contributed = useChatHeaderIdentity({ sessionId: resolvedSessionId, title: resolvedTitle })
  const coreIdentity = useCoreAgentIdentity(resolvedSessionId)

  return {
    botChatScope: sessionTabScope(resolvedSessionId, sessionTiles, botChatScopes),
    enabled: enabled ?? !messagesEmpty,
    identity: contributed ?? coreIdentity
  }
}

/** Simple mode portalled the chip into its zone's 44px top band.
 *
 *  The band is not always on screen when the chip mounts: it stands down on a full page (Library,
 *  Market) and comes back with the chat, after the chip is already up. A one-shot lookup kept
 *  that chip inline in the transcript (#168433), so follow the slot the band publishes while it is
 *  mounted. (Watching the document for it ran this hook on every DOM change in the app.) */
function useChatChipBandHost() {
  const simple = !useStore($showsAdvancedChrome)
  const paneVisible = usePaneVisible()
  const hostId = simpleChatChipHostId(usePaneGroup())
  const host = useStoreSelector($simpleChatChipHosts, hosts =>
    simple && paneVisible ? (hosts[hostId] ?? null) : null
  )

  return { host, paneVisible, simple }
}

interface ChipMenuProps {
  identity: ChatHeaderIdentity
  inBand: boolean
}

function ChatIdentityChipMenu({ identity, inBand }: ChipMenuProps) {
  const navigate = useNavigate()
  const { t } = useI18n()
  const compact = useStore($chatAgentChipCompact)
  const [menuOpen, setMenuOpen] = useState(false)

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
      <PopoverAnchor
        className="chat-agent-chip-anchor"
        data-placement={inBand ? 'band' : 'floating'}
        data-slot="chat-agent-chip-anchor"
      >
        <Tip label={compact && !menuOpen ? identity.title : undefined}>
          <button
            {...{ [HERMES_CONTEXT_MENU_TRIGGER_ATTR]: '' }}
            aria-expanded={menuOpen}
            aria-haspopup="menu"
            aria-label={compact ? identity.title : undefined}
            className="chat-agent-chip"
            data-compact={compact || undefined}
            data-slot="chat-agent-chip"
            data-testid="chat-agent-chip"
            onClick={openAgent}
            onContextMenu={event => {
              // This trigger owns its whole gesture: keep the shell's image/
              // selection menu and the native menu from replacing Hide/Show.
              event.stopPropagation()
              event.preventDefault()
              setMenuOpen(true)
            }}
            onKeyDown={onKeyDown}
            type="button"
          >
            <span className="chat-agent-chip-avatar" data-slot="chat-agent-chip-avatar">
              {identity.badge ?? (
                <AgentOrb connectionId={identity.connectionId} profile={identity.profile} size={20} />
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
      <PopoverContent
        align="start"
        className="chat-agent-chip-menu"
        role="menu"
        side="bottom"
        sideOffset={6}
        variant="menu"
      >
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

/**
 * Whose chat this is, floating at the top-left of the conversation stage.
 *
 * Advanced mode draws it absolute over the stage, so it costs the transcript
 * no vertical height and shares the conversation tab's leading inset. Simple
 * mode portals it into the zone's 44px top band, leading the panel toggle.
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
  const compactChatTabs = useCompactChatTabs()
  const input = useChatIdentityChipInput({ enabled, sessionId, title })
  const band = useChatChipBandHost()

  if (!portal || !input.enabled || !input.identity) {
    return null
  }

  // Advanced mode names the agent ONCE, in its tab: the tab's face replaces
  // the floating pill for a bot-mode agent chat. Simple mode keeps the 44px
  // band chip, and a narrow touch window keeps it too: the compact picker has
  // no tab face to merge into.
  if (!band.simple && !compactChatTabs && isCanonicalBotChatScope(input.botChatScope)) {
    return null
  }

  if (band.simple && !band.paneVisible) {
    return null
  }

  const chip = <ChatIdentityChipMenu identity={input.identity} inBand={Boolean(band.host)} />

  return band.host ? createPortal(chip, band.host) : chip
}
