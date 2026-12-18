import { useStore } from '@nanostores/react'
import { useNavigate } from 'react-router'

import { useSimplifiedAgents } from '@/app/chat/sidebar/use-simplified-agents'
import { useChatOwner } from '@/app/chat/use-chat-owner'
import { navigateToWorkspacePage, SETTINGS_ROUTE } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { qualifiedAgentLabel } from '@/lib/machine-label'
import { defaultAgentDisplayName } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'

/** The agent a conversation pane belongs to, and the way to its settings. An unresolved existing
 *  session never offers the ambient agent's settings: `open` is null until its owner is known. */
export function useConversationAgent(paneId: string) {
  const navigate = useNavigate()
  const selected = useStore($selectedStoredSessionId)
  const sessionId = paneId === 'workspace' ? selected : paneId.slice('session-tile:'.length)
  const chat = useChatOwner(sessionId)
  const { agents, owner } = useSimplifiedAgents(chat.row ? [chat.row] : [])
  const ownerProfile = chat.profile
  // A draft with no pinned machine belongs to the one in front.
  const connectionId = chat.connectionId ?? (sessionId ? undefined : owner)

  const agent = agents.find(item => item.connectionId === connectionId && item.profile === ownerProfile)

  const open =
    !ownerProfile || (sessionId && !connectionId)
      ? null
      : () => {
          const params = new URLSearchParams({ agentProfile: ownerProfile })

          if (connectionId) {
            params.set('connection', connectionId)
          }

          navigateToWorkspacePage(navigate, `${SETTINGS_ROUTE}?${params}`)
        }

  const fallbackLabel = ownerProfile ? defaultAgentDisplayName(ownerProfile) : ownerProfile

  return {
    chat,
    label: agent ? qualifiedAgentLabel(agent.label, agent.gateway, ' // ') : fallbackLabel,
    open,
    sessionId
  }
}

/** A conversation's Agent settings as a 30px chrome button whose tooltip names it: the band's
 *  sliders at its trailing end for the main chat (settings-2 16292:15304), and the same button in an
 *  extra tile's own header. */
export function PortalAgentSettingsAction({ open }: { open: (() => void) | null }) {
  const { t } = useI18n()

  return (
    <Tip label={t.simplifiedAgents.settings} placement="toolbar">
      <Button
        aria-label={t.simplifiedAgents.settings}
        className="portal-chrome-button"
        data-slot="portal-agent-settings"
        disabled={!open}
        onClick={() => open?.()}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <Codicon name="settings" />
      </Button>
    </Tip>
  )
}

export function PortalAgentSettingsButton({ paneId }: { paneId: string }) {
  const { open } = useConversationAgent(paneId)

  return <PortalAgentSettingsAction open={open} />
}
/** The redesign has no top window band (LB-02): Agent settings now lives in the chat bar inside
 *  PortalConversationHeader. Kept as a no-op mount point for TitlebarControls. */
export function PortalBandAgentSettings() {
  return null
}
