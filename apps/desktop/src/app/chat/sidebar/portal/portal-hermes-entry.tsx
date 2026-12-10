import { useState } from 'react'

import { useStableNavigate } from '@/app/stable-navigate'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

import { MAIN_HERMES_PROFILE, openHermesChat } from '../../hermes-chat'
import { useBotModeLoaded } from '../simplified-bot-chat-row'

/**
 * Outside Bot Mode, the top of the sidebar keeps one door to main Hermes's
 * ongoing chat: the same canonical Bot Chat Bot Mode's Hermes row opens (found
 * by name, never a pinned id), so turning Bot Mode on or off never splits its
 * history. In Bot Mode that row is the door and this stands down.
 */
export function PortalHermesEntry() {
  const botMode = useBotModeLoaded()
  const navigate = useStableNavigate()
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)

  if (botMode) {
    return null
  }

  const open = () => {
    setBusy(true)
    openHermesChat(MAIN_HERMES_PROFILE, navigate)
      .catch(error => notifyError(error, t.inbox.openFailed))
      .finally(() => setBusy(false))
  }

  return (
    <div className="portal-hermes-entry" data-pinned-hermes="">
      <RowButton aria-busy={busy || undefined} className="portal-agent-chat" disabled={busy} onClick={open}>
        {busy ? (
          <span className="portal-agent-avatar">
            <Codicon className="animate-spin" name="loading" />
          </span>
        ) : (
          <AgentOrb className="portal-agent-avatar" profile={MAIN_HERMES_PROFILE} />
        )}
        <span className="portal-agent-text">
          <span className="portal-agent-name">{t.inbox.hermesEntry}</span>
          <span className="portal-agent-subtitle">{t.inbox.hermesEntryHint}</span>
        </span>
      </RowButton>
    </div>
  )
}
