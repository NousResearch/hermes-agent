import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router'

import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'

import { SettingsOwnerContext } from '../settings/profile-scope'

import { useAgentModelApply } from './agent-model-apply'
import { agentModelLabel } from './agent-model-label'
import { type AgentModel, AgentModelPicker } from './agent-model-picker'
import { agentRouteOwner } from './overview-queries'
import { agentSettingsHref } from './settings-routes'

interface AgentModelPillProps {
  /** The agent's machine as the roster names it (`null` = this window's own). */
  connectionId: null | string
  /** The agent's display name, for the pill's accessible name. */
  label: string
  profile: string
  saved: AgentModel
}

/** The agent card's model, and one click to the agent's Settings → Model picker (Provider, Model with
 *  Apply, the reasoning and speed defaults), pinned to this agent the way its Settings page pins it.
 *  A sibling of the card's button, never inside it, so a click here never opens the agent's page.
 *  The Apply belongs to the pill, not to the popover: closing it mid-Apply still finishes the save. */
export function AgentModelPill({ connectionId, label, profile, saved }: AgentModelPillProps) {
  const { t } = useI18n()
  const copy = t.profiles.agentModel
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  // Pinned like the agent page pins its owner (entry.tsx): every read and write names this machine.
  const owner = useMemo(() => agentRouteOwner(connectionId, profile), [connectionId, profile])
  const { apply, pending } = useAgentModelApply(owner)
  const text = agentModelLabel(saved.model) ?? copy.choose
  const name = copy.pill(text, label)

  const openSettings = () => {
    setOpen(false)
    void navigate(agentSettingsHref({ connectionId: connectionId ?? undefined, profile }, 'model'))
  }

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger asChild>
        <button
          aria-label={name}
          className="agent-directory-model-pill"
          data-empty={saved.model ? undefined : ''}
          type="button"
        >
          <span className="agent-directory-model-pill-text">{text}</span>
          <Codicon aria-hidden className="agent-directory-model-pill-caret" name="chevron-down" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        aria-label={name}
        className="w-[min(28rem,calc(100vw-2rem))] max-h-[80vh] overflow-y-auto"
      >
        <SettingsOwnerContext.Provider value={owner}>
          <AgentModelPicker
            onApply={apply}
            onOpenSettings={openSettings}
            owner={owner}
            pending={pending}
            saved={saved}
          />
        </SettingsOwnerContext.Provider>
      </PopoverContent>
    </Popover>
  )
}
