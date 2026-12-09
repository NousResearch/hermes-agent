import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  $portalAgentOrderByMachine,
  $portalAgentOrderMode,
  type AgentOrderMode,
  effectiveAgentOrderMode
} from '@/store/portal-agent-order'

const MODES: readonly AgentOrderMode[] = ['alphabetic', 'recency', 'manual']

/** Sort for the redesigned Agents list. Not the Chats filter menu: that atom is shared with
 *  classic and orders chats, not agent rows. Alphabetic is unmarked; the other two light the button. */
export function PortalAgentOrderMenu() {
  const { t } = useI18n()
  const copy = t.simplifiedAgents
  const stored = useStore($portalAgentOrderMode)
  const orderByMachine = useStore($portalAgentOrderByMachine)
  const mode = effectiveAgentOrderMode(stored, orderByMachine)
  const label = {
    alphabetic: copy.agentOrderAlphabetic,
    recency: copy.agentOrderRecency,
    manual: copy.agentOrderManual
  } satisfies Record<AgentOrderMode, string>

  return (
    <DropdownMenu>
      <Tip label={copy.agentOrder}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={copy.agentOrder}
            className="portal-section-action"
            data-active={mode === 'alphabetic' ? undefined : 'true'}
            data-slot="portal-agent-order"
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon aria-hidden name="sort-precedence" size="1rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end">
        <DropdownMenuRadioGroup
          onValueChange={value => $portalAgentOrderMode.set(value as AgentOrderMode)}
          value={mode}
        >
          {MODES.map(id => (
            <DropdownMenuRadioItem key={id} value={id}>
              {label[id]}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
