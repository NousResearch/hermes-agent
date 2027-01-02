import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { qualifiedAgentLabel } from '@/lib/machine-label'

import type { SimplifiedAgent } from '../chat/sidebar/use-simplified-agents'

import { openAgentChat, useAgentChatOpening } from './agent-chat'
import { useAgentDirectoryCopy } from './directory-copy'
import { agentRouteOwner } from './overview-queries'

/** Chat on an agent's card: what Chat on the agent's own page does, without opening that page. The
 *  Agents page stays until the chat is up, so a slow machine shows its wait here and a failed open
 *  leaves the user on the list. */
export function AgentCardChat({ agent }: { agent: SimplifiedAgent }) {
  const copy = useAgentDirectoryCopy()
  const navigate = useNavigate()
  const owner = agentRouteOwner(agent.connectionId, agent.profile)
  const opening = useAgentChatOpening(owner)

  return (
    <Button
      aria-label={copy.chatWith(qualifiedAgentLabel(agent.label, agent.gateway))}
      // While it opens it still takes the press: a second click must not fall through to the card.
      className="disabled:pointer-events-auto"
      loading={opening}
      onClick={() => void openAgentChat(owner, agent.gateway, navigate, { label: agent.label })}
      size="sm"
      type="button"
      variant="secondary"
    >
      {copy.chat}
    </Button>
  )
}
