import { createContext, type ReactNode, use } from 'react'

import { AccessAvatar } from '../access/access-row'
import { accessLevel, none } from '../access/model'
import { type AgentAccess, useAgentAccess } from '../access/use-agent-access'

const AccessContext = createContext<AgentAccess | null>(null)

function AccessReader({ children }: { children: ReactNode }) {
  return <AccessContext value={useAgentAccess('sheet')}>{children}</AccessContext>
}

/** One reading of agent access for every app row on the page. */
export function AgentAccessProvider({ children }: { children: ReactNode }) {
  return window.hermesDesktop?.portalAgentAccess ? <AccessReader>{children}</AccessReader> : children
}

/** Whether agents get access per account, so an app's older on and off switch has no place. */
export const useAgentAccessActive = () => use(AccessContext)?.active === true

/** The agents that can use an app. It reads access itself, so a change to it redraws no other part of the row. */
export function AgentCluster({ slug }: { slug: string }) {
  const access = use(AccessContext)
  const accounts = access?.accounts.filter(account => account.connector === slug) ?? []
  const agents =
    access?.agents.filter(agent =>
      accounts.some(account => accessLevel(agent.accounts[account.id] ?? none) !== 'none')
    ) ?? []

  if (!agents.length) {
    return null
  }

  const names = agents.map(agent => agent.name).join(', ')

  return (
    <span aria-label={names} className="flex shrink-0 -space-x-1.5" role="img" title={names}>
      {agents.slice(0, 5).map(agent => (
        <AccessAvatar agent={agent} key={agent.key} size={22} />
      ))}
    </span>
  )
}
