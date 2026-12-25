import { createContext, type ReactNode, use, useMemo } from 'react'

import { AccessAvatar } from '../access/access-row'
import { accessLevel, type Agent, none } from '../access/model'
import { type AgentAccess, useAgentAccess } from '../access/use-agent-access'

const AccessContext = createContext<{ access: AgentAccess; bySlug: ReadonlyMap<string, Agent[]> } | null>(null)

function AccessReader({ children }: { children: ReactNode }) {
  const access = useAgentAccess('sheet')
  const bySlug = useMemo(() => {
    const accountsBySlug = new Map<string, string[]>()
    for (const account of access.accounts) {
      const ids = accountsBySlug.get(account.connector)
      if (ids) {
        ids.push(account.id)
      } else {
        accountsBySlug.set(account.connector, [account.id])
      }
    }
    const result = new Map<string, Agent[]>()
    for (const [slug, accountIds] of accountsBySlug) {
      const matching = access.agents.filter(agent =>
        accountIds.some(id => accessLevel(agent.accounts[id] ?? none) !== 'none')
      )
      if (matching.length > 0) {
        result.set(slug, matching)
      }
    }
    return result
  }, [access.accounts, access.agents])

  return <AccessContext value={{ access, bySlug }}>{children}</AccessContext>
}

export function AgentAccessProvider({ children }: { children: ReactNode }) {
  return window.hermesDesktop?.portalAgentAccess ? <AccessReader>{children}</AccessReader> : children
}

export const useAgentAccessActive = () => use(AccessContext)?.access.active === true

export const useSharedAgentAccess = () => use(AccessContext)?.access ?? null

export function AgentCluster({ slug }: { slug: string }) {
  const agents = use(AccessContext)?.bySlug.get(slug) ?? []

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
