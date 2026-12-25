import type { ConnectorsListResult } from '@hermes/shared'

import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import type { PortalConnectorRulesBridge, PortalRulesSaved } from '../../../../../electron/portal-connector-rules-types'

import { AGENT_ACCESS_QUERY_KEY, connectorsListQueryKey } from './keys'
import { ConnectorRpcError } from './rpc'

/**
 * Saves rules with the person's own Portal login where the gateway's login may not: it names an agent, and an agent
 * may not change the rules it is under. Null where the gateway saves them itself, or its agent is not this person's.
 */
export async function saveOwnRules(
  scope: ProfileScope,
  save: (rules: PortalConnectorRulesBridge) => Promise<PortalRulesSaved>
): Promise<null | { revision: string }> {
  const { portalAgentAccess, portalConnectorRules } = window.hermesDesktop ?? {}
  const agent = queryClient.getQueryData<ConnectorsListResult>(connectorsListQueryKey(scope))?.agent

  if (!agent || !portalAgentAccess || !portalConnectorRules) {
    return null
  }

  const access = await queryClient
    .fetchQuery({
      queryFn: () => portalAgentAccess.read(),
      queryKey: AGENT_ACCESS_QUERY_KEY,
      retry: false,
      staleTime: 60_000
    })
    .catch(() => null)

  if (access?.kind !== 'access' || !access.agents.some(({ id }) => id === agent.id)) {
    return null
  }

  const refused = (reason?: 'POLICY_CONFLICT') =>
    new ConnectorRpcError(translateNow('connectorsPage.dialog.rulesReadOnly'), undefined, reason)

  const saved = await save(portalConnectorRules).catch(() => {
    throw refused()
  })

  if (saved.kind === 'conflict') {
    throw refused('POLICY_CONFLICT')
  }

  return { revision: saved.revision }
}
