import type { ConnectorsListResult } from '@hermes/shared'

import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import type { PortalConnectorRulesBridge, PortalRulesSaved } from '../../../../../electron/portal-connector-rules-types'

import { connectorsListQueryKey } from './keys'
import { ConnectorRpcError, isConnectorReason, listConnectors } from './rpc'

interface Savers {
  gateway: () => Promise<{ revision: string }>
  person: (rules: PortalConnectorRulesBridge, agentId: string) => Promise<PortalRulesSaved>
}

/**
 * Saves connector rules through the gateway, or with the person's own Portal login where the gateway's may not: an
 * agent may not change the rules it is under, and a login that names one is refused.
 *
 * @param owner the machine the click was on
 */
export async function saveRules(
  scope: ProfileScope,
  owner: ProfileScope,
  { gateway, person }: Savers
): Promise<{ by: 'gateway' | 'person'; revision: string }> {
  const rules = window.hermesDesktop?.portalConnectorRules
  const named = queryClient.getQueryData<ConnectorsListResult>(connectorsListQueryKey(scope))?.agent
  const viaGateway = async () => ({ by: 'gateway' as const, revision: (await gateway()).revision })

  if (!rules) {
    return viaGateway()
  }

  if (!named) {
    try {
      return await viaGateway()
    } catch (error) {
      if (!isConnectorReason(error, 'FORBIDDEN_SCOPE')) {
        throw error
      }
    }
  }

  // Asked now: the list on the page can be from an earlier session, or from before the gateway's login changed.
  const { agent } = await listConnectors(owner)

  if (!agent) {
    return viaGateway()
  }

  const refused = (reason?: 'POLICY_CONFLICT') =>
    new ConnectorRpcError(translateNow('connectorsPage.dialog.rulesReadOnly'), undefined, reason)

  const saved = await person(rules, agent.id).catch(() => {
    throw refused()
  })

  if (saved.kind !== 'saved') {
    throw refused(saved.kind === 'conflict' ? 'POLICY_CONFLICT' : undefined)
  }

  return { by: 'person', revision: saved.revision }
}
