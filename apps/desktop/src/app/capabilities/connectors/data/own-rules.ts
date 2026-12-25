import type { ConnectorsListResult } from '@hermes/shared'

import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import type { PortalConnectorRulesBridge, PortalRulesSaved } from '../../../../../electron/portal-connector-rules-types'

import { connectorsListQueryKey } from './keys'
import {
  ConnectorRpcError,
  isConnectorReason,
  listConnectors,
  removeConnectorAccount,
  renameConnectorAccount
} from './rpc'

interface Savers {
  gateway: () => Promise<{ revision: string }>
  person: (rules: PortalConnectorRulesBridge, agentId: string) => Promise<PortalRulesSaved>
}

const rateLimitText = (error: unknown): string | undefined => {
  const message = error instanceof Error ? error.message : ''

  return /Try again in \d+ seconds/.test(message) ? message : undefined
}

const rulesRefused = (error?: unknown, reason?: 'POLICY_CONFLICT') =>
  new ConnectorRpcError(rateLimitText(error) ?? translateNow('connectorsPage.dialog.rulesReadOnly'), undefined, reason)

/** Agents cannot mutate their own rules; falls back to the person's Portal login on FORBIDDEN_SCOPE. */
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

  const saveAsPerson = async (agentId: string) =>
    person(rules, agentId).catch(error => {
      throw rulesRefused(error)
    })

  if (named) {
    const saved = await saveAsPerson(named.id)

    if (saved.kind === 'saved') {
      return { by: 'person', revision: saved.revision }
    }

    if (saved.kind === 'conflict') {
      throw rulesRefused(undefined, 'POLICY_CONFLICT')
    }

    // Cached agent may predate a gateway re-login: refresh once before refusing.
    const { agent } = await listConnectors(owner)

    if (!agent) {
      return viaGateway()
    }

    if (agent.id === named.id) {
      throw rulesRefused()
    }

    const retried = await saveAsPerson(agent.id)

    if (retried.kind !== 'saved') {
      throw rulesRefused(undefined, retried.kind === 'conflict' ? 'POLICY_CONFLICT' : undefined)
    }

    return { by: 'person', revision: retried.revision }
  }

  try {
    return await viaGateway()
  } catch (error) {
    if (!isConnectorReason(error, 'FORBIDDEN_SCOPE')) {
      throw error
    }
  }

  const { agent } = await listConnectors(owner)

  if (!agent) {
    return viaGateway()
  }

  const saved = await saveAsPerson(agent.id)

  if (saved.kind !== 'saved') {
    throw rulesRefused(undefined, saved.kind === 'conflict' ? 'POLICY_CONFLICT' : undefined)
  }

  return { by: 'person', revision: saved.revision }
}

async function resolveAgentId(
  scope: ProfileScope,
  owner: ProfileScope,
  run: (agentId: string) => Promise<{ kind: string }>
): Promise<{ agent: null } | { kind: string }> {
  const named = queryClient.getQueryData<ConnectorsListResult>(connectorsListQueryKey(scope))?.agent

  if (named) {
    const result = await run(named.id)

    if (result.kind !== 'not-yours') {
      return result
    }

    const { agent } = await listConnectors(owner)

    if (!agent) {
      return { agent: null }
    }

    return agent.id === named.id ? result : run(agent.id)
  }

  const { agent } = await listConnectors(owner)

  return agent ? run(agent.id) : { agent: null }
}

/** Removes a connected account via the person's Portal login when agent limits are active, else gateway RPC. */
export async function removeAccount(scope: ProfileScope, owner: ProfileScope, connectionId: string): Promise<void> {
  const remover = window.hermesDesktop?.portalConnectorRules?.removeAccount
  const named = queryClient.getQueryData<ConnectorsListResult>(connectorsListQueryKey(scope))?.agent

  if (!remover) {
    await removeConnectorAccount(owner, connectionId)

    return
  }

  if (!named) {
    try {
      await removeConnectorAccount(owner, connectionId)

      return
    } catch (error) {
      if (!isConnectorReason(error, 'FORBIDDEN_SCOPE')) {
        throw error
      }
    }
  }

  const outcome = await resolveAgentId(scope, owner, agentId => remover({ agentId, connectionId })).catch(error => {
    throw new ConnectorRpcError(rateLimitText(error) ?? translateNow('connectorsPage.page.writeFailed'))
  })

  if ('agent' in outcome) {
    await removeConnectorAccount(owner, connectionId)

    return
  }

  if (outcome.kind === 'not-found') {
    throw new ConnectorRpcError('Connector account not found.', 4041, 'CONNECTION_NOT_FOUND')
  }

  if (outcome.kind !== 'removed') {
    throw new ConnectorRpcError(translateNow('connectorsPage.page.writeFailed'))
  }
}

/** Renames a connected account via the person's Portal login when agent limits are active, else gateway RPC. */
export async function renameAccount(
  scope: ProfileScope,
  owner: ProfileScope,
  connectionId: string,
  alias: string
): Promise<{ alias?: null | string }> {
  const renamer = window.hermesDesktop?.portalConnectorRules?.renameAccount
  const named = queryClient.getQueryData<ConnectorsListResult>(connectorsListQueryKey(scope))?.agent

  if (!renamer) {
    return renameConnectorAccount(owner, connectionId, alias)
  }

  if (!named) {
    try {
      return await renameConnectorAccount(owner, connectionId, alias)
    } catch (error) {
      if (!isConnectorReason(error, 'FORBIDDEN_SCOPE')) {
        throw error
      }
    }
  }

  const outcome = await resolveAgentId(scope, owner, agentId => renamer({ agentId, alias, connectionId })).catch(
    error => {
      throw new ConnectorRpcError(rateLimitText(error) ?? translateNow('connectorsPage.page.writeFailed'))
    }
  )

  if ('agent' in outcome) {
    return renameConnectorAccount(owner, connectionId, alias)
  }

  if (outcome.kind === 'renamed' && 'alias' in outcome) {
    return { alias: String(outcome.alias) }
  }

  if (outcome.kind === 'alias-taken') {
    throw new ConnectorRpcError('That name is already used.', 4090, 'ALIAS_TAKEN')
  }

  if (outcome.kind === 'not-found') {
    throw new ConnectorRpcError('Connector account not found.', 4041, 'CONNECTION_NOT_FOUND')
  }

  if (outcome.kind === 'invalid-alias') {
    throw new ConnectorRpcError('That name is invalid.', 4000, 'INVALID_PARAMS')
  }

  throw new ConnectorRpcError(translateNow('connectorsPage.page.writeFailed'))
}
