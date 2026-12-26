import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useState } from 'react'
import { Link } from 'react-router'

import { Button } from '@/components/ui/button'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { useI18n } from '@/i18n'
import { connectorSubject } from '@/lib/connector-tools'
import { agentBackendProfile } from '@/store/fleet-roster'

import { useAccessOpened } from '../capabilities/connectors/access/access-metrics'
import { AccessRow } from '../capabilities/connectors/access/access-row'
import { AccessNotice, useAccounts } from '../capabilities/connectors/access/account-access'
import { AddAccess } from '../capabilities/connectors/access/add-access'
import { accessLevel, type Account, type Agent, none } from '../capabilities/connectors/access/model'
import { useAgentAccess } from '../capabilities/connectors/access/use-agent-access'
import { PageCard } from '../redesign/page-section'

import type { AgentRouteOwner } from './data'
import { agentConnectionsHref } from './settings-routes'

export function useConnectedApps(owner: AgentRouteOwner, enabled = true) {
  const access = useAgentAccess('agent', enabled)
  const profile = agentBackendProfile(owner)
  const agent = access.agents.find(row => row.connectionId === owner.connectionId && row.profile === profile)
  const accounts = useAccounts(access)
  const available = (account: Account) => accessLevel(agent?.accounts[account.id] ?? none) === 'none'
  const apps = new Map<string, Account[]>()
  for (const account of accounts) {
    if (!available(account)) {
      apps.set(account.connector, [...(apps.get(account.connector) ?? []), account])
    }
  }
  return {
    access,
    agent,
    apps,
    choices: accounts.filter(available),
    showPage:
      enabled &&
      Boolean(agent || access.loading || (access.deviceFailed && owner.connectionId === LOCAL_CONNECTION_ID)),
    count: agent ? apps.size : undefined
  }
}
export type ConnectedApps = ReturnType<typeof useConnectedApps>

function AppGroup({
  slug,
  accounts,
  agent,
  access
}: {
  slug: string
  accounts: Account[]
  agent: Agent
  access: ConnectedApps['access']
}) {
  const connector = connectorSubject(slug)
  return (
    <section aria-label={connector.title} className="min-w-0" role="group">
      <h2 className="flex items-center gap-2.5 text-(length:--portal-type-ui-size) font-medium">
        <ConnectorLogo connector={connector} />
        {connector.title}
      </h2>
      <div className="mt-1 sm:ms-6">
        {accounts.map(account => (
          <div aria-label={[account.label, account.mailbox].filter(Boolean).join(' ')} key={account.id} role="group">
            <AccessRow account={account} agent={agent} save={access.save} surface="agent" />
          </div>
        ))}
      </div>
    </section>
  )
}

export function ConnectedAppsPage({ owner, view }: { owner: AgentRouteOwner; view?: ConnectedApps }) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const [confirmingOff, setConfirmingOff] = useState(false)
  useAccessOpened('agent', view?.agent ? [view.agent] : [], view?.access.accounts ?? [], Boolean(view?.agent))
  if (!view) {
    return null
  }
  const { agent, access, apps, choices } = view
  if (!agent) {
    return (
      <div aria-busy={access.loading}>
        <AccessNotice access={access} />
      </div>
    )
  }
  const switchOff = async () => {
    try {
      await access.revokeAgent(agent.agentId)
    } finally {
      setConfirmingOff(false)
    }
  }
  return (
    <PageCard className="min-w-0 space-y-4 py-4">
      <AccessNotice access={access} />
      <div className="grid gap-x-12 gap-y-6 lg:grid-cols-2">
        {Array.from(apps, ([slug, accounts]) => (
          <AppGroup access={access} accounts={accounts} agent={agent} key={slug} slug={slug} />
        ))}
      </div>
      {apps.size === 0 && (
        <p className="text-(length:--portal-type-ui-size) text-(--portal-text-secondary)">{copy.noApps}</p>
      )}
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        {access.accounts.length > 0 && (
          <AddAccess
            choices={choices.map(account => {
              const connector = connectorSubject(account.connector)
              return {
                key: account.id,
                label: (
                  <>
                    <ConnectorLogo connector={connector} />
                    <span className="min-w-0">
                      <span className="block truncate">
                        {connector.title} · {account.label}
                      </span>
                      <span className="block truncate text-(length:--portal-type-meta-size) text-(--portal-text-secondary)">
                        {account.mailbox}
                      </span>
                    </span>
                  </>
                ),
                give: permissions =>
                  access.save({ agentId: agent.agentId, profile: agent.profile, accountId: account.id, permissions })
              }
            })}
            empty={copy.allApps}
            label={copy.addApp}
          />
        )}
        <Link
          className="text-(length:--portal-type-ui-size) font-medium text-(--portal-text-brand) hover:underline"
          to={agentConnectionsHref(owner)}
        >
          {copy.connectApp}
        </Link>
        {agent.profile !== 'default' && !agent.follows && apps.size === 0 && (
          <button
            className="text-(length:--portal-type-ui-size) text-(--portal-text-brand) hover:underline"
            onClick={() => access.save({ agentId: agent.agentId, profile: agent.profile })}
            type="button"
          >
            {copy.follow(agent.defaultName)}
          </button>
        )}
      </div>
      {access.canRevoke && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-(--portal-stroke-control) pt-3">
          {confirmingOff ? (
            <>
              <p className="min-w-0 flex-1 text-(length:--portal-type-meta-size) text-(--portal-text-secondary)">
                {copy.switchOffConfirm(agent.machine, agent.group === 'cloud')}
              </p>
              <div className="flex items-center gap-2">
                <Button disabled={access.revoking} onClick={() => setConfirmingOff(false)} size="xs" type="button" variant="text">
                  {t.common.cancel}
                </Button>
                <Button
                  disabled={access.revoking}
                  loading={access.revoking}
                  onClick={() => void switchOff()}
                  size="xs"
                  type="button"
                  variant="destructive"
                >
                  {copy.switchOff}
                </Button>
              </div>
            </>
          ) : (
            <button
              className="text-(length:--portal-type-ui-size) text-(--portal-text-danger) hover:underline"
              onClick={() => setConfirmingOff(true)}
              type="button"
            >
              {copy.switchOff}
            </button>
          )}
        </div>
      )}
    </PageCard>
  )
}
