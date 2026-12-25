import { useId } from 'react'

import { useI18n } from '@/i18n'

import { useSharedAgentAccess } from '../redesign/agent-cluster'

import { useAccessOpened } from './access-metrics'
import { AccessAvatar, AccessRow, addedOn } from './access-row'
import { AddAccess } from './add-access'
import { type Account, type Agent, listedFor } from './model'
import { type AgentAccess, useAgentAccess } from './use-agent-access'

export function AccessNotice({ access }: { access: AgentAccess }) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const applying = access.notices.filter(notice => notice.kind === 'applying')
  const failed = access.notices.filter(notice => notice.kind === 'failed')
  const customFailure = failed.find(notice => notice.message)?.message
  if (!access.notices.length && !access.failed) {
    return null
  }
  return (
    <div className="flex flex-wrap items-center gap-3 text-(length:--portal-type-ui-size)" role="alert">
      {access.failed ? copy.loadFailed : null}
      {failed.length > 0 ? (customFailure ?? t.connectors.grantCard.failed) : null}
      {applying.length > 0 ? copy.applying : null}
      {access.failed || applying.length > 0 ? (
        <button
          className="text-(--portal-text-brand) hover:underline"
          onClick={() =>
            access.failed ? void access.refresh() : applying.forEach(({ edit }) => edit && access.save(edit))
          }
          type="button"
        >
          {t.connectors.retry}
        </button>
      ) : null}
    </div>
  )
}

export function useAccounts(access: AgentAccess) {
  const { t } = useI18n()
  const counts = new Map<string, number>()
  return access.accounts.map(account => {
    const index = counts.get(account.connector) ?? 0
    counts.set(account.connector, index + 1)
    const label = account.named ? account.label : account.mailbox || t.connectors.access.account(String(index + 1))
    return { ...account, label, mailbox: account.mailbox === label ? null : account.mailbox }
  })
}

function AgentGroup({ agents, account, access }: { agents: Agent[]; account: Account; access: AgentAccess }) {
  const { t } = useI18n()
  const title = t.connectors.access[agents[0].group]
  return (
    <div aria-label={title} className="mt-3" role="group">
      <div className="truncate text-(length:--portal-type-meta-size) text-(--portal-text-secondary)">{title}</div>
      <div className="-mx-2">
        {agents.map(agent => (
          <AccessRow account={account} agent={agent} key={agent.key} save={access.save} surface="sheet" />
        ))}
      </div>
    </div>
  )
}

function AccountCard({ account, access }: { account: Account; access: AgentAccess }) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const heading = useId()
  const listed = listedFor(access.agents, account.id)
  const listedSet = new Set(listed)
  const available = access.agents.filter(agent => !listedSet.has(agent))
  const groups = new Map<Agent['group'], Agent[]>()
  for (const row of listed) {
    const bucket = groups.get(row.group)
    if (bucket) {
      bucket.push(row)
    } else {
      groups.set(row.group, [row])
    }
  }
  return (
    <section aria-labelledby={heading} className="conn-card min-w-0 max-sm:!px-4" role="group">
      <h3
        className="flex flex-wrap items-baseline gap-x-2 text-(length:--portal-type-ui-size) font-medium"
        id={heading}
      >
        <span className="truncate" title={account.label}>
          {account.label}
        </span>{' '}
        {account.mailbox && (
          <span className="truncate font-normal text-(--portal-text-secondary)" title={account.mailbox}>
            {account.mailbox}
          </span>
        )}
      </h3>
      {Array.from(groups, ([key, agents]) => (
        <AgentGroup access={access} account={account} agents={agents} key={key} />
      ))}
      <AddAccess
        choices={available.map(agent => ({
          key: agent.key,
          label: (
            <>
              <AccessAvatar agent={agent} />
              <span className="truncate">{agent.name}</span>{' '}
              <span className="ms-auto truncate text-(length:--portal-type-meta-size) text-(--portal-text-secondary)">
                {agent.group === 'local' || agent.profile === 'default' ? copy[agent.group] : agent.machine}
                {agent.addedAt && ` · ${copy.added(addedOn(agent.addedAt))}`}
              </span>
            </>
          ),
          give: permissions =>
            access.save({ accountId: account.id, agentId: agent.agentId, profile: agent.profile, permissions })
        }))}
        empty={copy.all}
        label={copy.addAgent}
      />
    </section>
  )
}

export function AccountAccess({ connector }: { connector: string }) {
  const shared = useSharedAgentAccess()
  const local = useAgentAccess('sheet', !shared)
  const access = shared ?? local
  const accounts = useAccounts(access).filter(account => account.connector === connector)
  useAccessOpened('sheet', access.agents, accounts, !access.loading && accounts.length > 0)
  return (
    <>
      <AccessNotice access={access} />
      {accounts.map(account => (
        <AccountCard access={access} account={account} key={account.id} />
      ))}
    </>
  )
}
