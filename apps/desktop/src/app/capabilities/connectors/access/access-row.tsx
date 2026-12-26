import { useId, useState } from 'react'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import { accessLevel, type Account, type Agent, type Edit, type Level, levels, none, type Permissions } from './model'

export function AccessAvatar({ agent, size = 24 }: { agent: Agent; size?: number }) {
  return (
    <AgentOrb
      connectionId={agent.connectionId ?? agent.agentId}
      profile={agent.connectionId ? agent.profile : agent.key}
      size={size}
    />
  )
}

export function AccessChoices({
  permissions,
  onChange
}: {
  permissions: Permissions
  onChange: (value: Permissions) => void
}) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const level = accessLevel(permissions)
  const options: Level[] = ['read', 'readWrite', 'full']
  return (
    <div className="flex flex-wrap items-center gap-2">
      <SegmentedControl
        className="max-w-full bg-(--portal-surface-control) [&_button]:min-h-7 [&_button]:text-[0.8125rem] [&_button[aria-pressed=true]]:bg-(--portal-surface-brand) [&_button[aria-pressed=true]]:text-(--portal-text-on-brand)"
        onChange={id => {
          if (id !== level && id !== 'custom' && id !== 'none') {
            onChange({ ...levels[id], watch: permissions.watch })
          }
        }}
        options={options.map(id => ({ id, label: copy[id] }))}
        sizing="content"
        value={level}
      />
      <Button
        aria-pressed={permissions.watch}
        className="h-8"
        disabled={!permissions.read}
        onClick={() => onChange({ ...permissions, watch: !permissions.watch })}
        size="sm"
        type="button"
        variant={permissions.watch ? 'default' : 'secondary'}
      >
        <Codicon aria-hidden name="zap" size={14} />
        {copy.watch}
      </Button>
    </div>
  )
}

export const addedOn = (date: string) => new Date(date).toLocaleDateString(undefined, { dateStyle: 'medium' })

function Pills({ permissions: p }: { permissions: Permissions }) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const level = accessLevel(p)
  const label =
    level === 'custom'
      ? [p.read && copy.read, p.write && copy.write, p.delete && copy.delete].filter(Boolean).join(' + ')
      : copy[level]
  return (
    <span className="flex shrink-0 items-center gap-1 whitespace-nowrap text-(length:--portal-type-meta-size) font-medium text-(--portal-text-secondary)">
      <span
        className={cn(
          'rounded-xs bg-(--portal-surface-control) px-2 py-1',
          level === 'full' && 'bg-(--portal-surface-brand-selected) text-(--portal-text-primary)'
        )}
      >
        {label}
      </span>
      {p.watch && <span className="rounded-xs border border-(--portal-stroke-control) px-2 py-1">+ {copy.watch}</span>}
    </span>
  )
}

interface RowProps {
  agent: Agent
  account: Account
  save: (edit: Edit) => void
  surface: 'sheet' | 'agent'
}
export function AccessRow({ account, agent, save, surface }: RowProps) {
  const { t } = useI18n()
  const copy = t.connectors.access
  const [open, setOpen] = useState(false)
  const id = useId()
  const { profile, agentId } = agent
  const permissions = agent.accounts[account.id] ?? none
  const change = (value: Permissions) => save({ agentId, profile, accountId: account.id, permissions: value })
  const name = surface === 'sheet' ? agent.name : account.label
  // Same as Hermes already names the machine a following profile is on.
  const elsewhere = [
    agent.group !== 'local' && profile !== 'default' && !agent.follows && agent.machine,
    agent.addedAt && copy.added(addedOn(agent.addedAt))
  ]
    .filter(Boolean)
    .join(' · ')
  const detail = surface === 'agent' ? account.mailbox : elsewhere
  return (
    <div className={cn('rounded-(--portal-radius-control)', open && 'bg-(--portal-surface-control)')}>
      <button
        aria-controls={id}
        aria-expanded={open}
        className="flex min-h-10 w-full items-center gap-2 rounded-(--portal-radius-control) px-2 text-left text-(length:--portal-type-ui-size) hover:bg-(--portal-surface-row-hover) aria-expanded:bg-(--portal-surface-row-hover)"
        onClick={() => setOpen(!open)}
        type="button"
      >
        {surface === 'sheet' && <AccessAvatar agent={agent} />}
        <span className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2">
          <span className="truncate font-medium" title={name}>
            {name}
          </span>{' '}
          {detail && (
            <span
              className="truncate text-(length:--portal-type-meta-size) text-(--portal-text-secondary)"
              title={detail}
            >
              {detail}
            </span>
          )}{' '}
          {agent.follows && (
            <span className="truncate text-(length:--portal-type-meta-size) text-(--portal-text-secondary)">
              {copy.same(agent.defaultName)}
            </span>
          )}
        </span>{' '}
        <Pills permissions={permissions} />
        <Codicon
          aria-hidden
          className="shrink-0 text-(--portal-text-secondary)"
          name={open ? 'chevron-up' : 'chevron-down'}
          size={14}
        />
      </button>
      <div className="space-y-2 px-2 pb-2 pt-1" hidden={!open} id={id}>
        {open && (
          <>
            <AccessChoices onChange={change} permissions={permissions} />
            <div className="flex flex-wrap items-center gap-x-3 text-(length:--portal-type-meta-size)">
              {permissions.delete && <span className="text-(--portal-text-danger)">{copy.canDelete}</span>}
              {profile !== 'default' && !agent.follows && (
                <button
                  className="min-h-7 text-(--portal-text-brand) hover:underline"
                  onClick={() => save({ agentId, profile })}
                  type="button"
                >
                  {copy.follow(agent.defaultName)}
                </button>
              )}
              {accessLevel(permissions) !== 'none' && (
                <button
                  className="ms-auto min-h-7 text-(--portal-text-danger) hover:underline"
                  onClick={() => change(none)}
                  type="button"
                >
                  {t.connectorsPage.accounts.remove}
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  )
}
