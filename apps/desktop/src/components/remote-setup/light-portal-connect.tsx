import { type ReactNode, useState } from 'react'

import { useCloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { machineStatusKind } from '@/app/settings/cloud-machines-state'
import { CloudSignInPendingRow } from '@/app/settings/cloud-sign-in-pending'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import type { DesktopCloudAgent } from '@/global'
import { useI18n } from '@/i18n'
import { PORTAL_AGENTS_URL } from '@/lib/hermes-cloud-agents'
import { ChevronDown, Cloud, ExternalLink, Loader2, RefreshCw, Search } from '@/lib/icons'
import { cn } from '@/lib/utils'

import { lightSetupCopy } from './light-setup-copy'
import { usePortalSetup } from './use-portal-setup'

type Portal = ReturnType<typeof usePortalSetup>

interface PickerProps {
  portal: Portal
  firstRun?: boolean
}

function AccountSwitcher({ portal }: { portal: Portal }) {
  const { locale } = useI18n()
  const copy = lightSetupCopy(locale)
  const busy = portal.phase !== 'idle'
  const empty = portal.team?.agents.length === 0
  const org = portal.team?.org
  const teamName = !org?.isPersonal && org?.name
  const name = teamName || copy.personal

  return (
    <div
      className={cn(
        'min-w-0 text-sm',
        empty && 'flex items-center justify-between gap-2 rounded-lg bg-(--ui-bg-quinary)'
      )}
    >
      {empty && (
        <div className="min-w-0 py-2 ps-3">
          <p className="text-xs text-muted-foreground">{copy.signedIn}</p>
          <p className="truncate font-medium" dir="auto" title={name}>
            {name}
          </p>
        </div>
      )}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            className={cn(
              'group gap-2 px-0 text-sm font-medium',
              empty ? 'h-auto max-w-[60%] self-stretch' : 'max-w-full text-foreground'
            )}
            disabled={busy}
            variant="text"
          >
            <span className="truncate" dir="auto">
              {empty ? copy.switchAccount : name}
            </span>
            <ChevronDown className={cn('size-3 group-data-[state=open]:rotate-180', empty && 'me-5')} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align={empty ? 'end' : 'start'} className="light-account-menu w-60 p-2">
          {teamName && (
            <>
              <DropdownMenuItem className="py-2 text-sm font-medium" onSelect={() => void portal.discover('personal')}>
                {copy.personal}
              </DropdownMenuItem>
              <DropdownMenuSeparator className="mx-2.5" />
            </>
          )}
          <DropdownMenuItem className="py-2 text-sm font-medium" onSelect={() => void portal.discover('another')}>
            <span className="text-[var(--portal-text-brand,var(--primary))]">{copy.signInAnother}</span>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}

function agentState(agent: DesktopCloudAgent) {
  if (agent.dashboardGatewayState.toLowerCase() === 'down') {
    return 'offline'
  }
  if (agent.status.toLowerCase() === 'sleeping') {
    return 'sleeping'
  }
  const kind = machineStatusKind({ status: agent.status, isSleeping: false })
  if (kind === 'error' || kind === 'stopped') {
    return kind
  }

  return agent.dashboardUrl ? kind : 'starting'
}

interface AgentListProps {
  portal: Portal
  agents: DesktopCloudAgent[]
}

function AgentList({ portal, agents }: AgentListProps) {
  const { locale, t } = useI18n()
  const copy = lightSetupCopy(locale)
  const { status } = useCloudMachinesCopy()
  const [search, setSearch] = useState('')
  const query = search.trim().toLowerCase()
  const searchable = agents.length > 10
  const names = new Set<string>()
  const duplicates = new Set<string>()
  for (const agent of agents) {
    if (names.has(agent.name)) {
      duplicates.add(agent.name)
    }
    names.add(agent.name)
  }
  // Filter only the displayed rows. Picks belong to the team, in click order.
  const rows = agents.flatMap(agent => {
    const name = agent.name && duplicates.has(agent.name) ? `${agent.name} · ${agent.id}` : agent.name || agent.id
    if (!name.toLowerCase().includes(query)) {
      return []
    }
    const state = agentState(agent)
    const available = state === 'running' || state === 'unknown'
    const checked = portal.picks.includes(agent)
    const label = state === 'offline' ? t.settings.backup.down : state === 'unknown' ? agent.status : status[state]

    return (
      <label
        className={cn(
          'flex min-h-11 min-w-0 items-center gap-3 rounded-lg px-3 py-2',
          available && 'cursor-pointer hover:bg-(--chrome-action-hover)',
          checked && 'bg-(--ui-bg-quinary)'
        )}
        key={agent.id}
      >
        <Checkbox
          checked={checked}
          disabled={!available || portal.phase !== 'idle'}
          onCheckedChange={() => portal.toggle(agent)}
        />
        <AgentOrb
          className={available ? undefined : 'opacity-60'}
          connectionId={agent.id}
          profile={agent.name || agent.id}
          size={28}
        />
        <span
          className={cn('min-w-0 flex-1 truncate text-sm font-medium', !available && 'opacity-60')}
          dir="auto"
          title={name}
        >
          {name}
        </span>
        <span className="max-w-1/2 truncate text-xs text-muted-foreground" title={label}>
          {label}
        </span>
      </label>
    )
  })

  return (
    <>
      {searchable && (
        <Input
          aria-label={copy.search}
          className="text-sm"
          containerClassName="min-h-10 gap-2"
          onChange={event => setSearch(event.target.value)}
          placeholder={copy.search}
          prefix={<Search className="size-4 text-muted-foreground" />}
          size="lg"
          type="search"
          value={search}
        />
      )}
      <div
        className={cn(
          'grid max-h-[min(40vh,14.25rem)] min-w-0 grid-cols-1 content-start gap-0.5 overflow-y-auto overscroll-contain',
          searchable && 'h-[min(40vh,14.25rem)]'
        )}
      >
        {rows.length ? (
          rows
        ) : (
          <p className="py-3 text-sm text-muted-foreground" role="status">
            {copy.noResults}
          </p>
        )}
      </div>
    </>
  )
}

export function PortalProgress({ portal, firstRun }: PickerProps) {
  const { locale, t } = useI18n()
  const copy = lightSetupCopy(locale)
  const { phase, team, picks } = portal
  const busy = phase !== 'idle'
  const size = firstRun ? 'lg' : 'sm'

  if (phase === 'browser' || phase === 'personal') {
    const gateway = t.settings.gateway
    return (
      <CloudSignInPendingRow
        copy={phase === 'personal' ? { ...gateway, cloudBrowserPendingDesc: copy.choosePersonal } : gateway}
      />
    )
  }
  if (phase === 'loading') {
    return (
      <div className="flex items-center justify-between" role="status">
        <span className="text-sm">{t.common.loading}</span>
        <Button onClick={portal.back} size="sm" variant="ghost">
          {t.common.back}
        </Button>
      </div>
    )
  }
  if (!team) {
    return null
  }

  const empty = team.agents.length === 0
  const agentsUrl = team.portalBaseUrl ? `${team.portalBaseUrl}/agents` : PORTAL_AGENTS_URL

  return (
    <div className="grid min-w-0 grid-cols-1 gap-4">
      <div>
        <h2 className={firstRun ? 'light-setup-title' : 'text-base font-medium'}>
          {empty ? t.settings.backup.noAgentsTitle : copy.choose}
        </h2>
        <p className="mt-1 text-sm text-muted-foreground">{empty ? copy.emptyHelp : t.install.chooseCloudAgents}</p>
      </div>
      <AccountSwitcher portal={portal} />
      {empty ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <p>{copy.returnHelp}</p>
          {firstRun && (
            <Button disabled={busy} onClick={() => void portal.signOut()} size="inline" variant="text">
              {t.settings.gateway.signOut}
            </Button>
          )}
        </div>
      ) : (
        <AgentList agents={team.agents} portal={portal} />
      )}
      <div className="flex flex-wrap items-center justify-end gap-2">
        {!empty && (
          <span className="me-auto text-xs text-muted-foreground" role="status">
            {copy.selected(picks.length)}
          </span>
        )}
        <Button
          className={empty ? 'me-auto' : undefined}
          disabled={busy}
          onClick={portal.back}
          size={size}
          variant="ghost"
        >
          {t.common.back}
        </Button>
        <Button
          disabled={busy}
          onClick={() => void portal.discover()}
          size={size}
          variant={empty ? 'secondary' : 'ghost'}
        >
          {empty ? (
            copy.refreshList
          ) : (
            <>
              <RefreshCw />
              {t.common.refresh}
            </>
          )}
        </Button>
        {empty ? (
          <Button disabled={busy} onClick={() => void portal.open(agentsUrl)} size={size}>
            {t.settings.backup.openPortal}
            <ExternalLink />
          </Button>
        ) : (
          <Button disabled={busy || !picks.length} onClick={() => void portal.connect()} size={size}>
            {busy && <Loader2 className="animate-spin" />}
            {t.common.connect}
          </Button>
        )}
      </div>
    </div>
  )
}

interface PortalConnectProps {
  children?: ReactNode
  disabled?: boolean
  onApplied?: () => void
}

/** The same browser session works after startup and when the current server is offline. */
export function LightPortalConnect({ children, disabled, onApplied }: PortalConnectProps) {
  const { t } = useI18n()
  const portal = usePortalSetup(onApplied)

  return (
    <div className="grid min-w-0 grid-cols-1 gap-3">
      {portal.team || portal.phase !== 'idle' ? (
        <PortalProgress portal={portal} />
      ) : (
        <>
          <Button
            disabled={disabled}
            onClick={() => void portal.discover(portal.loginFailed ? 'another' : 'current')}
            size="sm"
            variant="secondary"
          >
            <Cloud />
            {t.install.signInWith('Nous Portal')}
          </Button>
          {children}
        </>
      )}
      {portal.error && (
        <p className="text-sm text-destructive" role="alert">
          {portal.error}
        </p>
      )}
    </div>
  )
}
