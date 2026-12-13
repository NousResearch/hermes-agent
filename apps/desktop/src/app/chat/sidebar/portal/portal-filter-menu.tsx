import { useStore } from '@nanostores/react'

import { sessionDotClassName } from '@/app/chat/session-status-dot'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import {
  $portalActiveRecentOnly,
  $portalAttentionSections,
  $portalOwnerFilter,
  sidebarDeviceKey
} from '@/store/agent-sidebar-preferences'
import { type DesktopActionVia } from '@/store/desktop-metrics'
import {
  $sidebarOrdering,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  setSidebarOrdering,
  setSidebarShowArchived,
  type SidebarOrdering,
  toggleSidebarStatusFilter
} from '@/store/layout'
import type { SessionStatusBucket } from '@/store/session-dot-state'
import { $sessionsHaveCost } from '@/store/sidebar-archive'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  applySidebarHideMessagingChange
} from '@/store/sidebar-messaging'

import { agentKey, type SimplifiedAgent } from '../use-simplified-agents'

import { usePortalAttentionCopy } from './portal-attention-copy'
import { effectivePortalOrdering, isPortalFilterViewCustomized } from './portal-session-filter'

interface FilterOption<T extends string = string> {
  dot?: string
  icon?: string
  id: T
  label: string
}

const keepOpen = (event: Event) => event.preventDefault()

function OptionGlyph({ option }: { option: FilterOption }) {
  if (option.dot) {
    return <span aria-hidden className={cn('shrink-0', option.dot)} />
  }

  return option.icon ? <Codicon aria-hidden className="text-muted-foreground" name={option.icon} size="0.8125rem" /> : null
}

/** Reset only the filter & sort options surfaced in the redesigned sidebar (preserving Classic manual drag order). */
export function resetPortalSidebarFilters(via?: DesktopActionVia): void {
  $portalOwnerFilter.set([])
  $sidebarStatusFilter.set([])
  setSidebarShowArchived(false)
  applySidebarHideMessagingChange(false, via)

  if (effectivePortalOrdering($sidebarOrdering.get()) !== 'updated') {
    setSidebarOrdering('updated')
  }
}

/** Whether the sidebar's filter & sort view differs from its default, i.e. the list is narrowed or reordered. */
export function usePortalFilterCustomized(): boolean {
  const ordering = effectivePortalOrdering(useStore($sidebarOrdering))
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  const owners = useStore($portalOwnerFilter)

  return owners.length > 0 || isPortalFilterViewCustomized(statusFilter, showArchived, ordering, hideMessaging)
}

interface FilterProps {
  agents?: readonly SimplifiedAgent[]
}

function toggleOwner(device: string, members: Map<string, string>, key: string) {
  const next = new Set($portalOwnerFilter.get())

  if (key === device) {
    for (const member of members.keys()) {
      next.delete(member)
    }
  } else if (next.delete(device)) {
    // Unchecking one member of a whole device keeps its siblings selected.
    for (const member of members.keys()) {
      next.add(member)
    }
  }

  if (!next.delete(key)) {
    next.add(key)
  }

  $portalOwnerFilter.set([...next])
}

function OwnerFilter({ agents = [] }: FilterProps) {
  const { t } = useI18n()
  const copy = usePortalAttentionCopy()
  const selected = new Set(useStore($portalOwnerFilter))
  const devices = new Map<string, { label: string; members: Map<string, string> }>()

  if (agents.length < 2 && !selected.size) {
    return null
  }

  for (const agent of agents) {
    const device = sidebarDeviceKey(agent.connectionId)
    const group = devices.get(device) ?? { label: agent.gateway, members: new Map<string, string>() }
    group.members.set(agentKey(agent), agent.label)
    devices.set(device, group)
  }

  return (
    <>
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <Codicon aria-hidden name="device-desktop" size="0.8125rem" />
          {copy.owners}
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent className="min-w-52 max-w-80">
          <DropdownMenuCheckboxItem
            checked={!selected.size}
            onCheckedChange={() => $portalOwnerFilter.set([])}
            onSelect={keepOpen}
          >
            {t.commandCenter.allAgents}
          </DropdownMenuCheckboxItem>
          {[...devices].map(([device, { label, members }]) => (
            <DropdownMenuGroup key={device}>
              <DropdownMenuSeparator />
              <DropdownMenuCheckboxItem
                checked={selected.has(device)}
                className="font-medium"
                onCheckedChange={() => toggleOwner(device, members, device)}
                onSelect={keepOpen}
              >
                <span className="truncate">{label}</span>
              </DropdownMenuCheckboxItem>
              {[...members].map(([key, name]) => (
                <DropdownMenuCheckboxItem
                  aria-label={`${name} · ${label}`}
                  checked={selected.has(device) || selected.has(key)}
                  key={key}
                  onCheckedChange={() => toggleOwner(device, members, key)}
                  onSelect={keepOpen}
                >
                  <span className="ms-4 truncate">{name}</span>
                </DropdownMenuCheckboxItem>
              ))}
            </DropdownMenuGroup>
          ))}
        </DropdownMenuSubContent>
      </DropdownMenuSub>
      <DropdownMenuSeparator />
    </>
  )
}

/** Redesign sidebar filter & sort menu (HADESK-247): reuses the shared sidebar sort/status/archived
 *  stores and localized copy so choices stay consistent across Classic and Redesign. */
export function PortalFilterMenu({ agents }: FilterProps) {
  const { t } = useI18n()
  const f = t.sidebar.filter
  const ordering = effectivePortalOrdering(useStore($sidebarOrdering))
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)
  const hasCost = useStore($sessionsHaveCost)
  const customized = usePortalFilterCustomized()
  const attentionSections = useStore($portalAttentionSections)
  const recentOnly = useStore($portalActiveRecentOnly)
  const attentionCopy = usePortalAttentionCopy()

  const orderings: FilterOption<SidebarOrdering>[] = [
    { icon: 'clock', id: 'updated', label: f.updated },
    { icon: 'add', id: 'created', label: f.created },
    { icon: 'pulse', id: 'status', label: f.status },
    { icon: 'symbol-numeric', id: 'tokens', label: f.tokens },
    ...(hasCost || ordering === 'cost' ? [{ icon: 'credit-card', id: 'cost' as const, label: f.cost }] : [])
  ]
  const statuses: FilterOption<SessionStatusBucket>[] = [
    { dot: sessionDotClassName('needs-input'), id: 'needs-input', label: f.needsInput },
    { dot: sessionDotClassName('working'), id: 'working', label: f.working },
    { dot: sessionDotClassName('unread'), id: 'unread', label: f.unread },
    { dot: sessionDotClassName('draft'), id: 'draft', label: f.draft },
    { dot: cn(sessionDotClassName('idle'), 'bg-muted-foreground'), id: 'idle', label: f.idle }
  ]

  return (
    <DropdownMenu>
      <Tip label={f.filters}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={f.filters}
            className="portal-sidebar-search-toggle"
            data-active={customized ? 'true' : undefined}
            data-slot="portal-sidebar-filter-toggle"
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon aria-hidden name="list-filter" size="1rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>

      <DropdownMenuContent align="end" className="min-w-52">
        <OwnerFilter agents={agents} />
        <DropdownMenuGroup>
          <DropdownMenuLabel>{f.ordering}</DropdownMenuLabel>
          <DropdownMenuRadioGroup
            onValueChange={value => setSidebarOrdering(value as SidebarOrdering)}
            value={ordering}
          >
            {orderings.map(option => (
              <DropdownMenuRadioItem key={option.id} onSelect={keepOpen} value={option.id}>
                <OptionGlyph option={option} />
                {option.label}
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </DropdownMenuGroup>

        <DropdownMenuSeparator />

        <DropdownMenuGroup>
          <DropdownMenuLabel>{f.status}</DropdownMenuLabel>
          {statuses.map(option => (
            <DropdownMenuCheckboxItem
              checked={statusFilter.includes(option.id)}
              key={option.id}
              onSelect={event => {
                keepOpen(event)
                toggleSidebarStatusFilter(option.id)
              }}
            >
              <OptionGlyph option={option} />
              {option.label}
            </DropdownMenuCheckboxItem>
          ))}
        </DropdownMenuGroup>

        <DropdownMenuSeparator />

        <DropdownMenuGroup>
          <DropdownMenuCheckboxItem
            checked={showArchived}
            onSelect={event => {
              keepOpen(event)
              setSidebarShowArchived(!showArchived)
            }}
          >
            <Codicon aria-hidden className="text-muted-foreground" name="archive" size="0.8125rem" />
            {f.archived}
          </DropdownMenuCheckboxItem>
          <DropdownMenuCheckboxItem
            checked={attentionSections}
            onSelect={event => {
              keepOpen(event)
              $portalAttentionSections.set(!attentionSections)
            }}
          >
            <Codicon aria-hidden className="text-muted-foreground" name="inbox" size="0.8125rem" />
            {attentionCopy.toggle}
          </DropdownMenuCheckboxItem>
          {attentionSections && (
            <DropdownMenuCheckboxItem
              checked={recentOnly}
              onSelect={event => {
                keepOpen(event)
                $portalActiveRecentOnly.set(!recentOnly)
              }}
            >
              <Codicon aria-hidden className="text-muted-foreground" name="clock" size="0.8125rem" />
              {attentionCopy.recent}
            </DropdownMenuCheckboxItem>
          )}
        </DropdownMenuGroup>

        {messagingEligible ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuGroup>
              <DropdownMenuLabel>{f.source}</DropdownMenuLabel>
              <DropdownMenuCheckboxItem
                checked={hideMessaging}
                onSelect={event => {
                  keepOpen(event)
                  applySidebarHideMessagingChange(!hideMessaging, 'menu')
                }}
              >
                {f.hideMessagingChats}
              </DropdownMenuCheckboxItem>
            </DropdownMenuGroup>
          </>
        ) : null}

        {customized ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={() => resetPortalSidebarFilters('menu')}>{f.resetToDefaults}</DropdownMenuItem>
          </>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

export function PortalActiveFilterBar({ agents = [] }: FilterProps) {
  const { t } = useI18n()
  const f = t.sidebar.filter
  const ordering = effectivePortalOrdering(useStore($sidebarOrdering))
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  const owners = useStore($portalOwnerFilter)
  const copy = usePortalAttentionCopy()

  if (!owners.length && !isPortalFilterViewCustomized(statusFilter, showArchived, ordering, hideMessaging)) {
    return null
  }

  const orderLabels: Record<SidebarOrdering, string> = {
    cost: f.cost,
    created: f.created,
    manual: f.manual,
    status: f.status,
    tokens: f.tokens,
    updated: f.updated
  }

  const statusLabels: Record<SessionStatusBucket, string> = {
    draft: f.draft,
    idle: f.idle,
    'needs-input': f.needsInput,
    unread: f.unread,
    working: f.working
  }

  const parts: string[] = []

  if (owners.length) {
    const labels = new Map<string, string>()

    for (const agent of agents) {
      labels.set(sidebarDeviceKey(agent.connectionId), agent.gateway)
      labels.set(agentKey(agent), `${agent.label} · ${agent.gateway}`)
    }

    parts.push(owners.map(key => labels.get(key) ?? copy.owners).join(', '))
  }

  if (showArchived) {
    parts.push(f.archived)
  }

  if (hideMessaging) {
    parts.push(f.messagingChatsHidden)
  }

  for (const status of statusFilter) {
    parts.push(statusLabels[status])
  }

  if (ordering !== 'updated') {
    parts.push(`${f.ordering}: ${orderLabels[ordering]}`)
  }

  return (
    <div className="portal-sidebar-filter-bar" data-slot="portal-sidebar-filter-bar" role="status">
      <span className="portal-sidebar-filter-summary truncate" title={parts.join(' · ')}>
        {parts.join(' · ')}
      </span>
      <Button
        className="portal-sidebar-filter-reset"
        onClick={() => resetPortalSidebarFilters('click')}
        size="xs"
        type="button"
        variant="ghost"
      >
        {f.resetToDefaults}
      </Button>
    </div>
  )
}
