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
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { type DesktopActionVia } from '@/store/desktop-metrics'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import {
  $sidebarCardRows,
  $sidebarOrdering,
  $sidebarRowMeta,
  $sidebarShowArchived,
  $sidebarStatusFilter,
  setSidebarOrdering,
  setSidebarShowArchived,
  type SidebarOrdering,
  type SidebarRowMeta,
  toggleSidebarRowMeta,
  toggleSidebarStatusFilter
} from '@/store/layout'
import type { SessionStatusBucket } from '@/store/session-dot-state'
import { $sessionsHaveCost } from '@/store/sidebar-archive'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  applySidebarHideMessagingChange
} from '@/store/sidebar-messaging'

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

  return isPortalFilterViewCustomized(statusFilter, showArchived, ordering, hideMessaging)
}

/** Redesign sidebar filter & sort menu (HADESK-247): reuses the shared sidebar sort/status/archived
 *  stores and localized copy so choices stay consistent across Classic and Redesign. */
export function PortalFilterMenu() {
  const { t } = useI18n()
  const f = t.sidebar.filter
  const ordering = effectivePortalOrdering(useStore($sidebarOrdering))
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)
  const hasCost = useStore($sessionsHaveCost)
  const rowMeta = useStore($sidebarRowMeta)
  const cardRows = useStore($sidebarCardRows)
  const showsAdvancedChrome = useStore($showsAdvancedChrome)
  const customized = usePortalFilterCustomized()

  // Same options and the same gates as the classic menu (`sidebar/filter-menu.tsx`): cost is offered
  // once some session reports spend, preview only when rows render as cards, and the whole group is
  // Advanced-mode chrome — Simple pins the readouts to `preview` + `updated`.
  const rowMetaAll: FilterOption<SidebarRowMeta>[] = [
    { icon: 'clock', id: 'updated', label: f.updated },
    { icon: 'comment', id: 'preview', label: f.preview },
    { icon: 'symbol-numeric', id: 'tokens', label: f.tokens },
    { icon: 'credit-card', id: 'cost', label: f.cost },
    { icon: 'account', id: 'profile', label: f.profile }
  ]

  const rowMetaOptions = rowMetaAll.filter(option => {
    if (option.id === 'cost') {
      return hasCost || rowMeta.includes('cost')
    }

    if (option.id === 'preview') {
      return cardRows
    }

    return true
  })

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

        {/* The row readouts the classic sidebar offers under `filters → Show`. The redesign's rows
            read the same `$sidebarRowMeta`, so this is the only door to them: without it a stored
            `tokens`/`cost` preference renders nothing and cannot be switched on (issue #166861). */}
        {showsAdvancedChrome ? (
          <>
            <DropdownMenuGroup>
              <DropdownMenuLabel>{f.show}</DropdownMenuLabel>
              {rowMetaOptions.map(option => (
                <DropdownMenuCheckboxItem
                  checked={rowMeta.includes(option.id)}
                  key={option.id}
                  onSelect={event => {
                    keepOpen(event)
                    toggleSidebarRowMeta(option.id)
                  }}
                >
                  <OptionGlyph option={option} />
                  {option.label}
                </DropdownMenuCheckboxItem>
              ))}
            </DropdownMenuGroup>

            <DropdownMenuSeparator />
          </>
        ) : null}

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

export function PortalActiveFilterBar() {
  const { t } = useI18n()
  const f = t.sidebar.filter
  const ordering = effectivePortalOrdering(useStore($sidebarOrdering))
  const statusFilter = useStore($sidebarStatusFilter)
  const showArchived = useStore($sidebarShowArchived)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  if (!isPortalFilterViewCustomized(statusFilter, showArchived, ordering, hideMessaging)) {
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
      <span className="portal-sidebar-filter-summary">{parts.join(' · ')}</span>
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
