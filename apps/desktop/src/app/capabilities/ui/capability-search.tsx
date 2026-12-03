import './capability-search.css'

import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { SearchField } from '@/components/ui/search-field'
import { useIsMobile } from '@/hooks/use-mobile'
import { usePortalShell } from '@/store/shell-variant'

/** The one search field every Capabilities tab uses: the boxed SearchField
 *  (classic: with the tab's name as a scope badge) and the tab's own actions (add, view
 *  toggle, …) at the end. Callers own the column it sits in and the query. */
export function CapabilitySearch({
  actions,
  hints,
  menuActions,
  menuLabel,
  onChange,
  placeholder,
  scope,
  value
}: {
  /** Inline actions for wide screens (buttons, switches, …). */
  actions?: ReactNode
  hints?: string[]
  /** Menu rows shown in a kebab on mobile instead of `actions`. Only a header
   *  whose inline actions would not fit (Plugins) supplies this; every other
   *  tab keeps `actions` inline at every width. */
  menuActions?: ReactNode
  /** Accessible name for the mobile kebab trigger. */
  menuLabel?: string
  onChange: (value: string) => void
  placeholder: string
  scope: string
  value: string
}) {
  const isMobile = useIsMobile()
  const redesigned = usePortalShell()
  // The scope badge is noise on a narrow header, so it drops on every tab.
  // Only a page that supplies a menu also collapses its inline actions; the
  // rest (Skills, Connectors…) keep those actions inline at every width.
  const compact = isMobile && Boolean(menuActions)

  const toolbarActions = compact ? (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={menuLabel ?? scope} className="shrink-0" size="icon-xs" variant="ghost">
          <Codicon name="kebab-vertical" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-52" sideOffset={6}>
        {menuActions}
      </DropdownMenuContent>
    </DropdownMenu>
  ) : actions ? (
    <div className="flex min-w-0 flex-wrap items-center justify-end gap-3 justify-self-end" data-catalog-actions>
      {actions}
    </div>
  ) : undefined

  const field = (
    <SearchField
      containerClassName="h-10 w-full min-w-0 rounded-2xl bg-(--dt-card) py-0"
      escapeClears
      hints={hints}
      leadingContent={
        isMobile || redesigned ? undefined : (
          <Badge size="xs" variant="muted">
            {scope}
          </Badge>
        )
      }
      onChange={onChange}
      placeholder={placeholder}
      trailingAction={redesigned ? undefined : toolbarActions}
      value={value}
      variant="box"
    />
  )

  return redesigned ? (
    <div className="capability-search-v2">
      {field}
      {toolbarActions}
    </div>
  ) : (
    field
  )
}
