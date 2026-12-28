import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { ChevronRight } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PAGE_INSET_X } from '../layout-constants'
import { PageBreadcrumb } from '../redesign/page-breadcrumb'
import { PageHeader } from '../redesign/page-header'

import type { OverlayNavGroup, OverlayNavLink } from './overlay-split-layout'

interface OverlayBreadcrumbHeaderProps {
  child?: OverlayNavLink
  /** The page's one-line description under its H1 (HADESK-387). */
  description?: ReactNode
  /** A child's own sub-page (third nav level). */
  grandchild?: OverlayNavLink
  group: OverlayNavGroup
  /** Whether clicking the group crumb navigates away from the current page (HADESK-395). */
  groupNavigable?: boolean
  /** Optional click handler for the root breadcrumb (e.g. Settings returns to its home). */
  onRootClick?: () => void
  rootLabel: string
  /** Draw `root › group` even when the page has no child step (a top-level Settings destination). */
  showRootBreadcrumb?: boolean
  trailing?: ReactNode
}

export function OverlayBreadcrumbHeader({
  child,
  description,
  grandchild,
  group,
  groupNavigable = true,
  onRootClick,
  rootLabel,
  showRootBreadcrumb = false,
  trailing
}: OverlayBreadcrumbHeaderProps) {
  // HADESK-265 §6/HADESK-440: Settings drops its 340px list panel and shows a clickable Settings
  // breadcrumb. It now runs back to the full-page Settings home instead of a popover menu.
  if (usePortalShell()) {
    // HADESK-387: a trail only on a detail page reached from a list (Settings › Section › Page).
    // A top-level destination opened from the menu is the page itself: no trail, and its H1 is the
    // destination's own name.
    const current = grandchild ?? child

    return (
      <PageHeader
        actions={trailing}
        breadcrumb={
          current || showRootBreadcrumb ? (
            <PageBreadcrumb
              items={
                current
                  ? [
                      onRootClick ? { label: rootLabel, onClick: onRootClick } : { label: rootLabel },
                      groupNavigable ? { label: group.label, onClick: group.onSelect } : { label: group.label },
                      ...(grandchild && child ? [{ label: child.label, onClick: child.onSelect }] : []),
                      { label: current.label }
                    ]
                  : [
                      onRootClick ? { label: rootLabel, onClick: onRootClick } : { label: rootLabel },
                      { label: group.label }
                    ]
              }
              label={rootLabel}
            />
          ) : undefined
        }
        data-slot="page-heading"
        description={description}
        title={current?.label ?? group.label}
      />
    )
  }

  return (
    // Classic only: this row rides up under the overlay card's titlebar drag
    // band and never scrolls, so its breadcrumb links and trailing controls
    // carve the band out.
    <div
      className={cn('mb-3 flex shrink-0 items-start justify-between gap-3 [-webkit-app-region:no-drag]', PAGE_INSET_X)}
    >
      <nav aria-label={group.label} className="flex min-w-0 items-center gap-1.5 text-xs text-(--ui-text-tertiary)">
        {onRootClick ? (
          <Button onClick={onRootClick} size="inline" variant="text">
            {rootLabel}
          </Button>
        ) : (
          <span className="shrink-0">{rootLabel}</span>
        )}
        <ChevronRight aria-hidden className="size-3 shrink-0" />
        {child ? (
          <>
            {groupNavigable ? (
              <Button onClick={group.onSelect} size="inline" variant="text">
                {group.label}
              </Button>
            ) : (
              <span className="shrink-0">{group.label}</span>
            )}
            <ChevronRight aria-hidden className="size-3 shrink-0" />
            {grandchild ? (
              <>
                <Button className="min-w-0 truncate" onClick={child.onSelect} size="inline" variant="text">
                  {child.label}
                </Button>
                <ChevronRight aria-hidden className="size-3 shrink-0" />
                <span aria-current="page" className="truncate text-foreground">
                  {grandchild.label}
                </span>
              </>
            ) : (
              <span aria-current="page" className="truncate text-foreground">
                {child.label}
              </span>
            )}
          </>
        ) : (
          <span aria-current="page" className="truncate text-foreground">
            {group.label}
          </span>
        )}
      </nav>
      {trailing && <div className="flex shrink-0 items-center">{trailing}</div>}
    </div>
  )
}
