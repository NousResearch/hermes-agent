import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { ChevronRight } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PAGE_INSET_X } from '../layout-constants'
import { PageHeader } from '../redesign/page-header'

import type { OverlayNavGroup, OverlayNavLink } from './overlay-split-layout'

interface OverlayBreadcrumbHeaderProps {
  child?: OverlayNavLink
  /** A child's own sub-page (third nav level). */
  grandchild?: OverlayNavLink
  group: OverlayNavGroup
  /** Optional click handler for the root breadcrumb (e.g. Settings opens the sidebar menu). */
  onRootClick?: () => void
  rootLabel: string
  trailing?: ReactNode
}

export function OverlayBreadcrumbHeader({
  child,
  grandchild,
  group,
  onRootClick,
  rootLabel,
  trailing
}: OverlayBreadcrumbHeaderProps) {
  // HADESK-265 §6 (Figma 2663:16689 & 2663:16908): Settings drops its 340px list panel and shows
  // a clickable Settings / breadcrumb that opens the sidebar's Settings popover menu.
  if (usePortalShell()) {
    return (
      <>
        <nav aria-label={rootLabel} className="portal-page-breadcrumb">
          {onRootClick ? (
            <button className="portal-page-breadcrumb-link" onClick={onRootClick} type="button">
              {rootLabel}
            </button>
          ) : (
            <span>{rootLabel}</span>
          )}
          <span aria-hidden className="portal-page-breadcrumb-sep">
            /
          </span>
          {child && (
            <>
              <button className="portal-page-breadcrumb-link" onClick={group.onSelect} type="button">
                {group.label}
              </button>
              <span aria-hidden className="portal-page-breadcrumb-sep">
                /
              </span>
              {grandchild && (
                <>
                  <button className="portal-page-breadcrumb-link" onClick={child.onSelect} type="button">
                    {child.label}
                  </button>
                  <span aria-hidden className="portal-page-breadcrumb-sep">
                    /
                  </span>
                </>
              )}
            </>
          )}
        </nav>
        <PageHeader
          actions={trailing}
          data-slot="page-heading"
          title={grandchild?.label ?? child?.label ?? group.label}
        />
      </>
    )
  }

  return (
    // Classic only: this row rides up under the overlay card's titlebar drag
    // band and never scrolls, so its breadcrumb links and trailing controls
    // carve the band out.
    <div className={cn('mb-3 flex shrink-0 items-start justify-between gap-3 [-webkit-app-region:no-drag]', PAGE_INSET_X)}>
      <nav aria-label={group.label} className="flex min-w-0 items-center gap-1.5 text-xs text-(--ui-text-tertiary)">
        <span className="shrink-0">{rootLabel}</span>
        <ChevronRight aria-hidden className="size-3 shrink-0" />
        {child ? (
          <>
            <Button onClick={group.onSelect} size="inline" variant="text">
              {group.label}
            </Button>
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
