import type { ComponentProps, ReactNode } from 'react'

import { RowButton } from '@/components/ui/row-button'
import { ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'

interface PortalSectionHeaderProps extends Omit<ComponentProps<'div'>, 'children'> {
  label: string
  /** Present only for collapsible sections; the header then becomes the disclosure button. */
  open?: boolean
  onToggle?: () => void
  /** A count badge beside the disclosure (Agents, 147:6259). */
  count?: number
  action?: ReactNode
}

/** A section's caption (label 16292:15524): the label on the row inset with the disclosure chevron
 *  right after it, then at the end an optional count badge and a trailing action. */
/** Any other div prop lands on the row itself: a reorderable header (a Bot Mode section) spreads its
 *  drag wiring here, and a context-menu trigger (`asChild`) its handlers and ref. */
export function PortalSectionHeader({
  label,
  open,
  onToggle,
  count,
  action,
  className,
  ...rest
}: PortalSectionHeaderProps) {
  const trailing = (
    <>
      {onToggle && <ChevronDown aria-hidden className="portal-section-chevron" />}
      {count !== undefined && count > 0 && (
        <span aria-hidden className="portal-section-count">
          {count}
        </span>
      )}
    </>
  )

  return (
    <div className={cn('portal-section-header', className)} data-slot="sidebar-section-label" {...rest}>
      {onToggle ? (
        <RowButton aria-expanded={open} className="portal-section-title" onClick={onToggle}>
          <span className="portal-section-label">{label}</span>
          {trailing}
        </RowButton>
      ) : (
        <span className="portal-section-title">
          <span className="portal-section-label">{label}</span>
          {trailing}
        </span>
      )}
      {action}
    </div>
  )
}
