import './global-overviews.css'

import { type ComponentProps, type ReactNode, type Ref, useLayoutEffect, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { EmptyState } from '@/components/ui/empty-state'
import { Skeleton } from '@/components/ui/skeleton'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PageCard, PageSection } from '../redesign/page-section'

// Layout blocks for the redesigned settings pages (Figma 856:*): a page stack, grouped-row cards and
// collapsible "Advanced"-style disclosures. Classic renders the pre-redesign wrapper each call site
// already had — none by default — so classic layout stays byte-identical.

interface SettingsOverviewProps {
  children: ReactNode
  className?: string
}

/** The page's vertical rhythm: 32px between sections (--portal-page-rhythm). */
export function SettingsOverview({ children, className }: SettingsOverviewProps) {
  const redesign = usePortalShell()

  return redesign ? <div className={cn('global-settings-overview', className)}>{children}</div> : <>{children}</>
}

interface SettingsGroupProps {
  children?: ReactNode
  /** Omitted, the header still renders for a `description`/`action` on a page whose own H1 names it. */
  title?: ReactNode
  /** One line under the heading (895:17703 "Messages sent here reach this agent."). */
  description?: ReactNode
  /** Right-aligned note on the heading row ("Saved to this browser", a count). */
  meta?: ReactNode
  /** Trailing action control on the heading row (a section-wide "Reset all to main"). */
  action?: ReactNode
  id?: string
}

/** A titled section (856:3409): shared section header flush on the text edge, 12px to its cards. Classic shows no heading. */
export function SettingsGroup({ action, children, description, id, meta, title }: SettingsGroupProps) {
  const redesign = usePortalShell()

  if (!redesign) {
    return <>{children}</>
  }

  // A page whose route frame already names the section (a Settings sub-page's H1) still needs the
  // description and its action on a header row; render that row on the same shared classes.
  if (title === undefined) {
    const hasHead = Boolean(description || meta !== undefined || action)

    return (
      <section className="global-settings-section" data-slot="portal-section" id={id}>
        {hasHead && (
          <div
            className="global-settings-section-head-headless flex flex-wrap items-center justify-between gap-3"
            data-slot="portal-section-head"
          >
            {description && <p className="portal-section-description min-w-0">{description}</p>}
            {(meta !== undefined || action) && (
              <div className="portal-section-trailing shrink-0">
                {meta !== undefined && <span className="portal-section-meta">{meta}</span>}
                {action}
              </div>
            )}
          </div>
        )}
        {children}
      </section>
    )
  }

  return (
    <PageSection
      action={action}
      className="global-settings-section"
      description={description}
      headerClassName="global-settings-section-head"
      heading="h3"
      id={id}
      meta={meta}
      title={title}
    >
      {children}
    </PageSection>
  )
}

/** The page's one-line description under its H1 (856:3405). The heading belongs to the route frame,
 *  so the page renders only the line; classic pages never had one. */
export function SettingsPageDescription({ children, className }: { children: ReactNode; className?: string }) {
  const redesign = usePortalShell()

  return redesign ? (
    <p className={className} data-slot="page-description">
      {children}
    </p>
  ) : null
}

interface SettingsAddRowProps extends Omit<ComponentProps<'button'>, 'className' | 'type'> {
  children: ReactNode
  /** Codicon name; a list card's own add action keeps the default plus. */
  icon?: string
}

/** The last row of a list card (856:5142 "+ Add connection"): a full-width quiet button. */
export function SettingsAddRow({ children, icon = 'add', ...props }: SettingsAddRowProps) {
  return (
    <button className="global-settings-add-row portal-row-bleed-hover" type="button" {...props}>
      <Codicon aria-hidden name={icon} />
      <span className="global-settings-add-label">{children}</span>
    </button>
  )
}

interface SettingsCardProps extends Omit<ComponentProps<'div'>, 'className'> {
  className?: string
  /** Classic's own wrapper div and its class (`''` is a plain div); omitted, classic adds no element. */
  classicClassName?: string
}

/** Grouped rows on the shared borderless bleeding Portal card with hairline dividers between them. */
export function SettingsCard({ className, classicClassName, ...props }: SettingsCardProps) {
  const redesign = usePortalShell()

  if (redesign) {
    return <PageCard className={cn('global-settings-card', className)} {...props} />
  }

  return classicClassName === undefined ? (
    <>{props.children}</>
  ) : (
    <div className={classicClassName || undefined} {...props} />
  )
}

interface SettingsCardSkeletonProps {
  /** Settings rows (the card's 64px row) the loaded card is expected to hold. */
  rows: number
  /** The card closes with an "+ Add …" row. */
  addRow?: boolean
}

/** A list card still loading: the loaded card's own rows at their own heights, so the content that
 *  replaces it lands where the placeholder stood and nothing under it moves. */
export function SettingsCardSkeleton({ addRow = false, rows }: SettingsCardSkeletonProps) {
  return (
    <PageCard aria-hidden className="global-settings-card">
      {Array.from({ length: rows }, (_, index) => (
        <div className="global-settings-skeleton-row" key={index}>
          <Skeleton className="h-3.5 w-40 max-w-full" />
          <Skeleton className="h-3 w-64 max-w-full" />
        </div>
      ))}
      {addRow && (
        <div className="global-settings-skeleton-row" data-add-row>
          <Skeleton className="h-3.5 w-24" />
        </div>
      )}
    </PageCard>
  )
}

/** A list card with nothing in it yet. The redesign uses the one empty block (877:3596) as the card's
 *  flush row; classic keeps the quiet line it always showed. */
export function SettingsEmptyRow({ title }: { title: string }) {
  return usePortalShell() ? <EmptyState title={title} /> : <p className="global-settings-empty-row">{title}</p>
}

interface SettingsLinkRowProps {
  title: ReactNode
  description?: ReactNode
  /** Quiet trailing note before the chevron (a source, a count). */
  meta?: ReactNode
  onClick: () => void
}

/** A list card row that opens something (a blueprint, a sub-page): label, help line, chevron. */
export function SettingsLinkRow({ description, meta, onClick, title }: SettingsLinkRowProps) {
  return (
    <button className="global-settings-link-row portal-row-bleed-hover" onClick={onClick} type="button">
      <span className="global-settings-link-row-text">
        <span className="global-settings-link-row-title">{title}</span>
        {description && <span className="global-settings-link-row-description">{description}</span>}
      </span>
      {meta && <span className="global-settings-link-row-meta">{meta}</span>}
      <Codicon aria-hidden name="chevron-right" />
    </button>
  )
}

interface SettingsFooterProps {
  children: ReactNode
}

/** The page's closing hairline and right-aligned quiet action (856:3477 "Reset appearance to defaults"). */
export function SettingsFooter({ children }: SettingsFooterProps) {
  return <div className="global-settings-footer">{children}</div>
}

interface SettingsDisclosureProps {
  children: ReactNode
  title: ReactNode
  description?: ReactNode
  /** Badge beside the caret. Omitted, it counts the settings rendered inside; pass it when the
   *  body lists items rather than settings (archived chats, the full shortcut list), or to say how
   *  things stand instead ("Set up"). */
  count?: ReactNode
  /** What classic renders above the children instead of a summary row. */
  classicHeading?: ReactNode
  className?: string
  /** Starts expanded (a deep link points inside it). */
  open?: boolean
  /** The user opened or closed it (a route that owns the expanded state follows along). */
  onOpenChange?: (open: boolean) => void
  ref?: Ref<HTMLDetailsElement>
}

/** Every setting control row carries it: ListRow (and so ToggleRow), credential key cards. */
const SETTINGS_ROW = '[data-setting]'

/** Top-level settings under `body`: a row nested in another row's `below` is part of that one. */
function countSettingsRows(body: HTMLElement) {
  return [...body.querySelectorAll(SETTINGS_ROW)].filter(
    row => !body.contains(row.parentElement?.closest(SETTINGS_ROW) ?? null)
  ).length
}

/** Live count of the settings a disclosure body renders; rows mount late (config loads), so it follows the DOM. */
function useRenderedSettingsCount(enabled: boolean) {
  const body = useRef<HTMLDivElement>(null)
  const [count, setCount] = useState(0)

  useLayoutEffect(() => {
    const element = body.current

    if (!enabled || !element) {
      return
    }

    const update = () => setCount(countSettingsRows(element))
    const observer = new MutationObserver(update)
    update()
    observer.observe(element, { childList: true, subtree: true })

    return () => observer.disconnect()
  }, [enabled])

  return { body, count }
}

/** A collapsed card (856:3467): title, optional description and count, chevron that flips on open. */
export function SettingsDisclosure({
  children,
  classicHeading,
  className,
  count,
  description,
  open,
  onOpenChange,
  ref,
  title
}: SettingsDisclosureProps) {
  const redesign = usePortalShell()
  const rendered = useRenderedSettingsCount(redesign && count === undefined)
  const badge = count ?? (rendered.count || undefined)

  if (!redesign) {
    return (
      <div>
        {classicHeading}
        {children}
      </div>
    )
  }

  return (
    <details
      className={cn('global-settings-disclosure group', className)}
      onToggle={onOpenChange && (event => onOpenChange(event.currentTarget.open))}
      open={open || undefined}
      ref={ref}
    >
      <summary>
        <span className="global-settings-disclosure-text">
          <span className="global-settings-disclosure-title">{title}</span>
          {description && <span className="global-settings-disclosure-description">{description}</span>}
        </span>
        {badge !== undefined && <span className="global-settings-disclosure-count">{badge}</span>}
        <Codicon aria-hidden className="global-settings-disclosure-caret" name="chevron-down" />
      </summary>
      <div className="global-settings-disclosure-body" ref={rendered.body}>
        {children}
      </div>
    </details>
  )
}
