import './portal-page-header.css'

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type KeyboardEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState
} from 'react'

import { $openSheet, toggleShellSheet } from '@/app/shell/shell-sheet'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { Button } from '@/components/ui/button'
import { tabMetaContent } from '@/components/ui/tab-dropdown'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
// The redesign's one page header (DESIGN.md › Page header): every routed page with a title and/or
// tabs renders it, so the H1, its description, the actions and the tab bar sit at the same place on
// every page. Geometry is token-driven (tokens/space.css `--portal-page-*`); the page's own column
// rules place it horizontally.

interface PageHeaderProps extends Omit<ComponentProps<'header'>, 'title'> {
  title: ReactNode
  /** One line under the H1 (a page description, an agent's status meta). */
  description?: ReactNode
  /** A tile before the titles (the agent avatar); it spans the title and description rows. */
  leading?: ReactNode
  /** A small line above the H1 (the agent's home path). */
  eyebrow?: ReactNode
  /** A chip beside the H1, outside the heading's name (the agent's machine). */
  badge?: ReactNode
  /** Controls at the end of the H1 row. */
  actions?: ReactNode
  /** A `PageTabs` row. With tabs the title block always reserves its full height, so the tab bar
   *  lands at one y whether or not a page has a description. */
  tabs?: ReactNode
}

export function PageHeader({
  actions,
  badge,
  className,
  description,
  eyebrow,
  leading,
  tabs,
  title,
  ...props
}: PageHeaderProps) {
  const heading = <h1>{title}</h1>

  return (
    <header className={cn('portal-page-header', className)} data-tabs={tabs ? '' : undefined} {...props}>
      <div
        className="portal-page-header-title"
        data-eyebrow={eyebrow ? '' : undefined}
        data-leading={leading ? '' : undefined}
      >
        {leading && <div className="portal-page-header-leading">{leading}</div>}
        {eyebrow && <div className="portal-page-header-eyebrow">{eyebrow}</div>}
        {badge ? (
          <div className="portal-page-header-name">
            {heading}
            {badge}
          </div>
        ) : (
          heading
        )}
        {description && <div className="portal-page-header-description">{description}</div>}
        {actions && <div className="portal-page-header-actions">{actions}</div>}
      </div>
      {tabs}
    </header>
  )
}

interface PageStickyBarProps extends Omit<ComponentProps<'div'>, 'title'> {
  /** The compact page name: the bar shows it once the big title has scrolled out of view. */
  title?: ReactNode
  /** The compact name is visible (the page's H1 has left the top of its scroller). */
  showTitle?: boolean
  /** A `PageTabs` row (or another one-row control) at the bar's start. */
  tabs?: ReactNode
  /** Search, filters and the like, kept reachable while the page scrolls. */
  children?: ReactNode
}

/**
 * The one slim bar a scrolling page keeps at its top (DESIGN.md › Page header): the compact page
 * name once the H1 has gone, the tabs, and the search/filter controls. It is opaque and sits above
 * the scrolling content, so everything enters under its hairline instead of being clipped by a
 * pinned header block. `position: sticky` (portal-page-header.css) needs the page's single scroller
 * and no `backdrop-filter`: the fill is the page surface.
 */
export function PageStickyBar({
  children,
  className,
  showTitle = false,
  tabs,
  title,
  ...props
}: PageStickyBarProps) {
  const { t } = useI18n()
  const navOpen = useStore($openSheet) === 'nav'

  return (
    <div
      className={cn('portal-page-sticky-bar', className)}
      data-slot="page-sticky-bar"
      data-title-visible={showTitle ? '' : undefined}
      {...props}
    >
      <div className="portal-page-sticky-row">
        <Button
          aria-expanded={navOpen}
          aria-label={navOpen ? t.titlebar.hideSidebar : t.titlebar.showSidebar}
          className="portal-chrome-button shrink-0 sm:hidden"
          data-slot="page-nav-toggle"
          onClick={() => toggleShellSheet('nav')}
          size="icon-titlebar"
          type="button"
          variant="ghost"
        >
          <TitlebarIcon name={navOpen ? 'layout-sidebar-left' : 'layout-sidebar-left-off'} />
        </Button>
        {title !== undefined && (
          <span aria-hidden className="portal-page-sticky-name" data-slot="page-sticky-name">
            {title}
          </span>
        )}
        {tabs}
        {children ? <div className="portal-page-sticky-controls">{children}</div> : null}
      </div>
    </div>
  )
}

/**
 * A zero-height marker the caller places where the page's title block ends. `usePageStickyTitle`
 * watches it inside the page's scroller and reports when it has left the top: from then on the
 * sticky bar carries the compact page name.
 */
export function PageHeaderSentinel({ className, ...props }: ComponentProps<'div'>) {
  return (
    <div
      aria-hidden
      className={cn('portal-page-header-sentinel', className)}
      data-slot="page-header-sentinel"
      {...props}
    />
  )
}

/** Whether the page header sentinel has scrolled out of its scroller's top edge. A browser without
 *  IntersectionObserver keeps the bar name hidden (the H1 is still the page's name). Both nodes are
 *  callback-ref state, so the observer is installed as soon as the scroller and sentinel exist. */
export function usePageStickyTitle(root: HTMLElement | null, sentinel: HTMLElement | null): boolean {
  const [collapsed, setCollapsed] = useState(false)

  useEffect(() => {
    if (!root || !sentinel || typeof IntersectionObserver === 'undefined') {
      setCollapsed(false)

      return
    }

    const observer = new IntersectionObserver(
      entries => setCollapsed(entries.some(entry => !entry.isIntersecting)),
      { root }
    )

    observer.observe(sentinel)

    return () => {
      observer.disconnect()
      setCollapsed(false)
    }
  }, [root, sentinel])

  return Boolean(root && sentinel && collapsed)
}

export interface PageTab {
  id: string
  label: string
  /** A count after the label: `null` while it loads (a reserved placeholder), `undefined` for none. */
  meta?: number | string | null
}

interface PageTabsProps {
  /** The tab list's accessible name. */
  label: string
  /** `underline` (default): tabs over a hairline rail. `segmented`: one filled track whose selected
   *  tab is filled in the brand colour (the agent page, 18563:12870). Roles and keys are the same. */
  variant?: 'segmented' | 'underline'
  tabs: readonly PageTab[]
  value: string
  onChange: (id: string) => void
}

const STEP: Record<string, (index: number, count: number) => number> = {
  ArrowRight: (index, count) => (index + 1) % count,
  ArrowLeft: (index, count) => (index - 1 + count) % count,
  Home: () => 0,
  End: (_index, count) => count - 1
}

const MIRRORED: Record<string, string> = { ArrowLeft: 'ArrowRight', ArrowRight: 'ArrowLeft' }

/** The page tab bar (877:4200): equal-width tabs over a hairline rail, a 2px brand underline on the
 *  selected one. Every tab takes the widest tab's width and a count reserves its room while it
 *  loads, so neither switching tabs nor a count arriving moves anything. Arrow keys, Home and End
 *  move between tabs and select them (WAI-ARIA tabs, automatic activation). */
export function PageTabs({ label, onChange, tabs, value, variant = 'underline' }: PageTabsProps) {
  const listRef = useRef<HTMLDivElement>(null)

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.metaKey || event.ctrlKey || event.altKey) {
      return
    }

    const rtl = getComputedStyle(event.currentTarget).direction === 'rtl'
    const step = STEP[(rtl && MIRRORED[event.key]) || event.key]
    const current = tabs.findIndex(tab => tab.id === value)
    if (!step || current < 0) {
      return
    }

    event.preventDefault()
    const next = step(current, tabs.length)
    onChange(tabs[next].id)
    listRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
  }

  return (
    <div className="portal-page-tabs" data-tour="page-tabs" data-variant={variant}>
      <div aria-label={label} className="portal-page-tabs-list" onKeyDown={onKeyDown} ref={listRef} role="tablist">
        {tabs.map(tab => {
          const selected = tab.id === value

          return (
            <button
              aria-selected={selected}
              data-tour={`tab-${tab.id}`}
              key={tab.id}
              onClick={event => {
                // On a phone the row scrolls sideways: a tab tapped at its edge comes fully into view.
                event.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' })
                onChange(tab.id)
              }}
              role="tab"
              tabIndex={selected ? 0 : -1}
              type="button"
            >
              <span>{tab.label}</span>
              {tab.meta !== undefined && <span className="portal-page-tab-count">{tabMetaContent(tab.meta)}</span>}
            </button>
          )
        })}
      </div>
    </div>
  )
}
