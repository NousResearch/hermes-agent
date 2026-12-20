import './portal-page-header.css'

import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import {
  type ComponentProps,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { WorkspacePageHeaderHostContext } from '@/app/contrib/workspace-page-header'
import { $openSheet, toggleShellSheet } from '@/app/shell/shell-sheet'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { tabMetaContent } from '@/components/ui/tab-dropdown'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'
// The redesign's one page header (DESIGN.md › Page header): every routed page with a title and/or
// tabs renders it, so the H1, its description, the actions and the tab bar sit at the same place on
// every page. Geometry is token-driven (tokens/space.css `--portal-page-*`); the page's own column
// rules place it horizontally.

interface PageHeaderProps extends Omit<ComponentProps<'header'>, 'title'> {
  title: ReactNode
  /** One line under the H1 (a page's description). */
  description?: ReactNode
  /** The page's trail (`PageBreadcrumb`), 8px above the H1 and inside the page top band. */
  breadcrumb?: ReactNode
  /** A tile before the titles (the agent avatar); it spans the title and description rows. */
  leading?: ReactNode
  /** A small line above the H1 (a page's own eyebrow; the agent page uses its breadcrumb instead). */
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
  breadcrumb,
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
    <header
      className={cn('portal-page-header', className)}
      data-breadcrumb={breadcrumb ? '' : undefined}
      data-tabs={tabs ? '' : undefined}
      {...props}
    >
      <div className="portal-page-header-block">
        {breadcrumb}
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
  /** A second row under the tab row for the current tab's own tools (HADESK-336). */
  secondary?: ReactNode
  /** Search, filters and the like, kept reachable while the page scrolls. */
  children?: ReactNode
}

let pageNavToggleMounts = 0

/** True while the workspace page's PageStickyBar already supplies the compact page nav toggle.
 *  Only bars inside the workspace pane count: a route tile stays mounted while hidden behind it. */
export const $pageHasNavToggle = atom(false)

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
  secondary,
  showTitle = false,
  tabs,
  title,
  ...props
}: PageStickyBarProps) {
  const { t } = useI18n()
  const navOpen = useStore($openSheet) === 'nav'
  const workspaceHosted = useContext(WorkspacePageHeaderHostContext)

  useLayoutEffect(() => {
    if (!workspaceHosted) {
      return
    }

    pageNavToggleMounts += 1
    $pageHasNavToggle.set(true)

    return () => {
      pageNavToggleMounts = Math.max(0, pageNavToggleMounts - 1)
      $pageHasNavToggle.set(pageNavToggleMounts > 0)
    }
  }, [workspaceHosted])

  return (
    <div
      className={cn('portal-page-sticky-bar', className)}
      data-pinned={showTitle ? '' : undefined}
      data-secondary={secondary !== undefined ? '' : undefined}
      data-slot="page-sticky-bar"
      data-title-visible={showTitle ? '' : undefined}
      {...props}
    >
      <div className="portal-page-sticky-row" data-slot="page-sticky-row">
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
        {/* Foundations 03.1 (HADESK-236): only the tab bar pins on tabbed pages — never prepend
            a repeated page title that pushes tabs sideways. Tab-less sticky bars keep the title. */}
        {!tabs && title !== undefined && (
          <span aria-hidden className="portal-page-sticky-name" data-slot="page-sticky-name">
            {title}
          </span>
        )}
        {tabs}
        {children ? <div className="portal-page-sticky-controls">{children}</div> : null}
      </div>
      {secondary !== undefined && (
        <div
          className="portal-page-sticky-row portal-page-sticky-row-secondary"
          data-slot="page-sticky-row-secondary"
        >
          {secondary}
        </div>
      )}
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

/** Whether an observer entry has the sentinel above the stick line, not merely outside the root: in a
 *  pane too short to show the sentinel at rest it sits below the root, and flagging that would pin
 *  the bar (and its opaque fill over the header) before anything has scrolled. `rootBounds` is null
 *  only for cross-origin roots; the root's own box minus the inset is the same line. */
function scrolledPast(entry: IntersectionObserverEntry, root: HTMLElement, inset: number): boolean {
  const line = entry.rootBounds?.top ?? root.getBoundingClientRect().top + inset

  return !entry.isIntersecting && entry.boundingClientRect.top < line
}

/** Whether the page header sentinel has scrolled past the line the sticky bar sticks at. A browser
 *  without IntersectionObserver keeps the bar name hidden (the H1 is still the page's name). Both
 *  nodes are callback-ref state, so the observer is installed as soon as the scroller and sentinel
 *  exist.
 *
 *  A sticky bar sticks below its scroller's top padding (the agent page's breadcrumb band, Library's
 *  page top), not at the scroller's edge. The observer's top margin is that padding, so the bar is
 *  flagged the moment it sticks: unflagged, a stuck bar stayed see-through for the padding's height
 *  of scroll (HADESK-393). The padding is re-read when the scroller resizes (a breakpoint moves it). */
export function usePageStickyTitle(root: HTMLElement | null, sentinel: HTMLElement | null): boolean {
  const [collapsed, setCollapsed] = useState(false)

  useEffect(() => {
    if (!root || !sentinel || typeof IntersectionObserver === 'undefined') {
      setCollapsed(false)

      return
    }

    let observer: IntersectionObserver | null = null
    let inset: number | null = null

    const observe = () => {
      const next = parseFloat(root.style.paddingTop || getComputedStyle(root).paddingTop) || 0

      if (next === inset) {
        return
      }

      inset = next
      observer?.disconnect()
      observer = new IntersectionObserver(entries => setCollapsed(scrolledPast(entries.at(-1)!, root, next)), {
        root,
        rootMargin: `${-next}px 0px 0px 0px`
      })
      observer.observe(sentinel)
    }

    // Inline paddingTop is free to read; CSS-driven padding defers to ResizeObserver
    // (which fires after layout, before first paint) so mounting a page never forces
    // a synchronous full-document style recalc.
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(observe)

    if (!resize || root.style.paddingTop) {
      observe()
    }

    resize?.observe(root)

    return () => {
      resize?.disconnect()
      observer?.disconnect()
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

const MORE_RESERVE_PX = 84
const TAB_GAP_PX = 24

/** Pick which tabs stay visible in the row when space is tight; the selected tab always stays visible. */
function partitionVisibleTabs(
  tabs: readonly PageTab[],
  selectedId: string,
  widths: readonly number[],
  availableWidth: number
): { overflow: PageTab[]; visible: PageTab[] } {
  if (tabs.length <= 2 || availableWidth <= 0 || widths.length !== tabs.length) {
    return { overflow: [], visible: [...tabs] }
  }

  const total = widths.reduce((sum, width, idx) => sum + width + (idx > 0 ? TAB_GAP_PX : 0), 0)

  if (total <= availableWidth) {
    return { overflow: [], visible: [...tabs] }
  }

  const budget = Math.max(0, availableWidth - MORE_RESERVE_PX)
  const selectedIndex = Math.max(0, tabs.findIndex(tab => tab.id === selectedId))
  const chosen = new Set<number>([selectedIndex])
  let used = widths[selectedIndex] ?? 0

  for (let i = 0; i < tabs.length; i += 1) {
    if (chosen.has(i)) {
      continue
    }

    const needed = (widths[i] ?? 0) + TAB_GAP_PX

    if (used + needed <= budget) {
      chosen.add(i)
      used += needed
    }
  }

  const visible: PageTab[] = []
  const overflow: PageTab[] = []

  tabs.forEach((tab, idx) => {
    if (chosen.has(idx)) {
      visible.push(tab)
    } else {
      overflow.push(tab)
    }
  })

  return { overflow, visible }
}

/** The page tab bar (Foundations 03.1, HADESK-236): natural-width tabs 24px apart over a 10%
 *  divider hairline with a sliding 2px underline, keyboard-only focus ring around label+count,
 *  and a More menu when narrow. Arrow keys, Home and End move and select (WAI-ARIA automatic tabs). */
export function PageTabs({ label, onChange, tabs, value, variant = 'underline' }: PageTabsProps) {
  const { t } = useI18n()
  const containerRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const tabWidthsRef = useRef<number[]>([])
  const availableWidthRef = useRef(0)
  const [widthsKey, setWidthsKey] = useState('')
  const [availableWidth, setAvailableWidth] = useState(0)
  const [moreOpen, setMoreOpen] = useState(false)
  const [indicator, setIndicator] = useState<{ left: number; width: number } | null>(null)

  const { visible, overflow } = useMemo(
    () =>
      variant === 'underline'
        ? partitionVisibleTabs(tabs, value, tabWidthsRef.current, availableWidth)
        : { overflow: [] as PageTab[], visible: [...tabs] },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- widthsKey invalidates whenever tabWidthsRef changes
    [availableWidth, tabs, value, variant, widthsKey]
  )

  const measure = useCallback(() => {
    const list = listRef.current
    const container = containerRef.current

    if (!list || !container) {
      return
    }

    if (variant === 'underline') {
      const buttons = [...list.querySelectorAll<HTMLButtonElement>('[role="tab"]')]

      if (buttons.length === tabs.length) {
        const measured = buttons.map(btn => btn.offsetWidth)
        const nextKey = measured.join(',')
        tabWidthsRef.current = measured
        setWidthsKey(prev => (prev === nextKey ? prev : nextKey))
      }

      // Measure the parent sticky row's budget (not this content-sized flex child) so moving tabs
      // into More cannot shrink container.clientWidth in a feedback loop or block widening recovery.
      const host = container.parentElement
      const nextWidth = host ? host.clientWidth : container.clientWidth

      if (nextWidth > 0 && nextWidth !== availableWidthRef.current) {
        availableWidthRef.current = nextWidth
        setAvailableWidth(nextWidth)
      }

      const active = buttons.find(btn => btn.getAttribute('aria-selected') === 'true')

      if (active && active.offsetWidth > 0) {
        setIndicator(prev =>
          prev && prev.left === active.offsetLeft && prev.width === active.offsetWidth
            ? prev
            : { left: active.offsetLeft, width: active.offsetWidth }
        )
      } else {
        setIndicator(null)
      }
    }
  }, [tabs.length, variant])

  const tabsSignature = tabs.map(tab => `${tab.id}\0${tab.label}\0${tab.meta ?? ''}`).join('\n')

  useLayoutEffect(() => {
    // On initial mount with ResizeObserver available, defer the first DOM measurement
    // to the ResizeObserver callback (which fires after layout, before first paint) so
    // mounting a page never forces a synchronous full-document layout + double render.
    if (typeof ResizeObserver !== 'undefined' && availableWidthRef.current === 0) {
      return
    }

    measure()
  }, [measure, tabsSignature, value, visible.length])

  useEffect(() => {
    const target = containerRef.current?.parentElement ?? containerRef.current

    if (!target || typeof ResizeObserver === 'undefined') {
      return
    }

    let frame = 0
    const observer = new ResizeObserver(() => {
      if (frame !== 0) {
        return
      }
      frame = requestAnimationFrame(() => {
        frame = 0
        measure()
      })
    })
    observer.observe(target)

    return () => {
      if (frame !== 0) {
        cancelAnimationFrame(frame)
      }
      observer.disconnect()
    }
  }, [measure])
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
    const nextTab = tabs[next]
    onChange(nextTab.id)
    const focusNext = () =>
      listRef.current?.querySelector<HTMLButtonElement>(`[role="tab"][data-tab-id="${CSS.escape(nextTab.id)}"]`)?.focus()

    if (visible.some(tab => tab.id === nextTab.id)) {
      focusNext()
    } else {
      requestAnimationFrame(focusNext)
    }
  }

  return (
    <div className="portal-page-tabs" data-tour="page-tabs" data-variant={variant} ref={containerRef}>
      <div aria-label={label} className="portal-page-tabs-list" onKeyDown={onKeyDown} ref={listRef} role="tablist">
        {visible.map(tab => {
          const selected = tab.id === value
          const countLabel = typeof tab.meta === 'number' || typeof tab.meta === 'string' ? `${tab.label}, ${tab.meta}` : undefined

          return (
            <button
              aria-label={countLabel}
              aria-selected={selected}
              data-tab-id={tab.id}
              data-tour={`tab-${tab.id}`}
              key={tab.id}
              onClick={event => {
                event.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' })
                onChange(tab.id)
              }}
              role="tab"
              tabIndex={selected ? 0 : -1}
              type="button"
            >
              <span className="portal-page-tab-content">
                <span className="portal-page-tab-label">{tab.label}</span>
                {tab.meta !== undefined && (
                  <span aria-hidden className="portal-page-tab-count">
                    {tabMetaContent(tab.meta)}
                  </span>
                )}
              </span>
            </button>
          )
        })}
        {variant === 'underline' && indicator && (
          <span
            aria-hidden
            className="portal-page-tabs-indicator"
            data-slot="page-tabs-indicator"
            style={{ '--tab-indicator-left': `${indicator.left}px`, '--tab-indicator-width': `${indicator.width}px` } as CSSProperties}
          />
        )}
      </div>
      {overflow.length > 0 && (
        <DropdownMenu onOpenChange={setMoreOpen} open={moreOpen}>
          <DropdownMenuTrigger asChild>
            <button
              aria-expanded={moreOpen}
              aria-label={t.catalog.more}
              className="portal-page-tabs-more"
              data-slot="page-tabs-more"
              type="button"
            >
              <span>{t.catalog.more}</span>
              <ChevronDown aria-hidden className="size-3.5" />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="portal-page-tabs-more-menu">
            {overflow.map(tab => (
              <DropdownMenuItem
                key={tab.id}
                onSelect={() => {
                  onChange(tab.id)
                  setMoreOpen(false)
                }}
              >
                <span>{tab.label}</span>
                {tab.meta !== undefined && <span className="ms-auto portal-page-tab-count">{tabMetaContent(tab.meta)}</span>}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  )
}
