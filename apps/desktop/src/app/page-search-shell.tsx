import './page-search-shell.css'

import { createContext, type ReactNode, useCallback, useContext, useEffect, useState } from 'react'
import { createPortal } from 'react-dom'

import { SearchField } from '@/components/ui/search-field'
import { ResponsiveTabs } from '@/components/ui/tab-dropdown'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PageHeader, PageHeaderSentinel, PageStickyBar, PageTabs, usePageStickyTitle } from './redesign/page-header'

/**
 * The slot a redesigned page shell puts in its slim sticky bar. A page's own search and filters
 * (the Connections toolbar, the catalog's search and filter rows) register their content here so
 * they stay reachable while the page scrolls, instead of being pinned outside the scroller or
 * scrolled away with it. Null in classic, embedded and headerless surfaces: those render in flow.
 * The node is null for the one render before the bar's slot div mounts; the controls wait for it
 * rather than flashing in the body first.
 */
interface PageStickyControlsSlot {
  node: HTMLElement | null
  secondary: HTMLElement | null
  secondaryEnabled: boolean
  /** The tab row's trailing slot: the active tab's own management actions (HADESK-624). */
  tabTrailing: HTMLElement | null
}

const PageStickyControlsContext = createContext<PageStickyControlsSlot | null>(null)

/** Whether the bar mounts its second (tab tools) row. */
function hasSecondaryRow(showStickyBar: boolean, action: ReactNode): boolean {
  return showStickyBar && action !== undefined
}

/** The bar's second row: the tab portals its tools into `slot`; the page's own action (the
 *  inventory's agent scope) follows. */
function secondaryControlsRow(
  show: boolean,
  action: ReactNode,
  slot: (node: HTMLDivElement | null) => void
): ReactNode {
  if (!show) {
    return undefined
  }

  return (
    <div className="portal-page-sticky-controls portal-page-sticky-controls-secondary">
      <div className="page-sticky-slot" ref={slot} />
      {action}
    </div>
  )
}

function stickyControlsValue(
  show: boolean,
  node: HTMLElement | null,
  hasSecondary: boolean,
  secondary: HTMLElement | null,
  tabTrailing: HTMLElement | null
): PageStickyControlsSlot | null {
  return show
    ? {
        node,
        secondary: hasSecondary ? secondary : null,
        secondaryEnabled: hasSecondary,
        tabTrailing
      }
    : null
}

/** Renders a page's search/filter controls in the shell's sticky bar when there is one, and in the
 *  page body (the classic, embedded layout) when there is not. */
export function PageStickyControls({ children }: { children: ReactNode }) {
  const slot = useContext(PageStickyControlsContext)

  if (!slot) {
    return <>{children}</>
  }

  return slot.node ? createPortal(children, slot.node) : null
}

/** The bar's second row: a tab's own tools under the tab row (HADESK-336). Only a shell that declares
 *  `secondaryAction` renders the row; callers that need it should gate on `usePageStickySecondary`. */
export function PageStickySecondaryControls({ children }: { children: ReactNode }) {
  const slot = useContext(PageStickyControlsContext)

  if (!slot?.secondaryEnabled) {
    return <>{children}</>
  }

  return slot.secondary ? createPortal(children, slot.secondary) : null
}

/** The active tab's management actions (HADESK-624): icon controls at the tab row's end. Falls back
 *  to its in-flow position where there is no sticky bar (classic, embedded, headerless). */
export function PageStickyTabTrailing({ children }: { children: ReactNode }) {
  const slot = useContext(PageStickyControlsContext)

  if (!slot?.tabTrailing) {
    return <>{children}</>
  }

  return createPortal(children, slot.tabTrailing)
}

/** Whether the page's sticky bar carries a second (tab-tools) row. False in classic, embedded and
 *  headerless surfaces, where those tools render in the page body. */
export function usePageStickySecondary(): boolean {
  return useContext(PageStickyControlsContext)?.secondaryEnabled ?? false
}

// Tabs are data, not nodes: the shell owns their presentation so every page
// gets the same behavior — a centered TextTab row on wide viewports that
// collapses into a dropdown when the header can't fit both search and tabs.
export interface PageShellTab {
  id: string
  label: string
  /** Count badge. `null` = still loading (renders a skeleton); `undefined` = no badge. */
  meta?: string | number | null
}

interface PageSearchShellProps extends React.ComponentProps<'section'> {
  children: ReactNode
  /** Full-page V2 heading. Embedded surfaces omit it. */
  pageTitle?: string
  /** A drill-down surface draws its own header (back link and title); the shell omits its own. */
  hideHeader?: boolean
  /** Embedded inside a parent page tab: omit page title/description but keep search & trailing actions. */
  headerless?: boolean
  pageDescription?: ReactNode
  tabs?: PageShellTab[]
  activeTab?: string
  onTabChange?: (id: string) => void
  /** Secondary filters: pinned with the tabs and search on a redesigned page. */
  filters?: ReactNode
  /** Header search; a shell that hides it (or whose tabs own their search) omits these. */
  onSearchChange?: (value: string) => void
  searchPlaceholder?: string
  /** Data-derived rotating placeholder nudges (see SearchField.hints). */
  searchHints?: string[]
  searchValue?: string
  /** Hide the search field when there's nothing to search (empty dataset). */
  searchHidden?: boolean
  tabsAlign?: 'center' | 'start'
  /** Right-aligned control in the header's trailing cell (e.g. a refresh button)
   *  so mouse users get a visible affordance for the refresh hotkey. */
  searchTrailingAction?: ReactNode
  /** The page header's own actions (the inventory's profile scope, HADESK-624): they sit on the H1
   *  row, above the tab row, so they visibly govern every tab. Only the redesigned single-scroller
   *  reads this; classic and embedded surfaces keep their header actions in `searchTrailingAction`. */
  pageActions?: ReactNode
  /** A second row under the tab row for the current tab's own tools (HADESK-336). Passing it is
   *  what mounts the row; the tab portals its controls into it with `PageStickySecondaryControls`. */
  secondaryAction?: ReactNode
}

function ShellTabs({
  tabs,
  activeTab,
  onTabChange,
  align
}: {
  tabs: PageShellTab[]
  activeTab?: string
  onTabChange?: (id: string) => void
  align?: 'center' | 'start'
}) {
  return (
    <ResponsiveTabs
      onChange={id => onTabChange?.(id)}
      tabs={tabs}
      value={activeTab ?? tabs[0]?.id ?? ''}
      wideClassName={align === 'start' ? 'justify-start' : 'justify-center'}
    />
  )
}

/** The page's tab row in the shape its shell needs: the redesign's `PageTabs` (which the slim sticky
 *  bar holds) or classic's responsive row (which the header holds). */
function ShellTabStrip({
  activeTab,
  onTabChange,
  pageTitle,
  redesigned,
  tabs,
  tabsAlign
}: {
  activeTab?: string
  onTabChange?: (id: string) => void
  pageTitle?: string
  redesigned: boolean
  tabs?: PageShellTab[]
  tabsAlign: 'center' | 'start'
}) {
  if (!tabs?.length) {
    return null
  }

  return redesigned ? (
    <PageTabs
      label={pageTitle!}
      onChange={id => onTabChange?.(id)}
      tabs={tabs}
      value={activeTab ?? tabs[0]?.id ?? ''}
    />
  ) : (
    <ShellTabs activeTab={activeTab} align={tabsAlign} onTabChange={onTabChange} tabs={tabs} />
  )
}

interface ShellHeaderProps {
  hideHeader: boolean
  headerless: boolean
  redesigned: boolean
  /** The redesigned single-scroller: the H1 scrolls, the slim bar holds tabs and search. */
  singleScroll: boolean
  pageTitle?: string
  pageDescription?: ReactNode
  /** The redesigned header's own actions (HADESK-624). */
  pageActions?: ReactNode
  search: React.ReactNode
  searchHidden: boolean
  searchTrailingAction?: React.ReactNode
  tabStrip: React.ReactNode
  tabsAlign: 'center' | 'start'
}

function ShellHeader({
  hideHeader,
  headerless,
  redesigned,
  singleScroll,
  pageTitle,
  pageDescription,
  pageActions,
  search,
  searchHidden,
  searchTrailingAction,
  tabStrip,
  tabsAlign
}: ShellHeaderProps) {
  if (hideHeader) {
    return null
  }

  if (headerless) {
    if (!search && !searchTrailingAction) {
      return null
    }

    return (
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        {search && <div className="page-header-search">{search}</div>}
        {searchTrailingAction}
      </div>
    )
  }

  if (redesigned) {
    // In the single-scroller the tabs, search and trailing controls live in the slim sticky bar;
    // only the title, description and any other page action scroll with the content.
    return (
      <PageHeader
        actions={
          singleScroll
            ? pageActions
            : (search || searchTrailingAction) && (
                <>
                  {search && <div className="page-header-search">{search}</div>}
                  {searchTrailingAction}
                </>
              )
        }
        className="page-header"
        description={pageDescription}
        tabs={singleScroll ? undefined : tabStrip}
        title={pageTitle!}
      />
    )
  }

  return (
    <ClassicPageHeader
      actions={searchTrailingAction}
      search={search}
      searchHidden={searchHidden}
      tabs={tabStrip}
      tabsAlign={tabsAlign}
    />
  )
}

export function PageSearchShell({
  children,
  className,
  pageTitle,
  hideHeader = false,
  headerless = false,
  pageDescription,
  pageActions,
  tabs,
  activeTab,
  onTabChange,
  filters,
  onSearchChange,
  searchPlaceholder,
  searchHints,
  searchValue,
  searchHidden = false,
  tabsAlign = 'center',
  secondaryAction,
  searchTrailingAction,
  ...props
}: PageSearchShellProps) {
  const redesigned = usePortalShell() && [Boolean(pageTitle), hideHeader, headerless].some(Boolean)
  const search = !searchHidden && onSearchChange && (
    <SearchField
      containerClassName={redesigned ? 'w-full min-w-0' : 'max-w-[45vw]'}
      hints={searchHints}
      onChange={onSearchChange}
      placeholder={searchPlaceholder ?? ''}
      value={searchValue ?? ''}
      variant={redesigned ? 'box' : 'underline'}
    />
  )

  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null)
  const [sentinelNode, setSentinelNode] = useState<HTMLDivElement | null>(null)
  const titleCollapsed = usePageStickyTitle(scrollNode, sentinelNode)

  // Foundations 03.1: switching tabs while pinned keeps the bar pinned and starts the new tab at its top.
  const handleTabChange = useCallback(
    (id: string) => {
      onTabChange?.(id)

      if (titleCollapsed && scrollNode && sentinelNode) {
        scrollNode.scrollTo({ top: sentinelNode.offsetTop })
      }
    },
    [onTabChange, scrollNode, sentinelNode, titleCollapsed]
  )

  const tabStrip = tabs?.length ? (
    <ShellTabStrip
      activeTab={activeTab}
      onTabChange={handleTabChange}
      pageTitle={pageTitle}
      redesigned={redesigned}
      tabs={tabs}
      tabsAlign={tabsAlign}
    />
  ) : null

  const singleScroll = redesigned && !headerless
  const showStickyBar =
    singleScroll && !hideHeader && [tabs?.length, search, searchTrailingAction, filters, secondaryAction].some(Boolean)
  // HADESK-336: a tab that declares its own tools gets a second row under the tab row. The row is
  // part of the same pinned bar, so the tools stay reachable while the page scrolls.
  const showSecondary = hasSecondaryRow(showStickyBar, secondaryAction)

  // A page's own search/filters (Connections, the catalog tabs) render into the bar only when there
  // is one; classic, embedded and headerless surfaces keep them in the page body, unchanged.
  const [stickySlot, setStickySlot] = useState<HTMLElement | null>(null)
  const [secondarySlot, setSecondarySlot] = useState<HTMLElement | null>(null)
  const [tabTrailingSlot, setTabTrailingSlot] = useState<HTMLElement | null>(null)

  // `/` focuses the sticky bar's search field unless typing in an input or a modal/menu is open.
  useEffect(() => {
    if (!showStickyBar || !scrollNode) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== '/' ||
        event.defaultPrevented ||
        event.repeat ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey
      ) {
        return
      }
      if (
        isEditableTarget(event.target) ||
        document.querySelector(
          '[role="menu"], [role="dialog"], [role="alertdialog"], [role="listbox"], [aria-modal="true"]'
        ) !== null
      ) {
        return
      }
      const input = scrollNode.querySelector<HTMLInputElement>(
        '[data-slot="page-sticky-bar"] input[type="search"], [data-slot="page-sticky-bar"] [data-slot="search-field"] input'
      )

      if (input) {
        event.preventDefault()
        input.focus()
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [scrollNode, showStickyBar])
  return (
    <section
      {...props}
      className={cn(
        'flex h-full min-w-0 flex-col overflow-hidden bg-(--ui-chat-surface-background)',
        { 'page-redesigned': redesigned, 'page-single-scroll': singleScroll },
        className
      )}
      data-page-surface={redesigned || undefined}
    >
      {/*
        Header lives in the page body, below the window chrome (the shell floats
        traffic lights over the top titlebar-height strip, which the `pt` clears
        and leaves draggable). Search left, tabs centered on the page via the
        1fr/auto/1fr grid; the trailing 1fr keeps the center honest.
      */}
      {/*
        IMPORTANT: do NOT put `-webkit-app-region: drag` on this header. It spans
        full width over the band where the floating titlebar icon clusters live,
        and an overlapping OS drag region eats their clicks at the compositor
        level (pointer-events / no-drag carve-outs across separate stacking
        contexts don't reliably fix it on macOS). The shell already supplies a
        draggable titlebar strip that is `calc()`'d around the icon clusters
        (see app-shell.tsx), so window dragging still works here.
      */}
      {singleScroll ? (
        <div className="page-scroll" data-slot="page-scroll" ref={setScrollNode}>
          <ShellHeader
            headerless={headerless}
            hideHeader={hideHeader}
            pageActions={pageActions}
            pageDescription={pageDescription}
            pageTitle={pageTitle}
            redesigned={redesigned}
            search={search}
            searchHidden={searchHidden}
            searchTrailingAction={searchTrailingAction}
            singleScroll
            tabsAlign={tabsAlign}
            tabStrip={tabStrip}
          />
          {showStickyBar ? (
            <>
              <PageHeaderSentinel ref={setSentinelNode} />
              <PageStickyBar
                secondary={secondaryControlsRow(showSecondary, secondaryAction, setSecondarySlot)}
                showTitle={titleCollapsed}
                tabs={tabStrip}
                title={pageTitle}
              >
                <div className="page-sticky-slot" ref={setStickySlot} />
                {search && <div className="page-header-search">{search}</div>}
                {searchTrailingAction}
                {filters ? <div className="page-sticky-filters">{filters}</div> : null}
                <div
                  className="page-sticky-tab-actions"
                  data-slot="page-sticky-row-tab-trailing"
                  ref={setTabTrailingSlot}
                />
              </PageStickyBar>
            </>
          ) : null}
          <PageStickyControlsContext.Provider
            value={stickyControlsValue(showStickyBar, stickySlot, showSecondary, secondarySlot, tabTrailingSlot)}
          >
            <div className="page-search-body">{children}</div>
          </PageStickyControlsContext.Provider>
        </div>
      ) : (
        <>
          <div className="shrink-0">
            <ShellHeader
              headerless={headerless}
              hideHeader={hideHeader}
              pageDescription={pageDescription}
              pageTitle={pageTitle}
              redesigned={redesigned}
              search={search}
              searchHidden={searchHidden}
              searchTrailingAction={searchTrailingAction}
              singleScroll={false}
              tabsAlign={tabsAlign}
              tabStrip={tabStrip}
            />
            {filters ? <div className="flex flex-wrap items-center gap-x-2 gap-y-1 px-3 pb-2">{filters}</div> : null}
          </div>
          <div className="page-search-body min-h-0 flex-1 overflow-hidden bg-(--ui-chat-surface-background)">
            {children}
          </div>
        </>
      )}
    </section>
  )
}

function ClassicPageHeader({
  tabsAlign,
  searchHidden,
  tabs,
  search,
  actions
}: {
  tabsAlign: 'center' | 'start'
  searchHidden: boolean
  tabs: ReactNode
  search: ReactNode
  actions: ReactNode
}) {
  if (!tabs && searchHidden) {
    return null
  }

  return (
    <div
      className={cn(
        'grid items-center gap-3 px-3 pb-2 pt-[calc(var(--titlebar-height)+0.5rem)]',
        tabsAlign === 'start'
          ? 'grid-cols-[minmax(0,1fr)_auto_auto] px-6 pt-[calc(var(--titlebar-height)+1.5rem)]'
          : 'grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]'
      )}
    >
      <div
        className={cn(
          'flex min-w-0 items-center justify-start',
          tabsAlign === 'start' ? 'col-start-2 row-start-1 justify-end' : '',
          searchHidden && tabsAlign === 'start' && 'hidden'
        )}
      >
        {search}
      </div>
      {tabs ? (
        <div
          className={cn(
            'flex min-w-0 items-center',
            tabsAlign === 'start' ? 'col-start-1 row-start-1 justify-start' : 'justify-center'
          )}
          data-tour="page-tabs"
        >
          {tabs}
        </div>
      ) : (
        <span />
      )}
      <div className={cn('flex min-w-0 items-center justify-end', tabsAlign === 'start' && 'col-start-3 row-start-1')}>
        {actions}
      </div>
    </div>
  )
}
