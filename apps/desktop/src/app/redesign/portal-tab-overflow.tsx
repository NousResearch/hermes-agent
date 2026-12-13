import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type ReactNode, useEffect, useMemo, useRef, useState } from 'react'

import { showTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { toggleLayoutEditMode } from '@/components/pane-shell/edit-mode'
import { findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
import {
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  closeTabPane,
  moveTreePane,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { ActionsContextMenu, ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { cn } from '@/lib/utils'
import { $rightRailActiveTabId, setFileBrowserOpen } from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $dockedVisiblePreviewTabs, browserTabFor, newBrowserTab, openBrowserTab } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { focusedReviewOrigin, openReview } from '@/store/review'

import { $widthClass } from './breakpoints'
import {
  $developerToolShown,
  prepareDeveloperToolPanel,
  toggleDeveloperToolPanel
} from './developer-tool-panel'
export interface OverflowTabEntry {
  active: boolean
  closeable: boolean
  icon?: React.ReactNode
  id: string
  label: string
  onClose?: () => void
  onSelect: () => void
}

interface PortalTabOverflowChipProps {
  /** Chat tabs show a search field + Close all footer (Figma F1/G1); side panel tabs omit search (M3). */
  searchable?: boolean
  tabs: readonly OverflowTabEntry[]
  hiddenCount: number
  onCloseAll?: () => void
}

/** `+N ▾` overflow trigger and popover list matching Figma F1 / G1 / M3. */
export function PortalTabOverflowChip({
  hiddenCount,
  onCloseAll,
  searchable = false,
  tabs
}: PortalTabOverflowChipProps) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [highlight, setHighlight] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()

    return q ? tabs.filter(tab => tab.label.toLowerCase().includes(q)) : tabs
  }, [query, tabs])

  useEffect(() => {
    if (!open) {
      setQuery('')
      setHighlight(0)

      return
    }

    if (searchable) {
      window.setTimeout(() => inputRef.current?.focus(), 0)
    }
  }, [open, searchable])

  useEffect(() => {
    setHighlight(prev => (filtered.length === 0 ? 0 : Math.min(prev, filtered.length - 1)))
  }, [filtered.length])

  if (hiddenCount <= 0) {
    return null
  }

  const pick = (entry: OverflowTabEntry) => {
    entry.onSelect()
    setOpen(false)
  }

  return (
    <DropdownMenu onOpenChange={setOpen} open={open}>
      <DropdownMenuTrigger asChild>
        <button
          aria-expanded={open}
          aria-label={`${hiddenCount} more tabs`}
          className="portal-tab-overflow-chip [-webkit-app-region:no-drag]"
          data-open={open || undefined}
          data-slot="portal-tab-overflow-chip"
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          <span>+{hiddenCount}</span>
          <Codicon name="chevron-down" size="0.6875rem" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="portal-tab-overflow-menu"
        onKeyDown={event => {
          if (event.key === 'ArrowDown') {
            event.preventDefault()
            setHighlight(prev => (filtered.length ? (prev + 1) % filtered.length : 0))
          } else if (event.key === 'ArrowUp') {
            event.preventDefault()
            setHighlight(prev => (filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0))
          } else if (event.key === 'Enter' && filtered[highlight]) {
            event.preventDefault()
            pick(filtered[highlight])
          } else if (event.key === 'Escape') {
            setOpen(false)
          }
        }}
        sideOffset={6}
      >
        {searchable && (
          <div className="portal-tab-overflow-search">
            <Codicon name="search" size="0.75rem" />
            <input
              aria-label={`Search ${tabs.length} tabs`}
              onChange={event => setQuery(event.target.value)}
              onKeyDown={event => event.stopPropagation()}
              placeholder={`Search ${tabs.length} tabs`}
              ref={inputRef}
              type="text"
              value={query}
            />
          </div>
        )}
        <div className="portal-tab-overflow-list" role="listbox">
          {filtered.map((entry, idx) => (
            <div
              aria-selected={entry.active}
              className="portal-tab-overflow-row"
              data-active={entry.active || undefined}
              data-highlighted={idx === highlight || undefined}
              key={entry.id}
              onClick={() => pick(entry)}
              onMouseEnter={() => setHighlight(idx)}
              role="option"
            >
              {searchable ? (
                <span className="portal-tab-overflow-dot" data-current={entry.active || undefined} />
              ) : (
                entry.icon && <span className="portal-tab-overflow-icon">{entry.icon}</span>
              )}
              <span className="portal-tab-overflow-name">{entry.label}</span>
              <span className="portal-tab-overflow-actions">
                <span aria-hidden className="portal-tab-overflow-enter">
                  ↵
                </span>
                {entry.closeable && entry.onClose && (
                  <button
                    aria-label={`Close ${entry.label}`}
                    className="portal-tab-overflow-close"
                    onClick={event => {
                      event.stopPropagation()
                      entry.onClose?.()
                    }}
                    type="button"
                  >
                    <Codicon name="close" size="0.6875rem" />
                  </button>
                )}
              </span>
            </div>
          ))}
        </div>
        {searchable && onCloseAll && (
          <>
            <div className="portal-tab-overflow-divider" />
            <button
              className="portal-tab-overflow-close-all"
              onClick={() => {
                onCloseAll()
                setOpen(false)
              }}
              type="button"
            >
              Close all
            </button>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Show a Browser in the side panel and reveal its pane: a NEW tab when
 *  `fresh` (the panel's "+" asks for another page, the way a browser's does),
 *  else the Browser you had. */
function showBrowserInPanel(fresh: boolean) {
  if (fresh) {
    newBrowserTab()
  } else {
    openBrowserTab()
  }

  const latest = browserTabFor($dockedVisiblePreviewTabs.get(), $rightRailActiveTabId.get())

  if (latest) {
    const paneId = `${PREVIEW_TILE_PREFIX}:${latest.id}`
    prepareDeveloperToolPanel(paneId)
    revealTreePane(paneId)
  }
}

/** Simple mode's `+` in the side panel tab row: Simple has no developer tools to
 *  pick from, so it is the Browser's new tab straight away. `floating` is the
 *  same `+` over a panel whose strip is hidden, drawn like Simple's other
 *  floating corner control (the chat column's side panel toggle). */
export function PortalPanelNewTabButton({ floating = false }: { floating?: boolean }) {
  const { t } = useI18n()

  if (floating) {
    return (
      <Tip label={t.zones.newTab} placement="toolbar">
        <button
          aria-label={t.zones.newTab}
          className="portal-simple-panel-toggle"
          data-slot="portal-panel-new-tab"
          onClick={() => showBrowserInPanel(true)}
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          <Codicon name="add" size="0.875rem" />
        </button>
      </Tip>
    )
  }

  return (
    <Tip label={t.zones.newTab} placement="toolbar">
      <Button
        aria-label={t.zones.newTab}
        className="portal-panel-add-tool [-webkit-app-region:no-drag]"
        data-slot="portal-panel-new-tab"
        onClick={() => showBrowserInPanel(true)}
        onPointerDown={event => event.stopPropagation()}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <Codicon name="add" size="0.8125rem" />
      </Button>
    </Tip>
  )
}

// The checkmark records an open tab, even behind a sibling or on a minimized rail.
const tabOpen = (tree: LayoutNode | null, dismissed: ReadonlySet<string>, hidden: ReadonlySet<string>, id: string) =>
  Boolean(tree && !dismissed.has(id) && !hidden.has(id) && findGroupOfPane(tree, id))

const tabState = [$layoutTree, $dismissedPanes, $hiddenTreePanes] as const
const toolTabOpen = (id: string) =>
  computed([...tabState], (tree, dismissed, hidden) => tabOpen(tree, dismissed, hidden, id))
const $filesOpen = toolTabOpen('files')
const $reviewOpen = toolTabOpen('review')
const $terminalOpen = toolTabOpen('terminal')
const $browserOpen = computed([...tabState, $dockedVisiblePreviewTabs], (tree, dismissed, hidden, tabs) =>
  tabs.some(tab => tab.target.kind === 'url' && tabOpen(tree, dismissed, hidden, `${PREVIEW_TILE_PREFIX}:${tab.id}`))
)

/** Engineer-mode `+` button at the far right of the side panel tab row (Figma J4: "Open in this panel").
 *  `shownPanes` are the panel's tabs: whether one is a Browser decides what "Browser" means here. */
export function PortalPanelAddToolMenu({ groupId, shownPanes }: { groupId: string; shownPanes: readonly string[] }) {
  const { t } = useI18n()
  const filesOpen = useStore($filesOpen)
  const reviewOpen = useStore($reviewOpen)
  const terminalOpen = useStore($terminalOpen)
  const previewTabs = useStore($dockedVisiblePreviewTabs)
  const browserOpen = useStore($browserOpen)
  const browserPanes = new Set(
    previewTabs.filter(tab => tab.target.kind === 'url').map(tab => `${PREVIEW_TILE_PREFIX}:${tab.id}`)
  )
  const panelHasBrowser = shownPanes.some(id => browserPanes.has(id))

  const openHere = (paneId: string, openFn: () => void) => {
    if ($dismissedPanes.get().has(paneId)) {
      moveTreePane(paneId, { groupId, pos: 'center' })
    }

    openFn()
  }

  const showTool = (paneId: string, open: boolean, openFn: () => void) => {
    if (!open) {
      openHere(paneId, openFn)
      prepareDeveloperToolPanel(paneId)
    }

    revealTreePane(paneId)
  }

  const tools = [
    {
      icon: 'files',
      id: 'files',
      label: t.sidebar.files,
      open: filesOpen,
      onSelect: () => showTool('files', filesOpen, () => setFileBrowserOpen(true))
    },
    {
      icon: 'globe',
      id: 'browser',
      label: 'Browser',
      open: browserOpen,
      // With a Browser already a tab in this panel, in front or behind
      // Overview, this is the panel's way to a SECOND page (fronting the one
      // you have is its tab's job); else it brings the Browser back.
      onSelect: () => showBrowserInPanel(panelHasBrowser)
    },
    {
      icon: 'terminal',
      id: 'terminal',
      label: t.sidebar.terminal,
      open: terminalOpen,
      onSelect: () => openHere('terminal', showTerminalPane)
    },
    {
      icon: 'git-compare',
      id: 'review',
      label: t.sidebar.review,
      open: reviewOpen,
      onSelect: () =>
        showTool('review', reviewOpen, () => {
          const origin = focusedReviewOrigin()

          openReview(origin.cwd, origin.target)
        })
    }
  ]

  return (
    <DropdownMenu>
      <Tip label="Open in this panel" placement="toolbar">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label="Open in this panel"
            className={cn('portal-panel-add-tool [-webkit-app-region:no-drag]', PANEL_TOOL_HIT_TARGET)}
            data-slot="portal-panel-add-tool"
            onPointerDown={event => event.stopPropagation()}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name="add" size="0.8125rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="portal-panel-add-menu" sideOffset={6}>
        <DropdownMenuLabel className="normal-case tracking-normal">Open in this panel</DropdownMenuLabel>
        {tools.map(tool => (
          <DropdownMenuItem key={tool.id} onSelect={tool.onSelect}>
            <Codicon name={tool.icon} size="0.875rem" />
            <span className="flex-1">{tool.label}</span>
            {tool.open && <Codicon className="text-(--portal-text-brand)" name="check" size="0.8125rem" />}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** The ⋮ More menu's rows — ONE items function shared by BOTH entry points (the
 *  ⋮ dropdown and the right-click that opens the same rows at the cursor), so the
 *  two cannot drift apart. The Hide/Show row carries the LIVE ⌘\ binding and the
 *  Layout editor row its own (⌘⇧\ or whatever the user remapped them to) — the
 *  same contract as the zone menu's tab-strip row. */
export function usePortalPanelMoreItems(shownPanes: readonly string[]): (kit: MenuKit) => ReactNode {
  const { t } = useI18n()
  const compact = useStore($widthClass) === 'compact'
  const panelShown = useStore($developerToolShown)
  const closeable = shownPanes.filter(id => id !== OVERVIEW_PANE_ID)
  const hideHint = useKeybindHint('view.toggleRightSidebar')
  const editHint = useKeybindHint('layout.editMode')

  return (kit: MenuKit) => (
    <>
      {renderActionItem(kit, {
        hint: hideHint ?? undefined,
        icon: panelShown ? 'layout-sidebar-right-off' : 'layout-sidebar-right',
        label: panelShown ? t.titlebar.hideRightSidebar : t.titlebar.showRightSidebar,
        onSelect: () => toggleDeveloperToolPanel()
      })}
      {closeable.length > 0 &&
        renderActionItem(kit, {
          icon: 'close-all',
          label: 'Close tool tabs',
          onSelect: () => closeable.forEach(id => closeTabPane(id))
        })}
      {!compact && (
        <>
          <kit.Separator />
          {renderActionItem(kit, {
            hint: editHint ?? undefined,
            icon: 'layout',
            label: t.titlebar.layoutEditor,
            onSelect: () => toggleLayoutEditMode()
          })}
        </>
      )}
    </>
  )
}

/** The icon-xs `+` / ⋮ buttons are 24px islands in a 28px row: the after-pseudo
 *  widens each one's hit area 4px past the glyph on every side — part of the
 *  button for hit testing, no layout shift, nothing painted. */
const PANEL_TOOL_HIT_TARGET = "relative after:absolute after:-inset-1 after:content-['']"

/** Engineer-mode `⋮` More menu right next to `+` in the side panel tab row (Figma 2366:20758). */
export function PortalPanelMoreMenu({ shownPanes }: { shownPanes: readonly string[] }) {
  const items = usePortalPanelMoreItems(shownPanes)

  return (
    <ActionsMenu ariaLabel="More panel actions" contentClassName="portal-panel-add-menu" items={items}>
      <Button
        aria-label="More panel actions"
        className={cn('portal-panel-more-tool [-webkit-app-region:no-drag]', PANEL_TOOL_HIT_TARGET)}
        data-slot="portal-panel-more-tool"
        onPointerDown={event => event.stopPropagation()}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <Codicon name="ellipsis" size="0.8125rem" />
      </Button>
    </ActionsMenu>
  )
}

/** The same rows at the cursor: right-click the side panel's tool cluster (the
 *  `+` / ⋮ end of its tab row) opens the ⋮ menu's exact content where the pointer
 *  is. It sits inside the strip's own zone menu, and Radix stands the outer
 *  trigger down once this inner one claims the press (defaultPrevented), so only
 *  one menu ever opens. */
export function PortalPanelMoreContextMenu({
  children,
  shownPanes
}: {
  children: ReactNode
  shownPanes: readonly string[]
}) {
  const items = usePortalPanelMoreItems(shownPanes)

  return (
    <ActionsContextMenu ariaLabel="More panel actions" contentClassName="w-max min-w-40" items={items}>
      {children}
    </ActionsContextMenu>
  )
}
