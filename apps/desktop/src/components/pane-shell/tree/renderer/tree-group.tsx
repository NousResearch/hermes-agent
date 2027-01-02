/**
 * Group node renderer — a ZONE: header strip (tabs when stacked, minimize
 * chevron) + the active pane's content, resolved from the contribution
 * registry (`area: 'panes'`). Empty zones exist only in editor-authored
 * trees (drop targets until the first structural op prunes them).
 *
 * Dragging is FancyZones-style (drag-session.ts): the layout stays fixed and
 * every zone lights up as a whole-region drop target. Right-click opens the
 * contextual zone menu (tab close verbs + header/minimize toggles).
 */

import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
  useEffect,
  useRef,
  useState
} from 'react'

import { ShellMenuItems } from '@/app/context-menu/shell-menu-items'
import { $widthClass } from '@/app/redesign/breakpoints'
import { PORTAL_CHAT_BAR_HEIGHT, TITLEBAR_DRAG_HANDLE_WIDTH } from '@/app/shell/titlebar'
import { ActionsContextMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Codicon } from '@/components/ui/codicon'
import { DecodeText } from '@/components/ui/decode-text'
import { DROP_SHEET_BLUR_CLASS, DROP_SHEET_CLASS } from '@/components/ui/drop-affordance'
import {
  PANE_TAB_STRIP_LINE_LEFT,
  PANE_TAB_STRIP_LINE_RIGHT,
  PaneStripGlyph,
  PaneTab,
  paneTabCloseItems,
  PaneTabLabel,
  PaneTabStrip
} from '@/components/ui/pane-tab'
import { usePaneTabKeyboard } from '@/components/ui/pane-tab-keyboard'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { contributionById } from '@/contrib/registry'
import { useI18n } from '@/i18n'
import { useKeybindHint } from '@/lib/keybinds/use-keybind-hint'
import { isBrowserOwnedTouch } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'
import { enterPane } from '@/store/fronted-chat'
import { closeAllOpenSessionTiles, setZoneParkedTiles } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { $layoutEditMode, $layoutEditRevealsHidden } from '../../edit-mode'
import { useWindowControlsOverlap, windowControlsDragOverlap } from '../../geometry'
import { emptyPaneLifecycleState, reconcilePaneLifecycle } from '../../pane-lifecycle'
import {
  hiddenPaneProps,
  PaneGroupContext,
  PaneLifecycleContext,
  PaneVisibleContext,
  usePaneVisible
} from '../../pane-visibility'
import {
  $workspaceMode,
  $workspaceOwnerKey,
  rememberActivePane,
  workspaceScopeKey
} from '../../workspace-scope'
import type { DropPosition, GroupNode } from '../model'
import {
  $dropHint,
  $hiddenTreePanes,
  $narrowViewport,
  $newSessionTabAction,
  $panesWithCloser,
  $treeDragging,
  $treePaneEpochs,
  activateTreePane,
  closeAllTreeTabs,
  closeOtherTreeTabs,
  closeTabPane,
  closeTreeTabsToRight,
  collapseTreePane,
  hideOnlyZoneTabs,
  hostsSessionDropTarget,
  isCollapsePane,
  isLastShownInGroup,
  isSessionStripPane,
  NEW_SESSION_DRAG,
  noteActiveTreeGroup,
  reloadTreePane,
  restoreTreePane,
  SESSION_TILE_DRAG,
  setStripTabHidden,
  setTreeGroupMinimized,
  setTreeGroupTabStrip,
  treeTabCloseTargets
} from '../store'
import { $tabSelection, clearTabSelection } from '../tab-selection'

import { CompactTabPicker } from './compact-tab-picker'
import { movingPanes, startPaneDrag, zoneAcceptsDrop } from './drag-session'
import { KeepAlivePaneSlot, useStablePaneHosts } from './keep-alive-panes'
import { PaneBody } from './pane-body'
import { usePanelTitlebar } from './panel-titlebar'
import { StripTab } from './strip-tab'
import { useStripTabHandlers } from './strip-tab-handlers'
import { resolveDisplayedGroupPanes, tabStripPinnedForZone } from './strip-visibility'
import { useActiveTabVisible } from './tab-strip-scroll'
import { dragFoldOf, paneChrome, type TrackContext } from './track-model'
import { useZoneFrameAttrs, useZoneFrameStyle } from './zone-frame'
import { useZoneHeaderLayout } from './zone-header-layout'
import { useZoneHeader } from './zone-header-provider'

/** Right-click zone menu: the tab verbs (close this / others / to the right /
 *  all) plus the strip's own chrome toggles. Same items and icons as a session
 *  tab's menu, so every tab in a strip answers a right-click the same way —
 *  a pane with no domain menu of its own (the file tree, a terminal, the main
 *  tab on a fresh draft) falls through to this one. */
function ZoneMenu({
  allowOpen,
  children,
  closable,
  gapMenu,
  includeAppActions = false,
  minimizable = true,
  minimizeLabel,
  minimized,
  nodeId,
  onMinimize,
  onStripGap,
  stripPinned = false,
  stripVisible,
  tabMenuPrefix,
  stripless = false,
  targetPane
}: {
  allowOpen?: () => boolean
  children: ReactNode
  includeAppActions?: boolean
  /** The pane the menu closes (the right-clicked chip / the active pane);
   *  undefined = not closable (the main zone). */
  closable?: () => string | undefined
  /** False for the zone hosting the uncloseable workspace — collapsing the
   *  MAIN pane strands the app behind a strip. */
  minimizable?: boolean
  minimizeLabel?: string
  minimized?: boolean
  nodeId: string
  /** What Minimize does: fold the zone the way a full divider drag does when it folds on one,
   *  else collapse it to its restore rail. */
  onMinimize: () => void
  /** The right-click landed on the strip's empty space, not on a tab: the menu
   *  is the zone's own, so no tab's verbs (its domain rows, Reload, Close,
   *  Close others / to the right) ride along. */
  onStripGap?: () => boolean
  /** The shell's own rows for an empty-area right-click (the redesign's side
   *  panel serves its ⋮ menu here). When set, a gap press opens exactly these
   *  rows — the header outside the strip opens them too (see TreeGroup). */
  gapMenu?: (kit: MenuKit) => ReactNode
  /** The strip is this zone's last handle and always shows, so there is no Hide row to offer. */
  stripPinned?: boolean
  /** Whether the strip is on screen — the Hide/Show row toggles against what
   *  the user can see, not against the stored mode (a zone on auto has none). */
  stripVisible?: boolean
  /** Domain verbs for the right-clicked pane, resolved when the menu opens. */
  tabMenuPrefix?: (kit: MenuKit) => ReactNode
  /** A surface with no tab strip to act on: drop the strip toggle and the close verbs that would be
   *  dead (disabled) rows, keeping the ones that still close something. */
  stripless?: boolean
  /** The right-clicked chip (else the active pane) — what the close-others /
   *  to-the-right / all verbs measure from. Called when the menu RENDERS, not
   *  on every zone re-render: resolving the siblings reads the layout tree,
   *  and subscribing every zone to it made a sash drag re-render every
   *  mounted pane. */
  targetPane: () => string
}) {
  const { t } = useI18n()
  // Hiding the strip takes this menu with it, so the row that hides it is the
  // last place to say how to get it back — the status bar's hide row does the
  // same for the same reason.
  const toggleHint = useKeybindHint('view.toggleTabStrip')
  const stripRow = !stripless && !stripPinned

  // Resolved at render: the menu mounts on open, after the right-click set
  // menuPane — so an uncloseable target hides Close instead of offering a
  // dead action, and the counts describe the chip actually clicked.
  // What the menu holds for the press that opened it, read at open time (the
  // same no-subscription contract as `targetPane`).
  const plan = () => {
    const gap = onStripGap?.() ?? false
    const paneId = gap ? undefined : closable?.()
    const targetId = targetPane()
    const tabCounts = treeTabCloseTargets(targetId)
    const counts = gap ? { ...tabCounts, others: 0, right: 0 } : tabCounts
    const closeRows = !((stripless || gap) && paneId === undefined && !counts.all && !counts.others && !counts.right)
    // The zone's last visible tab gets no Hide row: the setter refuses it.
    const hideOnly = hideOnlyZoneTabs(nodeId).filter(tab => tab.hidden || !isLastShownInGroup(tab.id))

    return { closeRows, counts, gap, hideOnly, paneId, targetId }
  }

  // A press with nothing to offer (the gap of a strip whose only tab is
  // pinned, in a zone that cannot minimize) opens no menu: it used to open an
  // empty one. Every row below except these is the targeted tab's, so a tab
  // press always has some.
  const hasRows = () => {
    const { closeRows, gap, hideOnly } = plan()

    return !gap || Boolean(gapMenu) || closeRows || hideOnly.length > 0 || stripRow || minimizable || includeAppActions
  }

  const items = (kit: MenuKit) => {
    const { closeRows, counts, gap, hideOnly, paneId, targetId } = plan()

    // The shell's own menu owns the empty header: exactly its rows, nothing else.
    if (gap && gapMenu) {
      return <>{gapMenu(kit)}</>
    }

    const prefix = gap ? null : tabMenuPrefix?.(kit)

    return (
      <>
        {prefix}
        {prefix ? <kit.Separator /> : null}
        {!gap &&
          renderActionItem(kit, {
            icon: 'refresh',
            label: t.zones.reload,
            onSelect: () => reloadTreePane(targetId)
          })}
        {(() => {
          if (!closeRows) {
            return null
          }

          return (
            <>
              {!gap && <kit.Separator />}
              {paneTabCloseItems(kit, {
                counts,
                hideDisabled: stripless || gap,
                onClose: paneId !== undefined ? () => closeTabPane(paneId) : undefined,
                onCloseAll: () => {
                  // Persist-close session tiles first so Bot Mode cannot
                  // rehydrate them from the shared tile bucket (#94137).
                  closeAllOpenSessionTiles(targetId)
                  closeAllTreeTabs(targetId)
                },
                onCloseOthers: () => closeOtherTreeTabs(targetId),
                onCloseToRight: () => closeTreeTabsToRight(targetId)
              })}
            </>
          )
        })()}
        {(() => {
          // Show/hide rows for the zone's hide-only chrome tabs (sessions /
          // Bots) — their Close replacement. Resolved when the menu OPENS,
          // same no-subscription contract as the close-verb counts above.
          if (hideOnly.length === 0) {
            return null
          }

          return (
            <>
              <kit.Separator />
              {hideOnly.map(tab =>
                renderActionItem(kit, {
                  icon: tab.hidden ? 'eye' : 'eye-closed',
                  key: `strip-tab-${tab.id}`,
                  label: tab.hidden ? t.zones.showStripTab(tab.title) : t.zones.hideStripTab(tab.title),
                  onSelect: () => setStripTabHidden(tab.id, !tab.hidden)
                })
              )}
            </>
          )
        })()}
        {(stripRow || (minimizable && !stripless)) && <kit.Separator />}
        {stripRow &&
          renderActionItem(kit, {
            icon: stripVisible ? 'eye-closed' : 'eye',
            key: 'zone-tabstrip',
            label: (
              <>
                {/* The hint's `ml-auto` makes the label the row's flexible part,
                    so without this it breaks mid-phrase before the menu widens. */}
                <span className="whitespace-nowrap">{stripVisible ? t.zones.hideTabStrip : t.zones.showTabStrip}</span>
                {toggleHint && (
                  <span className="ml-auto shrink-0 pl-2 whitespace-nowrap text-(--ui-text-quaternary)">
                    {toggleHint}
                  </span>
                )}
              </>
            ),
            onSelect: () => setTreeGroupTabStrip(nodeId, stripVisible ? 'never' : 'always')
          })}
        {minimizable &&
          renderActionItem(kit, {
            // Same action-direction contract as the strip button below: the
            // icon points where the zone will GO (restore opens upward).
            icon: minimized ? 'chevron-up' : 'chevron-down',
            label: minimized ? t.zones.restore : (minimizeLabel ?? t.zones.minimize),
            onSelect: () => (minimized ? setTreeGroupMinimized(nodeId, false) : onMinimize())
          })}
        {includeAppActions && (
          <>
            <kit.Separator />
            <ShellMenuItems kit={kit} primaryOnly />
          </>
        )}
      </>
    )
  }

  // `w-40` clips the spelled-out chord (`Ctrl+Alt+T`) under the menu's
  // overflow-x-hidden. Size to the row; `min-w-40` keeps the short rows.
  return (
    <ActionsContextMenu
      allowOpen={() => (allowOpen?.() ?? true) && hasRows()}
      contentClassName="w-max min-w-40"
      items={items}
    >
      {children}
    </ActionsContextMenu>
  )
}

type ZoneMenuProps = ComponentProps<typeof ZoneMenu>

interface ZoneBodyMenuProps extends Omit<ZoneMenuProps, 'allowOpen' | 'includeAppActions'> {
  label: string
}

/** The body's zone menu, app actions included. A touch hold on message text,
 *  an editable, a link or media keeps the browser's selection/paste callout;
 *  the hold opens this menu only on plain pane chrome. */
function ZoneBodyMenu({ children, label, ...menu }: ZoneBodyMenuProps) {
  // Whether the touch now down landed on browser-owned body content.
  const touchOwnedByBrowser = useRef(false)

  return (
    <ZoneMenu {...menu} allowOpen={() => !touchOwnedByBrowser.current} includeAppActions>
      <div
        aria-label={label}
        data-zone-body={menu.nodeId}
        onPointerCancel={() => void (touchOwnedByBrowser.current = false)}
        onPointerDown={event => void (touchOwnedByBrowser.current = isBrowserOwnedTouch(event.nativeEvent))}
        onPointerUp={() => void (touchOwnedByBrowser.current = false)}
        style={{ display: 'contents' }}
      >
        {children}
      </div>
    </ZoneMenu>
  )
}

interface EditVeilProps extends Omit<ZoneMenuProps, 'children'> {
  label: string
  onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => void
  /** Where the zone's header ends. */
  top: number
}

/** The edit-mode drag veil over a zone's body, carrying the zone menu. */
function EditVeil({ label, onPointerDown, top, ...menu }: EditVeilProps) {
  return (
    <ZoneMenu {...menu}>
      <div
        // z-50: pane CONTENT may carry its own stacked chrome (the
        // terminal rail is z-40) — the edit veil must cover all of it.
        // The scrim mixes the accent over the CHROME BG (not transparent)
        // so it properly dims content in dark themes instead of leaving a
        // barely-tinted wash; the light blur reads as "edit mode" the same
        // way the zone editor's backdrop does.
        className="absolute inset-x-0 bottom-0 z-50 flex cursor-grab items-center justify-center outline-1 -outline-offset-2 outline-dashed backdrop-blur-[2px]"
        onPointerDown={onPointerDown}
        style={{
          top,
          background:
            'color-mix(in srgb, var(--ui-accent) 6%, color-mix(in srgb, var(--ui-bg-chrome) 55%, transparent))',
          outlineColor: 'color-mix(in srgb, var(--ui-accent) 55%, transparent)'
        }}
      >
        <span className="flex max-w-[calc(100%-1rem)] items-center gap-1.5 rounded-md border border-(--ui-stroke-secondary) bg-popover px-2 py-1 text-[0.64rem] font-semibold uppercase tracking-[0.16em] text-(--ui-text-secondary)">
          <Codicon className="shrink-0" name="gripper" size="0.8125rem" />
          <span className="min-w-0 truncate">{label}</span>
        </span>
      </div>
    </ZoneMenu>
  )
}

type CompactTabPickerProps = ComponentProps<typeof CompactTabPicker>

interface CompactZoneTabsProps extends Pick<CompactTabPickerProps, 'activeId' | 'newTab' | 'portal' | 'tabActions' | 'tabs'> {
  belowControls: boolean
  /** The active tab takes Close (see TreeGroup's `closeableTab`). */
  closeable: boolean
  node: GroupNode
}

/** A narrow touch zone's tab row: the picker in place of the scrolling strip.
 *  Picking a tab is a strip tap, so a minimized zone restores first. */
function CompactZoneTabs({ activeId, belowControls, closeable, newTab, node, portal, tabActions, tabs }: CompactZoneTabsProps) {
  // Portal keeps this picker through medium (narrow until wide); only compact takes the concise count.
  const concise = useStore($widthClass) === 'compact' && portal

  return (
    <div
      className={cn('flex min-w-0 flex-1', belowControls && 'absolute inset-x-0 bottom-0')}
      data-zone-tabstrip={node.id}
      onPointerDownCapture={() => noteActiveTreeGroup(node.id)}
    >
      <CompactTabPicker
        activeId={activeId}
        newTab={node.minimized ? null : newTab}
        onClose={closeable ? () => closeTabPane(activeId) : undefined}
        onSelect={paneId => {
          clearTabSelection()

          if (node.minimized) {
            restoreTreePane(paneId)
          }

          activateTreePane(node.id, paneId)
          enterPane(node.id, paneId)
        }}
        portal={concise}
        tabActions={tabActions}
        tabs={tabs}
      />
    </div>
  )
}

interface CollapsedZoneRailProps {
  activeId: string
  children: ReactNode
  menu: Omit<ComponentProps<typeof ZoneMenu>, 'children'>
  railSide: 'left' | 'right'
}

function CollapsedZoneRail({ activeId, children, menu, railSide }: CollapsedZoneRailProps) {
  const { t } = useI18n()

  return (
    <ZoneMenu {...menu}>
      <div
        className={cn(
          'flex h-full min-h-7 w-7 min-w-7 shrink-0 cursor-pointer select-none flex-col items-stretch bg-(--ui-sidebar-surface-background)',
          // Strip line faces the content the zone collapsed away from.
          railSide === 'right' ? PANE_TAB_STRIP_LINE_LEFT : PANE_TAB_STRIP_LINE_RIGHT
        )}
        onClick={() => restoreTreePane(activeId)}
        title={t.zones.restore}
      >
        <div
          aria-orientation="vertical"
          className="flex min-h-0 flex-col overflow-y-auto [-ms-overflow-style:none] [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          role="tablist"
        >
          {children}
        </div>
      </div>
    </ZoneMenu>
  )
}

function computeTopHeaderHeight(opts: {
  headerVisible: boolean
  portal: boolean
  tabStripHeight: number
  tabsBelowControls: boolean
  titlebarHeight: number
}): number {
  if (opts.portal) {
    return opts.headerVisible ? PORTAL_CHAT_BAR_HEIGHT : 0
  }

  return opts.titlebarHeight + (opts.tabsBelowControls && opts.headerVisible ? opts.tabStripHeight : 0)
}

/** The top zone header's height: the redesign's chat-bar token (rem, so it scales with the root
 *  font like the caption cluster it hosts), classic's px band. */
function topHeaderHeightCss(portal: boolean, topHeaderHeight: number): number | string {
  return portal ? 'var(--portal-chat-bar-height)' : topHeaderHeight
}

/** The redesign's zone header is its window-drag band; classic's band is only
 *  the tab strip plus the trailing handle, so its header must not claim a
 *  region. styles.css carves the controls of a marked header out. */
function portalDragRegion(portal: boolean) {
  return portal ? ({ 'data-window-drag': '' } as const) : undefined
}

/** The shell's rows on the header's EMPTY areas — the pixels the strip's zone menu does not
 *  claim: the header's padding and spacers. Right-clicks DO arrive on a window-drag band on macOS
 *  (verified with real input on the live app: the contextmenu fires while the left-button drag
 *  stays native), so the band keeps `[-webkit-app-region:drag]` and window dragging is untouched.
 *  The strip's zone menu sits INSIDE this trigger and claims tab and gap presses first, so the
 *  two never race; where the shell supplies no gap menu this is a pass-through. */
function HeaderContextMenu({
  children,
  gapMenu
}: {
  children: ReactNode
  gapMenu?: (kit: MenuKit) => ReactNode
}) {
  if (!gapMenu) {
    return <>{children}</>
  }

  return (
    <ActionsContextMenu contentClassName="w-max min-w-40" items={kit => gapMenu(kit)}>
      {children}
    </ActionsContextMenu>
  )
}

function shouldRenderPanelHeader(opts: {
  headerVisible: boolean
  portal: boolean
  topEdge: boolean
  verticalCollapse: boolean
}): boolean {
  return opts.headerVisible || (opts.topEdge && !opts.verticalCollapse && !opts.portal)
}

function zoneStripShown(opts: { conversationBar: boolean; minimized?: boolean; stripVisible: boolean }): boolean {
  return Boolean(opts.minimized) || opts.conversationBar || opts.stripVisible
}

function isZoneHeaderVisible(opts: {
  headerLeading: ReactNode
  isEmpty: boolean
  pageHeader: unknown
  stripShown: boolean
  verticalCollapse: boolean
}): boolean {
  return !opts.isEmpty && !opts.verticalCollapse && (opts.stripShown || Boolean(opts.pageHeader) || Boolean(opts.headerLeading))
}

function ZonePageHeader({ belowControls, render }: { belowControls: boolean; render: () => ReactNode }) {
  return (
    <div
      className={cn('flex min-w-0 flex-1 items-stretch overflow-hidden', belowControls && 'absolute inset-x-0 bottom-0 h-7')}
      data-panel-page-header=""
    >
      {/* One tab carries every page control (board switcher, pinned
          board tabs): it fills the row instead of a tab's 12rem cap. A
          full-row tab must not keep a tab's own no-drag either: in the
          redesign the header is the window's drag band, and its controls
          carve themselves out (styles.css), so the empty row still drags. */}
      <PaneTab active className="max-w-none flex-1 [-webkit-app-region:unset]">
        {render()}
      </PaneTab>
    </div>
  )
}

/** In the redesign a page has no tab strip, and some zone headers fix the strip themselves; there the
 *  zone menu's strip toggle and disabled tab verbs are dead rows. A redesign zone whose strip follows
 *  its strip mode (two docked panes) keeps them, and Classic always does. */
function zoneStripless(portal: boolean, headerStripless?: boolean, page?: boolean) {
  return portal && (Boolean(headerStripless) || Boolean(page))
}

type HeaderDragPlace = 'classic' | 'strip' | 'trailing' | null

/** Where a zone header's one window-drag target goes. Classic keeps its 48px handle outside the
 *  strip; a Portal bar shares one square between the strip and the header's outer slot. The strip
 *  owns it when it carries the bar's trailing tools (a side panel's `+`/⋮, a split's chevron), so
 *  the square lands before those buttons instead of leaving a dead 48px hole after them; a bar whose
 *  tools close the row (the conversation bar, a page row, the compact picker) keeps it outside.
 *  Only a top-edge zone gets one, and a strip-less header takes it as its last slot. */
function zoneDragSlot(
  topEdge: boolean,
  portal: boolean,
  conversationBar: boolean,
  headerVisible: boolean,
  pageHeader: unknown,
  stripShown: boolean,
  compactTabs: boolean
): HeaderDragPlace {
  if (!topEdge) {
    return null
  }

  if (!portal) {
    return 'classic'
  }

  return conversationBar || !headerVisible || !stripShown || Boolean(pageHeader) || compactTabs ? 'trailing' : 'strip'
}

/** Classic's 48px handle, or the Portal reserve in the header's outer slot (`strip` renders nothing
 *  here: the strip owns the square). */
function TrailingDrag({
  headerVisible,
  place,
  tabsInTitlebar,
  titlebarHeight
}: {
  headerVisible: boolean
  place: HeaderDragPlace
  tabsInTitlebar: boolean
  titlebarHeight: number
}) {
  if (place === 'classic') {
    return (
      <ClassicTitlebarTrailing
        headerVisible={headerVisible}
        tabsInTitlebar={tabsInTitlebar}
        titlebarHeight={titlebarHeight}
      />
    )
  }

  return place === 'trailing' ? <HeaderDragReserve /> : null
}

function ClassicTitlebarTrailing({
  headerVisible,
  tabsInTitlebar,
  titlebarHeight
}: {
  headerVisible: boolean
  tabsInTitlebar: boolean
  titlebarHeight: number
}) {
  return (
    <>
      <div
        aria-hidden="true"
        className={cn(
          'self-start [-webkit-app-region:drag]',
          headerVisible && tabsInTitlebar ? 'shrink-0' : 'min-w-0 flex-1'
        )}
        data-window-drag-handle=""
        style={{
          height: titlebarHeight,
          width: headerVisible && tabsInTitlebar ? TITLEBAR_DRAG_HANDLE_WIDTH : undefined
        }}
      />
      <div aria-hidden="true" className="shrink-0" style={{ width: 'var(--panel-titlebar-right, 0px)' }} />
    </>
  )
}

/** The Portal window's drag square (the 48px Classic handle keeps outside its scrolling tabs,
 *  HADESK-280). CSS gives it `min-inline-size` and hides it when the header's content box is too
 *  narrow for it (right-edge WCO padding included, portal-shell.css), so a side panel or split pane
 *  never overflows. In the conversation bar it sits between the strip and the bar tools; in every
 *  other Portal zone it is a `PaneTabStrip` slot between the scroller (and its scroll buttons) and
 *  the strip's own trailing tools, so those tools stay at the header's end instead of leaving a 48px
 *  gap after them. Never inside the scroller, so an overflowing tab cannot cover it; tabs and
 *  controls keep their own `no-drag` (HADESK-1367). */
function HeaderDragReserve() {
  return (
    <div
      aria-hidden="true"
      className="portal-header-drag-handle shrink-0 self-stretch [-webkit-app-region:drag]"
      data-window-drag-handle="portal"
    />
  )
}

function orderPinnedFirst(shown: string[], pinFirstPaneId?: string): string[] {
  return pinFirstPaneId && shown.includes(pinFirstPaneId)
    ? [pinFirstPaneId, ...shown.filter(id => id !== pinFirstPaneId)]
    : shown
}

/** A strip sharing the window band is native drag chrome: its empty space must not show the pane-drag
 *  hand, while strips below the band keep grab. */
function tabStripDragStyle(tabsInTitlebar: boolean, dragging: string | null): CSSProperties {
  return {
    cursor: tabsInTitlebar ? undefined : 'grab',
    WebkitAppRegion: dragging ? 'no-drag' : undefined
  } as CSSProperties
}

interface ZoneMenuHit {
  chip?: string
  /** On the strip but on no chip (the gap between or after the tabs): the
   *  menu is the zone's, not the active tab's. */
  stripGap: boolean
}

/** What a right-click in a zone landed on. A touch/pen hold opens the menu
 *  from a pointer timer with no contextmenu, so its press resolves it too.
 *  Presses inside the zone's PORTALED menu bubble through React as well and
 *  must not retarget it (a tap on Close would close the active tab): null. */
function zoneMenuHit(target: EventTarget, zone: HTMLElement | null): ZoneMenuHit | null {
  if (!(target instanceof Element) || !zone?.contains(target)) {
    return null
  }

  const chip = target.closest('[data-tree-tab]')?.getAttribute('data-tree-tab') ?? undefined

  return { chip, stripGap: chip === undefined && Boolean(target.closest('[data-zone-tabstrip]')) }
}

function canShowNewTab(newTab: unknown, hideNewTab?: boolean): boolean {
  return Boolean(newTab) && !hideNewTab
}

function WindowControlsDragSpacer({ overlap }: { overlap: ReturnType<typeof useWindowControlsOverlap> }) {
  const drag = windowControlsDragOverlap(overlap)

  return drag ? (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute z-10 [-webkit-app-region:drag]"
      data-window-controls-drag=""
      style={{ height: drag.height, left: drag.x, top: drag.y, width: drag.width }}
    />
  ) : null
}

/** The zone's two collapse gestures. A zone that folds on a deep divider drag (the redesign's chat
 *  sidebar) minimizes to that same fold, not to a rail: hidden whole, and back from the sidebar's own
 *  toggles (its rail button, the chat bar's Show chats, ⌘B). Every other zone keeps its restore rail.
 *  `toggleCollapse` is the header chevron: it collapses/restores a tool panel (or plain-minimizes
 *  elsewhere), routed so ⌃`/the titlebar toggle stay truthful. The strip itself does not collapse: a
 *  tap on the header of a lone docked tile used to fold the zone and take the tab with it. */
function zoneCollapse(opts: {
  activeId: string
  node: GroupNode
  parentAxis?: 'column' | 'row'
  paneFor: TrackContext['paneFor']
  shown: readonly string[]
  zone: RefObject<HTMLDivElement | null>
}) {
  const { activeId, node, parentAxis, paneFor, shown, zone } = opts

  const foldOrRail = (rail: () => void) => {
    const fold = zone.current ? dragFoldOf(shown, paneFor, zone.current, parentAxis === 'row') : null

    if (fold) {
      fold.collapse()
    } else {
      rail()
    }
  }

  return {
    minimizeZone: () => foldOrRail(() => setTreeGroupMinimized(node.id, true)),
    toggleCollapse: () =>
      node.minimized ? restoreTreePane(activeId) : foldOrRail(() => collapseTreePane(activeId))
  }
}

function PageHeaderMenu({ menu, children }: {
  menu: Omit<Parameters<typeof ZoneMenu>[0], 'children'>
  children: ReactNode
}) {
  return (
    <ZoneMenu {...menu}>
      <div className="contents">{children}</div>
    </ZoneMenu>
  )
}

function CollapseButton({ minimized, minimizeLabel, toggleCollapse }: {
  minimized: boolean
  minimizeLabel: string
  toggleCollapse: () => void
}) {
  const { t } = useI18n()
  return (
    <button
      aria-label={minimized ? t.zones.restore : minimizeLabel}
      className="mx-1 grid size-5 shrink-0 place-items-center self-center [-webkit-app-region:no-drag] rounded-md text-(--ui-text-tertiary) opacity-0 transition-opacity hover:bg-(--ui-control-hover-background) hover:text-foreground focus-visible:opacity-100 group-hover/pane-header:opacity-100"
      data-slot="zone-minimize"
      onClick={toggleCollapse}
      onPointerDown={e => e.stopPropagation()}
      type="button"
    >
      <Codicon name={minimized ? 'chevron-up' : 'chevron-down'} size="0.75rem" />
    </button>
  )
}

function headerDoubleClick(enabled: boolean, toggleCollapse: () => void) {
  return (event: ReactMouseEvent<HTMLDivElement>) => {
    if (!enabled || event.defaultPrevented) {
      return
    }

    if ((event.target as HTMLElement).closest('button,[role=tab],[data-tree-tab],a,input,select,textarea')) {
      return
    }

    event.preventDefault()
    toggleCollapse()
  }
}

/** The chip under the last right-click — the pane the zone menu's Split
 *  actions carry into the new zone (header background = the active pane).
 *  Read through the ref: Radix asks the open veto inside the same
 *  right-click, before any state commits. The state write still re-renders
 *  the zone, so a right-click on another chip while the menu is open shows
 *  THAT chip's rows rather than the previous target's. */
function useZoneMenuHit(zone: RefObject<HTMLDivElement | null>) {
  const menuHitRef = useRef<ZoneMenuHit>({ stripGap: false })
  const [, setMenuHit] = useState(menuHitRef.current)
  const noteMenuHit = (target: EventTarget) => {
    const hit = zoneMenuHit(target, zone.current)

    if (hit) {
      menuHitRef.current = hit
      setMenuHit(hit)
    }
  }

  return { menuHitRef, noteMenuHit }
}

/** A parked session pane releases its transcript from the warm cache (#77311): publish which
 *  tiles are parked so use-session-state-cache stops treating them as referenced. Cleared on
 *  unmount so a zone that goes away never leaves a tile marked parked. */
function useParkedSessionTiles(
  groupId: string,
  shown: readonly string[],
  paneLifecycle: ReturnType<typeof emptyPaneLifecycleState>['entries']
) {
  const parkedSessionKey = shown
    .filter(id => id.startsWith('session-tile:') && paneLifecycle[id]?.lifecycle === 'parked')
    .map(id => id.slice('session-tile:'.length))
    .join('\n')

  useEffect(() => {
    setZoneParkedTiles(groupId, parkedSessionKey ? parkedSessionKey.split('\n') : [])

    return () => setZoneParkedTiles(groupId, [])
  }, [groupId, parkedSessionKey])
}

interface TreeGroupProps {
  node: GroupNode
  parentAxis?: 'column' | 'row'
  railSide?: 'left' | 'right'
  topEdge?: boolean
  bottomEdge?: boolean
  leftEdge?: boolean
  rightEdge?: boolean
}

/** The right-clicked chip, falling back to the active pane. The main workspace and hide-only panes are exempt. */
function closablePane(paneId: string, paneFor: TrackContext['paneFor']) {
  const chrome = paneChrome(paneFor(paneId))

  return chrome.uncloseable || chrome.hideOnly ? undefined : paneId
}

function tabPresentation(activeId: string, pageTabs: boolean, pageHeader: (() => ReactNode) | undefined, compact: boolean) {
  // The compact picker represents a selected tab. A covering page has none.
  return {
    selectedTab: pageTabs ? null : activeId,
    inlinePage: pageTabs ? undefined : pageHeader,
    picker: compact && !pageTabs
  }
}

function enterTab(node: GroupNode, paneId: string, onPageTabEnter?: (id: string) => void) {
  clearTabSelection()

  if (node.minimized) {
    restoreTreePane(paneId)
  }

  activateTreePane(node.id, paneId)
  enterPane(node.id, paneId)
  onPageTabEnter?.(paneId)
}

/** Page controls keep the full width of their own row when a strip sits above them. */
function pageControls(menu: Omit<ZoneMenuProps, 'children'>, render: (() => ReactNode) | undefined, separate: boolean) {
  return separate && render ? (
    <PageHeaderMenu menu={menu}>
      <div className="relative flex shrink-0" data-panel-header="">
        <ZonePageHeader belowControls={false} render={render} />
      </div>
    </PageHeaderMenu>
  ) : null
}

export function TreeGroup({
  node,
  parentAxis,
  railSide = 'left',
  topEdge = false,
  bottomEdge = false,
  leftEdge = false,
  rightEdge = false
}: TreeGroupProps) {
  const { t } = useI18n()
  const portal = usePortalShell()
  const parentVisible = usePaneVisible()
  const ref = useRef<HTMLDivElement>(null)
  const stripRef = useRef<HTMLDivElement>(null)
  // The scrolling tab list inside the header (the strip also holds the
  // minimize chevron, which must not scroll away).
  const tabsRef = useRef<HTMLDivElement>(null)
  // Portal parks the classic titlebar clusters and ignores measuredBelowControls; skip the
  // ResizeObserver and --panel-titlebar-* writes so sash drags never invalidate the pane subtree.
  const measuredBelowControls = usePanelTitlebar(ref, topEdge && !portal, Boolean(node.minimized))
  const { menuHitRef, noteMenuHit } = useZoneMenuHit(ref)
  const panes = useContributions('panes')
  const stableHosts = useStablePaneHosts()
  // Coarse drag flag only (set once at drag start/end). The per-frame drop
  // HINT lives in ZoneDropOverlay so a moving pointer re-renders the tiny
  // overlay, not every zone's header/body (and not the menuDirections walk).
  const dragging = useStore($treeDragging)
  const editMode = useStore($layoutEditMode)
  const revealsHidden = useStore($layoutEditRevealsHidden)
  const wcOverlap = useWindowControlsOverlap(ref, !topEdge)
  const edges = { bottom: bottomEdge, left: leftEdge, right: rightEdge, top: topEdge }
  const hiddenPanes = useStore($hiddenTreePanes)
  const narrow = useStore($narrowViewport)
  const workspaceMode = useStore($workspaceMode)
  const workspaceOwnerKey = useStore($workspaceOwnerKey)
  const newSessionTabAction = useStore($newSessionTabAction)
  const panesWithCloser = useStore($panesWithCloser)
  // Multi-tab selection (⌥/Ctrl-click, Shift-click) — null for every zone but
  // the one holding it, so this subscription is quiet during normal use.
  const tabSelection = useStore($tabSelection)
  // Reload epochs: only an explicit tab-menu Reload writes here, so this
  // subscription costs nothing on a normal render.
  const paneEpochs = useStore($treePaneEpochs)

  const paneFor = (id: string) => contributionById(panes, id)

  // Unregistered (plugin not loaded), chrome-toggled-off, and narrow-collapsed
  // panes drop out of the header; the active pane falls back to the first
  // shown one (render-side — the tree keeps `active`).
  // Edit mode (in Advanced) forces toggle-hidden panes visible so they can be
  // rearranged (mirrors tree-split's paneGone); such a pane is not remembered as the tab in front.
  const memoryKey = workspaceScopeKey(workspaceMode, workspaceOwnerKey)
  const { activeId, shown } = resolveDisplayedGroupPanes(node, { hiddenPanes, memoryKey, narrow, paneFor, revealsHidden })

  const tabKeyboardProps = usePaneTabKeyboard(shown, activeId, ref)

  const active = paneFor(activeId)
  const isEmpty = shown.length === 0
  const sidebarGroup = !node.panes.some(id => id === 'workspace' || paneChrome(paneFor(id)).placement === 'main')

  const { compactTabs, tabStripHeight, tabsBelowControls, tabsInTitlebar, titlebarHeight } = useZoneHeaderLayout({
    measuredBelowControls,
    narrow,
    shown,
    sidebarGroup,
    topEdge
  })

  const pageHeader = paneChrome(active).headerContent

  // What the strip's "+" makes. The pane you are LOOKING AT answers first (a
  // Browser tab makes another Browser, even stacked into the chat strip), then
  // the chat "+" for any zone holding session tabs, then any other tenant that
  // can mint its own kind — that last rung is what keeps the button from
  // blinking out when you click a file tab sitting beside a Browser.
  const ownNewTab = (id: string) => {
    const mint = paneChrome(paneFor(id)).newTab

    return mint ? { label: t.zones.newTab, onSelect: mint } : null
  }

  const newTab =
    ownNewTab(activeId) ??
    (shown.some(isSessionStripPane) && newSessionTabAction
      ? { label: t.zones.newSessionTab, onSelect: newSessionTabAction }
      : null) ??
    shown.map(ownNewTab).find(Boolean) ??
    null

  useEffect(() => {
    if (activeId && !hiddenPanes.has(activeId)) {
      rememberActivePane(memoryKey, activeId)
    }
  }, [activeId, hiddenPanes, memoryKey])

  // BOUNDED KEEP-ALIVE: the active pane is visible, a small per-zone LRU stays
  // hot-hidden, and older panes park (unmount). This preserves fast tab
  // round-trips without letting a long-lived zone pin every transcript it has
  // ever visited. Stateful resources can opt out of parking (the terminal keeps
  // its PTY alive while hidden). Lazy remains deliberate: restored background
  // tabs have no lifecycle entry and do not mount until first activation.
  const lifecycleRef = useRef(emptyPaneLifecycleState())

  if (!node.minimized && !isEmpty) {
    lifecycleRef.current = reconcilePaneLifecycle(lifecycleRef.current, {
      activeId,
      keepAlive: id => Boolean(paneChrome(paneFor(id)).lifecycleKeepAlive),
      paneIds: shown
    })
  }

  const paneLifecycle = lifecycleRef.current.entries
  const keptPanes = shown.filter(id => paneLifecycle[id] && paneLifecycle[id].lifecycle !== 'parked')

  useParkedSessionTiles(node.id, shown, paneLifecycle)

  // HIDE ≠ CLOSE for stateful guests: a minimized zone keeps only its
  // keep-alive panes mounted (the embedded Browser's <webview> would otherwise
  // be destroyed and rebuilt on restore — fresh document, lost automation
  // target). Every other pane parks on hide exactly as before.
  const mountedPanes = node.minimized
    ? keptPanes.filter(id => Boolean(paneChrome(paneFor(id)).lifecycleKeepAlive))
    : keptPanes

  const hostedPanes = stableHosts ? node.panes.filter(id => paneChrome(paneFor(id)).lifecycleKeepAlive) : []
  const inlinePanes = mountedPanes.filter(id => !stableHosts || !paneChrome(paneFor(id)).lifecycleKeepAlive)

  // Portal replaces chat-only tabs with conversation chrome. Other zones
  // retain the shared strip resolver and their persisted visibility choices.
  const zoneHeader = useZoneHeader(node, { active: activeId, isCollapsePane, paneFor, shown })
  const { conversationBar, conversationHeader, headerLeading, hideNewTab, pinFirstPaneId, stripTrailing, stripVisible } =
    zoneHeader
  const { onPageTabEnter } = zoneHeader
  const { selectedTab, inlinePage, picker } = tabPresentation(activeId, Boolean(onPageTabEnter), pageHeader, compactTabs)
  const orderedShown = orderPinnedFirst(shown, pinFirstPaneId)
  // empty column, so the minimized form is a narrow vertical rail instead
  // (tabs reading top-to-bottom). In a column (stacked zones) the horizontal
  // header IS the collapsed form, exactly as before.
  //
  // Every minimized row group becomes a vertical restore rail. A horizontal
  // multi-tab strip cannot fit in the collapsed 28px track.
  const verticalCollapse = Boolean(node.minimized) && parentAxis === 'row' && !isEmpty

  // A minimized group IS its header; the Engineer-mode chat bar stays even with the tab strip hidden.
  const stripShown = zoneStripShown({ conversationBar, minimized: node.minimized, stripVisible })
  const headerVisible = isZoneHeaderVisible({ headerLeading, isEmpty, pageHeader, stripShown, verticalCollapse })
  const headerDrag = zoneDragSlot(topEdge, portal, conversationBar, headerVisible, pageHeader, stripShown, compactTabs)
  const topHeaderHeight = computeTopHeaderHeight({ headerVisible, portal, tabStripHeight, tabsBelowControls, titlebarHeight })
  const showNewTab = canShowNewTab(newTab, hideNewTab)
  // left both the new tab and the button that made it out of view.
  useActiveTabVisible(tabsRef, activeId, {
    enabled: headerVisible && !compactTabs,
    last: shown[shown.length - 1] === activeId,
    tabCount: shown.length
  })

  // Zone-menu close targets read the layout tree, but this component must NOT
  // subscribe to it: `useStore($layoutTree)` here wires every zone — and
  // therefore every mounted pane and its whole transcript — to the entire
  // tree. A sash drag rewrites the tree once per frame, so dragging the
  // sidebar re-rendered all five tiles' message lists on every pointermove
  // (measured: TreeGroup 180 renders cascading into ChatView/Thread/TileChat
  // at ~4.5s each, holding the drag at ~3fps). The menu's items are resolved
  // when it OPENS, so they read the tree with `.get()` at that moment instead.
  const targetPane = () => menuHitRef.current.chip ?? activeId

  // The zone hosting the uncloseable workspace never minimizes — collapsing
  // MAIN strands the whole app behind a strip.
  const minimizable = !shown.some(id => paneChrome(paneFor(id)).uncloseable)

  // A pane whose store owns Close keeps the gesture even when the pane itself
  // is uncloseable — the workspace tab empties to a fresh draft rather than
  // leaving the tree. Hide-only chrome (sessions / Bots) opts out of every
  // close gesture: its tabs are shown/hidden (zone menu, ⌘K), never closed —
  // an accidental ✕ on standing chrome removed Bot Mode until the next launch.
  const closeableTab = (paneId: string) =>
    !paneChrome(paneFor(paneId)).hideOnly && (!paneChrome(paneFor(paneId)).uncloseable || panesWithCloser.has(paneId))

  // A pane's own live label when it has one, else its registered string.
  const tabLabel = (paneId: string) => paneChrome(paneFor(paneId)).tabTitle?.() ?? paneFor(paneId)?.title ?? paneId
  // String twin of `tabLabel` for the drag ghost / edit veil: resolved at
  // drag start, so a locale-following pane reads its LOADED-locale label.
  const tabText = (paneId: string) => paneChrome(paneFor(paneId)).tabTitleText?.() ?? paneFor(paneId)?.title ?? paneId

  const tabHandlers = useStripTabHandlers({
    activateTab: paneId => enterTab(node, paneId, onPageTabEnter),
    activeId,
    // One routing for every tab kind, the same one the zone menu's Close and ⌘W use.
    closeTab: closeTabPane,
    groupId: node.id,
    keyboardProps: tabKeyboardProps,
    paneFor,
    pinnedId: pinFirstPaneId,
    shown,
    stripRef,
    tabText
  })

  const tabState = (paneId: string) => ({
    chosen: paneId === selectedTab,
    closeable: paneId !== pinFirstPaneId && closeableTab(paneId),
    groupId: node.id,
    handlers: tabHandlers,
    label: tabLabel(paneId),
    lead: paneChrome(paneFor(paneId)).tabLead?.(),
    pane: paneFor(paneId),
    paneId,
    pinned: paneId === pinFirstPaneId,
    portal,
    tabStop: tabKeyboardProps(paneId).tabIndex === 0,
    title: tabText(paneId)
  })

  const { minimizeZone, toggleCollapse } = zoneCollapse({ activeId, node, parentAxis, paneFor, shown, zone: ref })

  // Same menu on the header strip and the edit veil — one prop bag.
  const minimizeLabel = paneChrome(active).lifecycleKeepAlive ? t.preview.hide : t.zones.minimize

  const zoneMenu = {
    closable: () => closablePane(targetPane(), paneFor),
    gapMenu: zoneHeader.gapMenu,
    minimizable,
    minimizeLabel,
    minimized: node.minimized,
    nodeId: node.id,
    onMinimize: minimizeZone,
    onStripGap: () => menuHitRef.current.stripGap,
    stripless: zoneStripless(portal, zoneHeader.stripless, paneChrome(active).headerVeto),
    stripPinned: tabStripPinnedForZone({ active: activeId, isCollapsePane, paneFor, shown }),
    stripVisible,
    tabMenuPrefix: (kit: MenuKit) => paneChrome(paneFor(targetPane())).tabMenuPrefix?.(kit),
    targetPane
  }

  return (
    <div
      className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-(--ui-editor-surface-background)"
      data-tree-group={node.id}
      {...useZoneFrameAttrs({ active, activeId, edges, headerVisible, isEmpty, minimized: Boolean(node.minimized), portal, shown })}
      // The zone menu opens from the strip, the rail, the edit veil and the
      // body. Only the strip can name a chip, so resolve the target HERE for
      // every one of them — otherwise a right-click off the strip reused the
      // PREVIOUS target, and landing on the uncloseable workspace dropped
      // Close from the menu for a pane that closes fine.
      onContextMenuCapture={e => noteMenuHit(e.target)}
      onPointerDownCapture={e => e.pointerType !== 'mouse' && noteMenuHit(e.target)}
      ref={ref}
      style={useZoneFrameStyle({ activeId, minimized: node.minimized, portal, titlebarHeight, topEdge, verticalCollapse, wcOverlap })}
    >
      <WindowControlsDragSpacer overlap={wcOverlap} />

      {/* Minimized in a ROW: a narrow vertical rail — same PaneTab shell as
          the horizontal strip, just `vertical`. Click a tab to restore +
          activate; click anywhere else on the rail to restore. */}
      {verticalCollapse && (
        <CollapsedZoneRail activeId={activeId} menu={zoneMenu} railSide={railSide}>
          {shown.map(paneId => {
            const closeable = closeableTab(paneId)

            return (
              <PaneTab
                {...tabKeyboardProps(paneId)}
                // Match the horizontal minimized strip: no tab is "active"
                // while collapsed (there's no content surface to merge into).
                aria-label={tabText(paneId)}
                aria-selected={paneId === activeId}
                data-tree-tab={paneId}
                key={paneId}
                onActivate={() => tabHandlers.onActivate(paneId)}
                onClick={event => {
                  event.stopPropagation()
                  tabHandlers.onActivate(paneId)
                }}
                onClose={closeable ? () => closeTabPane(paneId) : undefined}
                role="tab"
                side={railSide}
                vertical
              >
                <PaneTabLabel>{tabLabel(paneId)}</PaneTabLabel>
              </PaneTab>
            )
          })}
        </CollapsedZoneRail>
      )}

      {/* Keep the header INSIDE its zone: titlebar drops use the same panel
          bounds, strip refs, focus ownership and split geometry as the body. */}
      {shouldRenderPanelHeader({ headerVisible, portal, topEdge, verticalCollapse }) && (
        <HeaderContextMenu gapMenu={zoneHeader.gapMenu}>
          <div
            className={cn(
              'relative flex min-w-0 shrink-0 bg-(--ui-sidebar-surface-background)',
              portal && '[-webkit-app-region:drag]'
            )}
            data-panel-header="" {...portalDragRegion(portal)}
            data-window-drag-handle={topEdge && portal ? '' : undefined}
            onDoubleClick={headerDoubleClick(minimizable && !node.minimized, toggleCollapse)}
            style={topEdge ? { height: topHeaderHeightCss(portal, topHeaderHeight) } : undefined}
          >
            {topEdge && !portal && (
              <div aria-hidden="true" className="shrink-0" style={{ width: 'var(--panel-titlebar-left, 100%)' }} />
            )}
            {headerLeading}
            {inlinePage && headerVisible ? (
              <PageHeaderMenu menu={zoneMenu}>
                <ZonePageHeader belowControls={tabsBelowControls} render={inlinePage} />
              </PageHeaderMenu>
            ) : headerVisible && stripShown && picker ? (
              <CompactZoneTabs
                activeId={activeId}
                belowControls={tabsBelowControls}
                closeable={closeableTab(activeId)}
                newTab={showNewTab ? newTab : null}
                node={node}
                portal={portal}
                tabActions={paneId => paneChrome(paneFor(paneId)).tabActions?.()}
                tabs={shown.map(id => ({ id, label: tabLabel(id), title: tabText(id) }))}
              />
            ) : headerVisible && stripShown ? (
              <ZoneMenu {...zoneMenu}>
                <PaneTabStrip
                  className={cn('flex-1', tabsBelowControls && 'absolute inset-x-0 bottom-0')}
                  // data-zone-tabstrip: a drop over here STACKS (drag-session reads it).
                  data-zone-tabstrip={node.id}
                  dragReserve={headerDrag === 'strip' ? <HeaderDragReserve /> : undefined}
                  listRef={tabsRef}
                  onPointerDown={event => {
                    // Native titlebar gaps move the window; tabs keep their own drag.
                    if (!tabsInTitlebar) {
                      startPaneDrag(
                        activeId,
                        event,
                        node.minimized ? () => restoreTreePane(activeId) : undefined,
                        undefined,
                        tabText(activeId)
                      )
                    }
                  }}
                  ref={stripRef}
                  style={tabStripDragStyle(tabsInTitlebar, dragging)}
                  titlebar={tabsInTitlebar}
                  trailing={
                    <>
                      {stripTrailing}
                      {minimizable && <CollapseButton minimized={Boolean(node.minimized)} minimizeLabel={minimizeLabel} toggleCollapse={toggleCollapse} />}
                      <StripDropCaret groupId={node.id} stripRef={stripRef} />
                    </>
                  }
                >
                  {orderedShown.map((paneId, index) => (
                    <StripTab
                      {...tabState(paneId)}
                      active={paneId === selectedTab && !node.minimized}
                      key={paneId}
                      selected={tabSelection?.groupId === node.id && tabSelection.ids.has(paneId)}
                      slot={index + 1}
                    />
                  ))}

                  {/* Plain "+" after the last tab — it mints another tab of the kind
                  you are LOOKING AT, so a Browser strip makes another Browser
                  and a chat strip makes another session (mirrors ⌘T, via the
                  app-registered action). The pointerdown focuses this zone
                  first, so the tab lands in THIS strip. Hidden when the active
                  pane is one of a kind and the zone holds no session tabs. */}
                  {showNewTab && newTab && !node.minimized && (
                    <span
                      className="flex shrink-0 items-center [-webkit-app-region:no-drag]"
                      // The action docks into the FOCUSED chat zone; clicking a
                      // background strip's "+" must make THAT zone the focused one
                      // first, or the tab opens in whichever zone was last clicked.
                      // (pointerdown's own focus tracking would land after the click
                      // handler reads the anchor.)
                      onPointerDownCapture={() => noteActiveTreeGroup(node.id)}
                    >
                      <PaneStripGlyph
                        icon={<Codicon name="add" size="0.8125rem" />}
                        label={newTab.label}
                        onSelect={newTab.onSelect}
                      />
                    </span>
                  )}
                </PaneTabStrip>
              </ZoneMenu>
            ) : null}
            {<TrailingDrag
              headerVisible={headerVisible}
              place={headerDrag}
              tabsInTitlebar={tabsInTitlebar}
              titlebarHeight={titlebarHeight}
            />}
            {/* Engineer mode: the conversation's controls close the bar, always at its far end. */}
            {conversationBar && conversationHeader}
          </div>
        </HeaderContextMenu>
      )}

      {pageControls(zoneMenu, pageHeader, Boolean(onPageTabEnter))}

      {/* Default mode: one floating control over the stage's top-end corner, no bar. */}
      {!conversationBar && conversationHeader}

      {/* Body: the zone's pane content — the active pane and bounded hot-hidden
          cache stay mounted in absolute layers; parked panes are unmounted.
          `visibility` (not display) keeps the hidden pane's layout box, so
          scroll positions and measurements survive the round-trip — which also
          makes a hidden layer's rect identical to the visible one's, hence the
          marker document-wide lookups filter on (see pane-visibility.ts).
          The body carries the zone's right-click menu too: a pane without a
          header (no strip showing) otherwise has no Close anywhere on screen
          (#92500) — same ZoneMenu the strip and the edit veil already serve. */}
      {(!node.minimized || mountedPanes.length > 0 || hostedPanes.length > 0) && (
        <PaneBody
          hidden={Boolean(node.minimized)}
          wrap={
            !isEmpty
              ? body => (
                  <ZoneBodyMenu {...zoneMenu} label={t.zones.zoneMenuLabel(tabText(activeId))}>
                    {body}
                  </ZoneBodyMenu>
                )
              : undefined
          }
        >
          {hostedPanes.map(paneId => (
            <KeepAlivePaneSlot
              groupId={node.id}
              headerVisible={headerVisible}
              key={paneId}
              paneId={paneId}
              visible={paneId === activeId && !node.minimized}
              windowEnd={topEdge && rightEdge}
              windowStart={topEdge && leftEdge}
            />
          ))}
          {isEmpty ? (
            <div className="grid h-full place-items-center">
              {/* Same decode primitive as the CONNECTING boot overlay. */}
              <DecodeText className="text-(--ui-text-quaternary)" cursor prefix={1} text="HERMES" />
            </div>
          ) : (
            inlinePanes.map(paneId => {
              const pane = paneFor(paneId)
              const isActive = paneId === activeId && !node.minimized

              return (
                <div
                  aria-hidden={!isActive || undefined}
                  className={cn(
                    'absolute inset-0 overflow-auto',
                    !isActive && 'pointer-events-none invisible opacity-0'
                  )}
                  inert={!isActive || undefined}
                  key={paneId}
                  {...hiddenPaneProps(!isActive)}
                >
                  {pane?.render ? (
                    // Visibility flows to the pane so a kept-alive chat surface
                    // can gate its hot (per-token) subscriptions while hidden;
                    // the group id identifies the ZONE it lives in, for state
                    // that is per-zone rather than per-tab (composer pop-out).
                    // The reload epoch keys the CONTENT, not this layer: a
                    // Reload remounts the contribution (effects re-run, state
                    // resets) while the layer — and every other tab — stays.
                    <PaneGroupContext.Provider value={node.id}>
                      <PaneLifecycleContext.Provider
                        value={node.minimized ? 'hot-hidden' : (paneLifecycle[paneId]?.lifecycle ?? 'visible')}
                      >
                        <PaneVisibleContext.Provider value={parentVisible && isActive}>
                          <ContribBoundary id={pane.id} key={paneEpochs[paneId] ?? 0}>
                            <ContribRender render={pane.render} />
                          </ContribBoundary>
                        </PaneVisibleContext.Provider>
                      </PaneLifecycleContext.Provider>
                    </PaneGroupContext.Provider>
                  ) : (
                    isActive && (
                      <div className="p-3 font-mono text-[11px] text-(--ui-text-quaternary)">
                        {t.zones.missingPane(paneId)}
                      </div>
                    )
                  )}
                </div>
              )
            })
          )}
        </PaneBody>
      )}

      {/* Edit-mode veil: the BODY is a drag handle for the active pane. It
          starts below the header so tabs/headers stay directly interactive
          (drag any tab, right-click for the zone menu). */}
      {editMode && !dragging && !isEmpty && !node.minimized && (
        <EditVeil
          {...zoneMenu}
          label={tabText(activeId)}
          onPointerDown={e => startPaneDrag(activeId, e, undefined, undefined, tabText(activeId))}
          top={topEdge ? topHeaderHeight : headerVisible ? tabStripHeight : 0}
        />
      )}

      {/* FancyZones drop overlay — its own component so the per-frame drop
          hint re-renders only this (tiny) node, not the whole zone. */}
      <ZoneDropOverlay node={node} />
    </div>
  )
}

// ---------------------------------------------------------------------------
// Tab-strip insertion caret
// ---------------------------------------------------------------------------

/**
 * The insertion divider for a stack drop: a 2px vertical line at the slot the
 * dragged tab will land in (before `stack.before`, or after the last tab).
 * Absolute over the strip — pure overlay, zero layout shift. #000 on light,
 * #FFF on dark. Split out so per-pointermove `$dropHint` churn re-renders
 * only this node (same isolation contract as ZoneDropOverlay).
 */
function StripDropCaret({ groupId, stripRef }: { groupId: string; stripRef: RefObject<HTMLDivElement | null> }) {
  const hint = useStore($dropHint)
  const strip = stripRef.current
  const stack = hint?.groupId === groupId ? hint.stack : undefined

  if (stack === undefined || !strip) {
    return null
  }

  // Slot x: the before-tab's left edge, or the last tab's right edge.
  const tabs = [...strip.querySelectorAll<HTMLElement>('[data-tree-tab]')]
  const target = stack.before ? tabs.find(el => el.dataset.treeTab === stack.before) : tabs.at(-1)

  if (!target) {
    return null
  }

  const stripRect = strip.getBoundingClientRect()
  const targetRect = target.getBoundingClientRect()
  const x = (stack.before ? targetRect.left : targetRect.right) - stripRect.left

  // A short centered tick (~60% of the tab), not a full-height wall — reads
  // as an insertion point between labels, browser-tab style.
  return (
    <span
      aria-hidden
      className="pointer-events-none absolute z-50 w-px -translate-x-1/2 bg-black dark:bg-white"
      style={{
        height: targetRect.height * 0.6,
        left: x,
        top: targetRect.top - stripRect.top + targetRect.height * 0.2
      }}
    />
  )
}

// ---------------------------------------------------------------------------
// FancyZones drop overlay
// ---------------------------------------------------------------------------

/** Overlay entry fade. FancyZones ships 200ms (FADE_IN_DURATION_MILLIS in
 *  zones-engine); on a drag that starts under the cursor that ramp reads as
 *  lag, so the sheets snap in far faster — same softening, instant feel. */
const OVERLAY_FADE_MS = 80

/** Sheet inset from the zone edge (px). */
const REGION_PAD = 6

/** The sheet's box per drop position — longhand insets so CSS transitions can
 *  interpolate the px↔% change: the target GLIDES between the full zone and
 *  the hovered half instead of snapping (VS Code dock preview). */
const REGION: Record<DropPosition, CSSProperties> = {
  bottom: { bottom: REGION_PAD, left: REGION_PAD, right: REGION_PAD, top: '50%' },
  center: { bottom: REGION_PAD, left: REGION_PAD, right: REGION_PAD, top: REGION_PAD },
  left: { bottom: REGION_PAD, left: REGION_PAD, right: '50%', top: REGION_PAD },
  right: { bottom: REGION_PAD, left: '50%', right: REGION_PAD, top: REGION_PAD },
  top: { bottom: '50%', left: REGION_PAD, right: REGION_PAD, top: REGION_PAD }
}

/**
 * The FancyZones drop overlay for one zone. Split out of TreeGroup so the
 * per-pointermove `$dropHint` churn re-renders only this lightweight node —
 * the zone's header, body, and menu-direction walk stay put during a drag.
 *
 * ONE dashed sheet per zone (DROP_SHEET_CLASS — the composer drop and the zone
 * targets speak identically): a quiet outline over every eligible zone,
 * accent-lit over the target, morphing to the hovered half for an edge split.
 *
 * A pane drag's SOURCE zone paints an idle outline only while it can still
 * receive the block: a zone holding nothing but the dragged panes is skipped
 * on BOTH sides of the drag via the one shared `zoneAcceptsDrop` predicate
 * (drag-session), so a lit zone and a committed drop cannot disagree.
 */
function ZoneDropOverlay({ node }: { node: GroupNode }) {
  const dragging = useStore($treeDragging)
  const hint = useStore($dropHint)

  if (dragging === null) {
    return null
  }

  // A session drag (sidebar row) reuses this exact overlay — over ANY zone
  // that hosts a MAIN tile (stack into its tabs / split its edges); only a
  // CHAT zone's center is a link-to-chat (the composer overlay owns that
  // visual). Standing side chrome — the sidebar, files, terminal — hosts no
  // main tile, so a session can't land there: those zones stay DARK rather
  // than painting an idle outline the drop would only refuse. Same test
  // `tileZoneHost` (session-drag.ts) resolves the drop with, so what lights
  // up and what commits cannot disagree.
  //
  // A NEW-session drag (the "New session" row, the projects' "+" buttons, and
  // the "New project" +) shares the same eligibility contract via the one
  // shared predicate — a fresh session is a chat, so it lands exactly where an
  // existing one may dock. Overlay and resolvers cannot disagree.
  const sessionDrag = dragging === SESSION_TILE_DRAG || dragging === NEW_SESSION_DRAG
  const chatZone = node.panes.some(isSessionStripPane)

  if (sessionDrag && !hostsSessionDropTarget(node.panes)) {
    return null
  }

  // A zone holding only the moving block has nothing to receive it: the
  // resolver never targets it, so its sheet must not paint either.
  if (!sessionDrag && !zoneAcceptsDrop(node.panes, movingPanes(node.id, node.panes, dragging))) {
    return null
  }

  const primary = hint?.groupId === node.id

  // Hovering the target's TAB STRIP: the insertion caret (StripDropCaret)
  // owns the affordance — the zone sheet stands down so the two never stack.
  if (primary && hint?.stack !== undefined) {
    return null
  }

  const active = hint?.groupIds?.includes(node.id) ?? false
  const multi = (hint?.groupIds?.length ?? 0) > 1
  // Sub-positions only exist for a single-zone target (a Shift-span merges).
  const pos = primary && !multi ? (hint?.pos ?? 'center') : 'center'
  // Session drag over a CHAT zone's CENTER: the "link to chat" overlay inside
  // the surface (ChatDropOverlay — the same sheet) owns that region; this sheet
  // fades out so the two never stack. A non-chat zone's center has no chat to
  // link, so it shows the normal stack sheet. Edges act like a tab.
  const centerLink = sessionDrag && primary && pos === 'center' && chatZone

  return (
    <div
      className="pointer-events-none absolute inset-0 z-40"
      style={{ animation: `hermes-zone-fade ${OVERLAY_FADE_MS}ms linear both` }}
    >
      <div
        className={cn(
          DROP_SHEET_CLASS,
          // Transition ONLY the box + colors. `transition-all` also animated
          // backdrop-filter, and a blur interpolating while the insets glide
          // re-blurs half a zone every frame — the single most expensive
          // paint in the whole drag.
          'absolute transition-[top,right,bottom,left,background-color,border-color,opacity] duration-150 ease-out',
          // Blur only the live target — idle outlines must not fog the app.
          active && !centerLink && DROP_SHEET_BLUR_CLASS,
          centerLink && 'opacity-0'
        )}
        style={{
          ...REGION[pos],
          // Accent over a card wash so the fill dims content on dark themes
          // (a bare accent alpha disappears there).
          background: active
            ? 'color-mix(in srgb, var(--ui-accent) 18%, color-mix(in srgb, var(--dt-card) 55%, transparent))'
            : 'color-mix(in srgb, var(--ui-accent) 5%, color-mix(in srgb, var(--dt-card) 25%, transparent))',
          borderColor: `color-mix(in srgb, var(--ui-accent) ${active ? 75 : 28}%, transparent)`
        }}
      />
    </div>
  )
}