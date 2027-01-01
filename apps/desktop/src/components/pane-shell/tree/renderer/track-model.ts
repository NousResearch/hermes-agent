/**
 * The TRACK MODEL — how a layout node resolves its size along a split axis.
 *
 * A node is a FIXED track when it resolves to a CSS length (sidebars keep
 * their declared size) and a FLEX track when it doesn't (weight-shared
 * leftover). Everything here is pure geometry over the layout tree + the
 * live pane contributions; the React split renderer reads it per render.
 */

import type * as React from 'react'

import type { MenuKit } from '@/components/ui/actions-menu'
import type { Contribution } from '@/contrib/types'
import { browserUiScale } from '@/lib/browser-zoom'

import type { GroupNode, LayoutNode } from '../model'
import { allPaneIds } from '../model'

import type { FloatingAnchor } from './floating-rect'

/** Renders a pane's tab menu as a controlled dropdown on `trigger` (an
 *  anchor the caller owns). Stays mounted while closed, so a dialog the menu
 *  opened (rename, delete confirm) outlives the menu. */
export interface TabActionsMenuProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  trigger: React.ReactElement
}

export type TabActionsMenu = (props: TabActionsMenuProps) => React.ReactNode

export const MIN_PANE_PX = 80

/**
 * The floor for a TOOL PANEL zone (terminal / logs) instead of `MIN_PANE_PX`.
 * A tool panel is meant to be draggable down to nothing — the minimized rail
 * (its header strip, `h-7`) is the smallest meaningful form, so the sash lets
 * it shrink to exactly that and then collapses the zone rather than jamming
 * against an 80px floor with a sliver of unusable content still showing.
 */
export const COLLAPSED_ZONE_PX = 28

/** Optional CSS sizing a pane contributes (`data.width` / `data.minWidth`…).
 *  Applied to the pane's GROUP along the axis of the split that contains it —
 *  the same semantics as the app's `Pane width/minWidth/maxWidth` props:
 *  a `width`/`height` makes the zone a FIXED track (sidebar-style — it keeps
 *  its size and the weighted zones absorb the rest); without one the zone
 *  shares leftover space by weight. */
export interface PaneSizing {
  width?: string
  height?: string
  minWidth?: string
  maxWidth?: string
  minHeight?: string
  maxHeight?: string
}

/** Chrome behavior flags a pane contributes. Read via `paneChrome`. */
interface PaneChrome extends PaneSizing {
  /** Leaves the grid on narrow viewports; revealed as an edge overlay. */
  collapsible?: boolean
  /** A sash drag that would size this pane's zone under this length folds the pane away instead
   *  (`onDragCollapse`), live as the pointer crosses it; a drag that stops short rests at the
   *  minimum. The zone's size from before the drag is kept for when it returns. Resolved per gesture
   *  like `width` (`var()` included); a length that resolves to nothing disables it. */
  dragCollapseBelow?: string
  /** How a drag past `dragCollapseBelow` folds the pane: its own hide, so every surface that
   *  shows or restores it (⌘B, the rail) agrees. */
  onDragCollapse?: () => void
  /** Arrive minimized — a rail tab rather than an open zone. For a pane that
   *  docks to an edge this is the vertical strip; the user's first expand is
   *  persisted on the zone and wins from then on. Applied when the pane ENTERS
   *  the tree, not on every boot, so it is a default and not an invariant. */
  defaultCollapsed?: boolean
  /** Extra ids accepted from PANE_TOGGLE_REVEAL_EVENT (the real app's pane
   *  ids, e.g. `chat-sidebar` for `sessions`). */
  revealAliases?: string[]
  /** Tiling role in the tree, or `'floating'` — the one NON-tiling placement:
   *  the pane is excluded from the tree entirely and rendered as a fixed card
   *  above it (see renderer/floating-panes.tsx). A floating pane takes no
   *  space from any zone, has no tab, and can't be docked or split. */
  placement?: string
  /** Spawn corner for `placement: 'floating'` (default `'top-right'`). The
   *  pane also TRACKS that corner's edges when the window resizes. */
  anchor?: FloatingAnchor
  /** Keep this pane mounted when hidden even after the zone's bounded hot
   *  cache fills. Reserved for stateful resources whose lifetime must not track
   *  tab visibility (for example terminal PTYs). */
  lifecycleKeepAlive?: boolean
  /** No Close in the tab menu — the one surface the app can't lose (the
   *  main workspace). Session tiles share `placement: 'main'` but close. */
  uncloseable?: boolean
  /** Standing chrome tab (sessions / Bots) with NO close verb at all: no ✕,
   *  no middle / ⌘-click, no Close menu rows. It is shown/hidden instead (the
   *  zone menu's Show/Hide rows and a ⌘K toggle, via `setStripTabHidden`).
   *  Close was too destructive for these: an accidental ✕ removed Bot Mode
   *  until the next launch. The ✕ follows the verb (see `PaneTab.onClose`),
   *  so dropping the verb here is what takes the chip off the tab. */
  hideOnly?: boolean
  /** Wrap this pane's TAB (e.g. in a domain context menu — a session tile's
   *  pin/branch/rename/archive/delete). The wrapper must render `tab` as its
   *  interactive child; the zone's own strip menu still owns non-tab space. */
  tabWrap?: (tab: React.ReactElement) => React.ReactNode
  /** The SAME tab menu as `tabWrap`'s, opened from a button instead of a
   *  right-click — the phone tab picker has no strip to right-click. Resolved
   *  when the picker opens: undefined = no menu for this tab right now (the
   *  main tab on a fresh draft). */
  tabActions?: () => TabActionsMenu | undefined
  /** Extra rows at the top of the zone tab menu. Called when the menu opens
   *  against the right-clicked pane — a Browser tab's Open-in-external, without
   *  replacing Reload / Close / the strip. */
  tabMenuPrefix?: (kit: MenuKit) => React.ReactNode
  /** Override this pane's TAB drag (a session tab drags like a sidebar row —
   *  stack / split / composer-link — not the generic pane move). Given the
   *  tab's tap (activate) so that gesture survives. Returns whether it took the
   *  drag; `false` (or absent) defers to `startPaneDrag` — e.g. the workspace
   *  tab on a fresh draft, nothing to link. */
  tabDrag?: (event: React.PointerEvent<HTMLElement>, onTap: () => void) => boolean
  /** Suppress the zone header while THIS pane is active — full-page views
   *  (artifacts/skills/plugin pages) are not tab-able surfaces. The flag is
   *  live: the workspace contribution re-registers it on route changes. */
  headerVeto?: boolean
  /** Page-owned controls in the panel's normal tab-header space. */
  headerContent?: () => React.ReactNode
  /** A chat (a plugin's group room): its tab closes at the end, as a chat tab does. */
  conversation?: boolean
  /** A lead NODE for this pane's TAB, rendered before the label. A session
   *  pane (main workspace + tiles) passes its live `SessionStatusDot` here so
   *  the tab and the sidebar row render status/color from the ONE primitive
   *  (self-subscribing — it updates without the strip re-registering). */
  tabLead?: () => React.ReactNode
  /** The SPOKEN twin of `tabLead`: a self-subscribing status node the strip
   *  exposes as the tab's `aria-describedby`. Empty while the tab has nothing
   *  to announce (an idle chat), which leaves it with the title alone. */
  tabDescription?: () => React.ReactNode
  /** Mint another tab of THIS pane's kind — the strip's "+" while this pane is
   *  active. A Browser tab makes another Browser tab; a pane that is one of a
   *  kind (a file peek) leaves it absent and the strip falls back to the chat
   *  "+" if the zone holds session tabs. */
  newTab?: () => void
  /** This pane's TAB LABEL, when it changes faster than the contribution
   *  should. A session pane whose draft is being typed renames on every
   *  debounce beat; re-registering `title` that often would re-render the
   *  whole panes area, so the label subscribes for itself instead. Absent, or
   *  returning nothing, falls back to `title`. */
  tabTitle?: () => React.ReactNode
  /** The STRING form of the tab label for the non-React readers of `title` —
   *  the zone menu's Show/Hide rows and the drag ghost chip. `title` is
   *  sampled once at `register` (for bundled panes: module import, before the
   *  locale has loaded), so a pane whose label follows the locale supplies
   *  this and the readers resolve it at menu-open / drag-start time. Absent,
   *  they fall back to `title`. */
  tabTitleText?: () => string
}

export const paneChrome = (c: Contribution | undefined) => (c?.data ?? {}) as PaneChrome

/** Resolve a computed style length ("237px" / "none" / "auto") to px. */
export function computedPx(value: string, fallback: number): number {
  const n = Number.parseFloat(value)

  return Number.isFinite(n) ? n : fallback
}

/** Resolve an AUTHORED CSS length ("237px", "38vh", "clamp(18rem,36vw,32rem)")
 *  to px by measuring a probe inside `container` — handles every unit and
 *  math function the browser does. */
export function resolveCssPx(container: HTMLElement, css: number | string, horizontal: boolean): number | null {
  if (typeof css === 'number') {
    return css
  }

  const probe = document.createElement('div')
  probe.style.position = 'absolute'
  probe.style.visibility = 'hidden'
  probe.style.pointerEvents = 'none'

  if (horizontal) {
    probe.style.width = css
  } else {
    probe.style.height = css
  }

  container.appendChild(probe)
  const rect = probe.getBoundingClientRect()
  const scale = browserUiScale(probe, rect)
  probe.remove()
  const px = (horizontal ? rect.width : rect.height) / scale

  return Number.isFinite(px) && px > 0 ? px : null
}

/** Everything fixed-track resolution needs about the current view state. */
export interface TrackContext {
  paneFor: (id: string) => Contribution | undefined
  paneGone: (id: string) => boolean
  overrides: Record<string, { widthOverride?: number; heightOverride?: number }>
  /** A `placement: 'main'` pane that is docked beside the main column rather than being part of it
   *  (the redesign's Browser tiles): it does not hold the main floor in `subtreeGone`. */
  dockedSide?: (id: string) => boolean
}

/** A zone that folds away on a deep sash drag: every pane it shows declares `dragCollapseBelow`
 *  (the chat sidebar). `below` is the size under which the drag folds it; `collapse` hides its panes
 *  through their own toggles. Null when any pane opts out or the length resolves to nothing (the
 *  classic shell defines no fold width). The zone menu's Minimize reads the same answer, so the two
 *  gestures end in one state. */
export function dragFoldOf(
  paneIds: readonly string[],
  paneFor: TrackContext['paneFor'],
  container: HTMLElement,
  horizontal: boolean
): null | { below: number; collapse: () => void } {
  const chromes = paneIds.map(id => paneChrome(paneFor(id)))

  if (!horizontal || chromes.length === 0 || chromes.some(c => !c.dragCollapseBelow || !c.onDragCollapse)) {
    return null
  }

  const below = Math.max(...chromes.map(c => resolveCssPx(container, c.dragCollapseBelow!, true) ?? 0))
  const collapses = new Set(chromes.map(c => c.onDragCollapse!))

  return below > 0 ? { below, collapse: () => collapses.forEach(collapse => collapse()) } : null
}

/** A group's panes that are actually on screen (not hidden / narrow-collapsed
 *  / unregistered). The one place the "shown" filter lives. */
export const shownPaneIds = (group: GroupNode, ctx: TrackContext): string[] =>
  group.panes.filter(id => !ctx.paneGone(id))

/** max() of the defined CSS lengths (deduped); undefined when none — the
 *  largest-tenant basis a fixed stack and its clamps both size from. */
export const cssMax = (values: (string | null | undefined)[]): string | undefined => {
  const unique = [...new Set(values.filter((v): v is string => Boolean(v)))]

  return unique.length === 0 ? undefined : unique.length === 1 ? unique[0] : `max(${unique.join(', ')})`
}

/**
 * THE TRACK MODEL. A node's size along `axis` is FIXED when it resolves to a
 * CSS length, and FLEX (weight-shared leftover) when null:
 *
 *  - zone: the max() of its shown panes' declared `width`/`height` (a live px
 *    override from a sash drag wins) — sidebars keep their size, main flexes,
 *    and the zone never resizes when tabs switch or a drop fronts a pane.
 *  - split ALONG the axis: the sum of its visible children — fixed only when
 *    every child is (one flex child makes the run flex).
 *  - split ACROSS the axis: the max of its visible fixed children (flex
 *    children just stretch to the container); flex only when none are fixed.
 *
 * This is how "two right sidebars over a terminal row" sizes itself from its
 * content (237px, or 474px when review is visible) instead of taking a
 * fraction of the window.
 */
/** A minimized zone IS its strip: the vertical rail (row) / header (column)
 *  are both 28px thick. */
export const MINIMIZED_TRACK = '1.75rem'

/**
 * In an all-fixed split, the last uncapped track may absorb leftover space
 * (terminal/logs stacked at 38vh with nothing else to fill the column). A
 * CAPPED track must never be the absorber: review/files declare maxWidth
 * 20rem, and promoting them to grow-1 + dropping the clamp made ⌘G / ⌘J open
 * a half-window rail and ignore sash-remembered sizes (flex-basis alone
 * can't hold against grow).
 *
 * Returns the child index to absorb, or -1 when every fixed track is capped
 * (leave dead space — better than a ballooned sidebar).
 */
export function allFixedAbsorberIndex(
  growable: readonly number[],
  maxAlongAxis: (index: number) => string | undefined
): number {
  if (growable.length === 0) {
    return -1
  }

  for (let i = growable.length - 1; i >= 0; i--) {
    const index = growable[i]

    if (!maxAlongAxis(index)) {
      return index
    }
  }

  return -1
}

const holdsMain = (id: string, ctx: TrackContext): boolean =>
  paneChrome(ctx.paneFor(id)).placement === 'main' && !ctx.dockedSide?.(id)

export function fixedTrackSize(node: LayoutNode, axis: 'row' | 'column', ctx: TrackContext): string | null {
  if (node.type === 'group') {
    // Ancestor splits must size a minimized zone as its strip, not as its
    // panes' declared widths — otherwise the outer track keeps reserving the
    // full sidebar width and the collapsed rail floats in a dead column.
    if (node.minimized) {
      return MINIMIZED_TRACK
    }

    const overrideKey = axis === 'row' ? 'widthOverride' : 'heightOverride'

    const declared = (id: string) => {
      const sizing = (ctx.paneFor(id)?.data ?? {}) as PaneSizing
      const css = (axis === 'row' ? sizing.width : sizing.height) ?? null
      const override = ctx.overrides[id]?.[overrideKey]

      // An override only refines a pane that DECLARES a size along this axis
      // (sash drags write overrides to fixed zones only). One without a
      // declaration is stale data from another surface — honoring it would
      // turn a flex-at-heart zone (main!) into a fixed track and hand the
      // whole leftover to the run's absorber.
      if (css !== null && override !== undefined) {
        return `${override}px`
      }

      return css
    }

    // Which zones are FIXED tracks:
    //  - a MAIN-bearing zone (workspace/tile stacked in) is flex-at-heart —
    //    mixing a sidebar pane into it (files fronted in the Focus mono-stack)
    //    must NOT snap the whole zone to sidebar width;
    //  - any other zone stays fixed as long as SOME tenant declares a size —
    //    dropping a size-less pane (the terminal has height but no width)
    //    into the 237px files sidebar must not balloon it to a flex track.
    const ids = shownPaneIds(node, ctx)
    const sizes = ids.map(declared)
    const declaredSizes = sizes.filter((size): size is string => size !== null)

    if (declaredSizes.length === 0) {
      return null
    }

    if (sizes.length !== declaredSizes.length && ids.some(id => paneChrome(ctx.paneFor(id)).placement === 'main')) {
      return null
    }

    // A STACK sizes to its LARGEST tenant (CSS max()), never the active tab:
    // dropping a pane into a zone — the drop fronts it — or switching tabs
    // must not resize the container (dropping sessions into a wider fixed
    // zone used to snap the whole zone down to sidebar width).
    return cssMax(declaredSizes) ?? null
  }

  const visible = node.children.filter(child => !subtreeGone(child, ctx))

  // Across the axis a minimized child is a strip as LONG as the run is wide: only a run with nothing
  // else in it is itself the strip. Beside an open child it says nothing about the width (it used to
  // size a column whose open zone declares none down to 28px).
  const across = node.orientation !== axis
  const open = across ? visible.filter(child => !(child.type === 'group' && child.minimized)) : visible
  const sizes = (open.length > 0 ? open : visible).map(child => fixedTrackSize(child, axis, ctx))

  if (!across) {
    if (sizes.length === 0 || sizes.some(size => size === null)) {
      return null
    }

    return sizes.length === 1 ? sizes[0] : `calc(${sizes.join(' + ')})`
  }

  // The chat's own column takes what the side columns leave, whatever is docked above or below the
  // chat: a tool under it declares the side panel's width, which pinned the chat to that width and
  // left the divider between them nothing to move.
  if (visible.some(child => allPaneIds(child).some(id => !ctx.paneGone(id) && holdsMain(id, ctx)))) {
    return null
  }

  // Across the axis a flex child just stretches; the fixed ones set the size.
  // MAIN IS THE FLOOR, like the group branch: a main-bearing split stays flex
  // when not every visible child is fixed — otherwise one minimized rail's
  // 28px strip makes the whole run "fixed", the chat collapses to the rail,
  // and the run's uncapped absorber (a ticker track docked below main) grows
  // to fill the window. The legitimate all-fixed rail (review | files above
  // the terminal) has no main pane and keeps sizing from its content.
  const hasFlexChild = sizes.some(size => size === null)
  const mainFloor = allPaneIds(node).some(id => paneChrome(ctx.paneFor(id)).placement === 'main')

  return hasFlexChild && mainFloor ? null : cssMax(sizes) ?? null
}

/**
 * True when every pane in the subtree is hidden/narrow-collapsed — the zone
 * renders `display:none` and its siblings absorb the space.
 *
 * MAIN IS THE FLOOR. A subtree that hosts a registered `placement: 'main'`
 * pane never goes, however many of its tabs are gone: absorbing the main zone
 * leaves the window with nothing but chrome, and the sidebar stretched across
 * where the app used to be. (Bot Mode reached exactly that state by filtering
 * every sessions-scoped tile out of the center and then closing its last bot
 * chat.) An emptied main zone renders its own placeholder instead. Chrome
 * toggles over a terminal, a review rail or an unregistered plugin pane still
 * collapse and still hand their space to their neighbors. So does a zone of panes the context
 * names `dockedSide`: main by placement, but a side surface. In the redesign a Browser tile left
 * alone in its zone and then hidden (its chat lost focus, the panel moved to another tool) kept
 * that zone on screen as the empty placeholder, with no chrome there to close it.
 */
export function subtreeGone(node: LayoutNode, ctx: TrackContext): boolean {
  const ids = allPaneIds(node)

  if (ids.length === 0 || !ids.every(ctx.paneGone)) {
    return false
  }

  return !ids.some(id => holdsMain(id, ctx))
}

/**
 * Which chrome toggle owns a root-row child — SEMANTIC, not positional:
 * ⌘B is the sessions/nav column (any `placement: 'left'` pane) wherever a
 * flip or drag puts it; ⌘J is every other side column. `null` = contains
 * the main zone, never side-collapsed. This is what keeps the titlebar
 * toggles and reveals 100% main-compatible through ⌘\ flips.
 */
export function rootChildSide(
  child: LayoutNode,
  paneFor: (id: string) => Contribution | undefined
): 'left' | 'right' | null {
  const placements = allPaneIds(child).map(id => paneChrome(paneFor(id)).placement)

  if (placements.includes('main')) {
    return null
  }

  return placements.includes('left') ? 'left' : 'right'
}

/**
 * The FIXED zone that owns `edge` of this subtree along `axis` — the zone a
 * sash on that boundary actually resizes (dragging the seam between main and
 * a nested right section resizes the section's edge sidebar, VS Code-style).
 */
export function edgeFixedZone(
  node: LayoutNode,
  edge: 'start' | 'end',
  axis: 'row' | 'column',
  ctx: TrackContext
): GroupNode | null {
  if (node.type === 'group') {
    return fixedTrackSize(node, axis, ctx) !== null ? node : null
  }

  const visible = node.children.filter(child => !subtreeGone(child, ctx))

  if (node.orientation === axis) {
    const child = edge === 'start' ? visible[0] : visible[visible.length - 1]

    return child ? edgeFixedZone(child, edge, axis, ctx) : null
  }

  // Cross-axis: every child touches the edge — the first fixed one owns it.
  for (const child of visible) {
    const zone = edgeFixedZone(child, edge, axis, ctx)

    if (zone) {
      return zone
    }
  }

  return null
}
